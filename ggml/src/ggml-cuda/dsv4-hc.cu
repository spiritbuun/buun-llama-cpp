#include "common.cuh"
#include "allreduce-oneshot.cuh"
#include "cp-async.cuh"
#include "dsv4-hc.cuh"
#include "fp8-channel-bf16.cuh"
#include "mmvq.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
#include <cuda_fp8.h>
#endif

#include <atomic>
#include <mutex>
#include <vector>


static constexpr int DSV4_HC = 4;
static constexpr int DSV4_HC_POST_TILE_EMBD = 64;
static constexpr int DSV4_HC_MIX_MAX_TOKENS = 64;

template <bool use_repeated_block>
static __global__ void hc_combine_f32(
        const float * residual, const float * block, const float * inject,
        float * dst, int64_t n_embd, int64_t hc, float inv_hc) {
    const int64_t c = blockIdx.y;
    const int64_t t = blockIdx.z;

    // The scatter weight is constant across the embedding tile. Computing it
    // once also preserves the exact SCALE -> SIGMOID -> SCALE boundaries.
    __shared__ float weight_shared;
    if (threadIdx.x == 0) {
        const float scaled = __fmaf_rn(inv_hc, inject[c + hc*t], 0.0f);
        const float sigmoid = 1.0f / (1.0f + expf(-scaled));
        weight_shared = __fmaf_rn(2.0f, sigmoid, 0.0f);
    }
    __syncthreads();

    const int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_embd) {
        return;
    }

    const int64_t i = e + n_embd*(c + hc*t);
    const int64_t ib = use_repeated_block ? i : e + n_embd*t;
    const float product = __fmul_rn(block[ib], weight_shared);
    dst[i] = __fadd_rn(residual[i], product);
}


// 1/x without the IEEE division slow-path branch; bit-identical to 1.0f/x for x in [1e-30, 1e30]
// (checked exhaustively). Every sinkhorn sum here is >= eps > 0.
static __device__ __forceinline__ float dsv4_hc_rcp(float x) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 1.0f/x;
#else
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return __fmaf_rn(r, __fmaf_rn(-x, r, 1.0f), r);
#endif
}

// the sinkhorn helpers are fully unrolled so comb stays in registers; element idst + DSV4_HC*isrc
static __device__ __forceinline__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
#pragma unroll
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
#pragma unroll
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = dsv4_hc_rcp(sum);
#pragma unroll
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ __forceinline__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
#pragma unroll
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = dsv4_hc_rcp(sum);
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

// row softmax + eps of the comb mixes of one token, then the sinkhorn: one column pass even when
// n_iter is 0
static __device__ __forceinline__ void dsv4_hc_comb_sinkhorn(
        float * comb, const float * mixes, float scale_comb, const float * base, int64_t sm0, int64_t sb0,
        float eps, int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

#pragma unroll
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = dsv4_hc_rcp(sum);
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }
}

// pre/post of one token, lanes 0..2*DSV4_HC-1: mixes and dst already point at that token; returns the
// lane's value (0 on the other lanes)
static __device__ float dsv4_hc_params_pre_post(
        const float * mixes, const float * scale, const float * base, float * dst,
        int64_t sm0, int64_t ss0, int64_t sb0, int64_t sd0, float eps) {
    const int lane = threadIdx.x % WARP_SIZE;

    float v = 0.0f;
    if (lane < 2*DSV4_HC) {
        // The unfused graph stores between MUL and ADD. Explicit round-to-nearest
        // intrinsics preserve that two-kernel arithmetic instead of contracting an FMA.
        const float affine = __fadd_rn(__fmul_rn(mixes[lane*sm0], scale[(lane / DSV4_HC)*ss0]), base[lane*sb0]);
        const float sig = ggml_cuda_op_sigmoid_single(affine);
        v = lane < DSV4_HC ? __fadd_rn(sig, eps) : __fmul_rn(sig, 2.0f);
        dst[lane*sd0] = v;
    }
    return v;
}

// comb of one token, computed by a full warp
static __device__ void dsv4_hc_params_comb(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t sm0,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        float eps,
        int32_t n_iter) {
    // every lane runs the whole sinkhorn in registers, so no shuffle sits on the dependency chain;
    // lane l < 16 stores element l
    const int lane = threadIdx.x % WARP_SIZE;

    float comb[DSV4_HC*DSV4_HC];
    dsv4_hc_comb_sinkhorn(comb, mixes, scale[2*ss0], base, sm0, sb0, eps, n_iter);

    if (lane < DSV4_HC*DSV4_HC) {
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < DSV4_HC*DSV4_HC; ++i) {
            v = lane == i ? comb[i] : v;
        }
        dst[(2*DSV4_HC + lane)*sd0] = v;
    }
}

static __global__ void dsv4_hc_params_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        float eps,
        int32_t n_iter) {
    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    dsv4_hc_params_pre_post(mixes + it*sm1, scale, base, dst + it*sd1, sm0, ss0, sb0, sd0, eps);
    dsv4_hc_params_comb(mixes + it*sm1, scale, base, dst + it*sd1, sm0, ss0, sb0, sd0, eps, n_iter);
}

// RMS_NORM -> MUL_MAT(f32 hc_fn) -> DSV4_HC_PARAMS [-> DSV4_HC_PRE [-> RMS_NORM -> MUL]] in one launch.
// rms_norm only scales each token by a scalar, so every block dots its columns of the raw streams against
// the 24 hc_fn rows and accumulates sum(x^2) alongside; the last block to finish sums the slices and
// applies rsqrt(mean + eps) before the params epilogue. With apply, the other blocks wait for the last
// block to publish pre, then mix the streams into the DSV4_HC_PRE output while it runs the sinkhorn.
// With norm, the blocks also accumulate the Gram matrix G of the streams: the mixed row y = scale*x*pre
// has sum(y^2) = scale^2 pre^T G pre, so the last block publishes its rms scale with pre and the mixing
// blocks apply the norm without another grid barrier.
static constexpr int DSV4_HC_PRE_FUSED_MAX_TOKENS      = 4; // per launch
static constexpr int DSV4_HC_PRE_FUSED_MAX_NODE_TOKENS = 2*DSV4_HC_PRE_FUSED_MAX_TOKENS;

// a warp per token for the sinkhorn. The grid never exceeds the block size, so the last block reduces one
// partial row per thread; 64-thread blocks would cap the grid below one pass over n_embd 5120
static constexpr int DSV4_HC_PRE_FUSED_THREADS = 128;
static constexpr int DSV4_HC_MIX = (2 + DSV4_HC)*DSV4_HC;
static constexpr int DSV4_HC_GRAM = DSV4_HC*(DSV4_HC + 1)/2;

// ungated DSV4_HC_PRE: dst[i0, it] = scale * sum_ih x[i0, ih, it]*pre[ih, it]
struct dsv4_hc_pre_apply_args {
    const float * x;
    float * dst;
    int64_t n_embd;
    int64_t sx0, sx1, sx2;
    int64_t sd0, sd1;
    float scale;
};

// DSV4_HC_POST with comb, producing the stream x of the fused hc_pre: dst[i0, ih, it] =
// x[i0, it]*post[ih, it] + sum_isrc residual[i0, isrc, it]*comb[ih, isrc, it]
// dst is contiguous and laid out like the stream, so it shares the stream's indexing
struct dsv4_hc_post_fold_args {
    const float * x;
    const float * residual;
    const float * post;
    const float * comb;
    float * dst;
    int64_t sx0, sx1;
    int64_t sr0, sr1, sr2;
    int64_t sp0, sp1;
    int64_t sc0, sc1, sc2;
};

// RMS_NORM -> MUL(w) of the DSV4_HC_PRE output into dst (contiguous rows)
struct dsv4_hc_pre_norm_args {
    const float * w;
    float * dst;
    float * rs; // [n_tokens] rms scales, published with pre
    int64_t sd1;
    float eps;
};

// ticket: the block ticket counter; launch_epoch: bumped once pre is published
template <int n_tokens, bool apply, bool fold, bool norm>
static __global__ void dsv4_hc_pre_fused_f32(
        const float * x, const float * w, const float * scale, const float * base,
        float * partials, float * dst, unsigned int * ticket_counter, unsigned int * launch_epoch, int64_t k, int64_t sx1, int64_t sw1, int64_t ss0,
        int64_t sb0, int64_t sd1, float rms_eps, float eps, int32_t n_iter, const dsv4_hc_pre_apply_args ap,
        const dsv4_hc_post_fold_args hp, const dsv4_hc_pre_norm_args np) {
    static_assert(apply || !norm, "norm needs apply");
    constexpr int nwarps = DSV4_HC_PRE_FUSED_THREADS/WARP_SIZE;
    // per token: the mixes, sum(x^2), and with norm the upper triangle of the streams' Gram matrix
    constexpr int nmix = DSV4_HC_MIX + 1 + (norm ? DSV4_HC_GRAM : 0);
    constexpr int nacc = n_tokens*nmix;
    // w may alias the fold's dst as far as the compiler knows, so stores ahead of the dot hold back its loads;
    // with more tokens, keeping the folded values live until the end costs more in spills
    constexpr bool fold_store_last = fold && n_tokens == 1;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    // read before the ticket, so the last block cannot have bumped it for this launch yet
    unsigned int epoch = 0;
    if (apply && threadIdx.x == 0) {
        epoch = __ldcg(launch_epoch);
    }

    const int64_t n_embd = k/DSV4_HC;
    float acc[nacc] = {};
    // each thread owns stream columns i0, all DSV4_HC streams of them, so the Gram products stay in registers
    for (int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i0 < n_embd; i0 += (int64_t) gridDim.x*blockDim.x) {
        float xs[n_tokens][DSV4_HC];
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            if constexpr (fold) {
                // same product and order as dsv4_hc_post_f32<true>; the apply below reads it back after the ticket
                float r[DSV4_HC];
#pragma unroll
                for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                    r[isrc] = hp.residual[i0*hp.sr0 + isrc*hp.sr1 + t*hp.sr2];
                }
                const float xb = hp.x[i0*hp.sx0 + t*hp.sx1];
#pragma unroll
                for (int ih = 0; ih < DSV4_HC; ++ih) {
                    float xv = __fmul_rn(xb, hp.post[ih*hp.sp0 + t*hp.sp1]);
#pragma unroll
                    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                        xv += r[isrc] * hp.comb[ih*hp.sc0 + isrc*hp.sc1 + t*hp.sc2];
                    }
                    xs[t][ih] = xv;
                    if constexpr (!fold_store_last) {
                        hp.dst[t*sx1 + ih*n_embd + i0] = xv;
                    }
                }
            } else {
#pragma unroll
                for (int ih = 0; ih < DSV4_HC; ++ih) {
                    xs[t][ih] = x[t*sx1 + ih*n_embd + i0];
                }
            }
        }
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            float wv[DSV4_HC_MIX];
#pragma unroll
            for (int j = 0; j < DSV4_HC_MIX; ++j) {
                wv[j] = w[j*sw1 + ih*n_embd + i0];
            }
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
                for (int j = 0; j < DSV4_HC_MIX; ++j) {
                    acc[t*nmix + j] += wv[j]*xs[t][ih];
                }
                acc[t*nmix + DSV4_HC_MIX] += xs[t][ih]*xs[t][ih];
            }
        }
        if constexpr (norm) {
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                int g = DSV4_HC_MIX + 1;
#pragma unroll
                for (int ia = 0; ia < DSV4_HC; ++ia) {
#pragma unroll
                    for (int ib = ia; ib < DSV4_HC; ++ib) {
                        acc[t*nmix + g++] += xs[t][ia]*xs[t][ib];
                    }
                }
            }
        }
        if constexpr (fold_store_last) {
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
                for (int ih = 0; ih < DSV4_HC; ++ih) {
                    hp.dst[t*sx1 + ih*n_embd + i0] = xs[t][ih];
                }
            }
        }
    }

    __shared__ float red[nwarps][nacc];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    // all shuffles before the stores, so the independent reductions overlap
#pragma unroll
    for (int a = 0; a < nacc; ++a) {
        acc[a] = warp_reduce_sum(acc[a]);
    }
    if (lane == 0) {
#pragma unroll
        for (int a = 0; a < nacc; ++a) {
            red[warp][a] = acc[a];
        }
    }
    __syncthreads();

    for (int a = threadIdx.x; a < nacc; a += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int iw = 0; iw < nwarps; ++iw) {
            v += red[iw][a];
        }
        partials[blockIdx.x*nacc + a] = v;
    }

    const unsigned int ticket = ggml_cuda_block_ticket(ticket_counter);
    if (ticket != gridDim.x - 1) {
        if constexpr (apply) {
            // the host caps the grid at the resident block count, so the last ticket always gets scheduled
            __shared__ float pre[n_tokens*DSV4_HC];
            __shared__ float rs[norm ? n_tokens : 1];
            if (threadIdx.x == 0) {
                while (*(volatile unsigned int *) launch_epoch == epoch) {}
                __threadfence();
            }
            __syncthreads();
            if (threadIdx.x < n_tokens*DSV4_HC) {
                pre[threadIdx.x] = __ldcg(dst + (threadIdx.x / DSV4_HC)*sd1 + threadIdx.x % DSV4_HC);
            }
            if constexpr (norm) {
                if (threadIdx.x < n_tokens) {
                    rs[threadIdx.x] = __ldcg(np.rs + threadIdx.x);
                }
            }
            __syncthreads();

            const int64_t nr = ap.n_embd*n_tokens;
            for (int64_t ir = (int64_t) ticket*blockDim.x + threadIdx.x; ir < nr; ir += (int64_t) (gridDim.x - 1)*blockDim.x) {
                const int64_t i0 = ir % ap.n_embd;
                const int64_t it = ir / ap.n_embd;
                // same product and order as dsv4_hc_pre_f32<false>
                float sum = 0.0f;
#pragma unroll
                for (int ih = 0; ih < DSV4_HC; ++ih) {
                    // with fold, other blocks wrote x in this launch: bypass L1
                    const float xv = fold ? __ldcg(ap.x + i0*ap.sx0 + ih*ap.sx1 + it*ap.sx2) : ap.x[i0*ap.sx0 + ih*ap.sx1 + it*ap.sx2];
                    const float wv = pre[it*DSV4_HC + ih];
                    if (ih == 0) {
                        sum = xv * wv;
                    } else {
                        sum += xv * wv;
                    }
                }
                const float v = ap.scale * sum;
                ap.dst[i0*ap.sd0 + it*ap.sd1] = v;
                if constexpr (norm) {
                    // same order as rms_norm_f32 with a fused MUL
                    np.dst[i0 + it*np.sd1] = rs[it] * v * np.w[i0];
                }
            }
        }
        return;
    }
    __threadfence();

    // the params scale and base, loaded now so their latency hides under the partials round trip
    constexpr int nscale = 3; // pre, post, comb
    constexpr int nsb = nscale + DSV4_HC_MIX;
    static_assert(nsb <= nwarps*WARP_SIZE, "a thread per params weight");
    float sbv = 0.0f;
    if (threadIdx.x < nscale) {
        sbv = scale[threadIdx.x*ss0];
    } else if (threadIdx.x < nsb) {
        sbv = base[(threadIdx.x - nscale)*sb0];
    }

    // warp w sums partial rows w, w + nwarps, ...; lane a owns accumulator a, so the loads coalesce
    // and no shuffles are needed
    // a single token takes two accumulators per lane per pass, so its partials load in one round; more
    // tokens take one, to stay clear of spills
    constexpr int na = n_tokens == 1 ? 2 : 1;
    for (int a0 = lane; a0 < nacc; a0 += na*WARP_SIZE) {
        float pv[na][WARP_SIZE];
#pragma unroll
        for (int ia = 0; ia < na; ++ia) {
            const int a = a0 + ia*WARP_SIZE;
#pragma unroll
            for (int ib = 0; ib < WARP_SIZE; ++ib) {
                const unsigned int b = warp + ib*nwarps;
                pv[ia][ib] = a < nacc && b < gridDim.x ? __ldcg(partials + b*nacc + a) : 0.0f;
            }
        }
#pragma unroll
        for (int ia = 0; ia < na; ++ia) {
            const int a = a0 + ia*WARP_SIZE;
            float v = 0.0f;
#pragma unroll
            for (int ib = 0; ib < WARP_SIZE; ++ib) {
                v += pv[ia][ib];
            }
            if (a < nacc) {
                red[warp][a] = v;
            }
        }
    }
    __syncthreads();

    __shared__ float mixes[nacc];
    for (int a = threadIdx.x; a < nacc; a += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int iw = 0; iw < nwarps; ++iw) {
            v += red[iw][a];
        }
        mixes[a] = v;
    }
    __shared__ float scale_base[nsb];
    if (threadIdx.x < nsb) {
        scale_base[threadIdx.x] = sbv;
    }
    __syncthreads();

    // one warp per token: pre/post first so the waiting blocks can start, then the sinkhorn. A single token
    // runs its sinkhorn on the second warp instead, alongside pre/post; each warp scales the mixes it reads.
    static_assert(n_tokens <= nwarps, "one warp per token");
    constexpr bool comb_apart = n_tokens == 1;
    static_assert(!comb_apart || nwarps >= 2, "the sinkhorn needs its own warp");
    const int t = comb_apart ? 0 : warp;
    const bool pre_warp  = warp < n_tokens;
    const bool comb_warp = comb_apart ? warp == 1 : pre_warp;
    float * m = mixes + t*nmix;
    if (pre_warp || comb_warp) {
        const float rs = rsqrtf(m[DSV4_HC_MIX]/k + rms_eps);
        const int lo = pre_warp  ? 0           : 2*DSV4_HC;
        const int hi = comb_warp ? DSV4_HC_MIX : 2*DSV4_HC;
        if (lane >= lo && lane < hi) {
            m[lane] *= rs;
        }
        __syncwarp();
    }
    if (pre_warp) {
        const float p = dsv4_hc_params_pre_post(m, scale_base, scale_base + nscale, dst + t*sd1, 1, 1, 1, 1, eps);
        if constexpr (norm) {
            // sum(y^2) = scale^2 pre^T G pre over the stored upper triangle of G
            float pre[DSV4_HC];
#pragma unroll
            for (int ih = 0; ih < DSV4_HC; ++ih) {
                pre[ih] = __shfl_sync(0xffffffff, p, ih, WARP_SIZE);
            }
            float yy = 0.0f;
            int g = DSV4_HC_MIX + 1;
#pragma unroll
            for (int ia = 0; ia < DSV4_HC; ++ia) {
#pragma unroll
                for (int ib = ia; ib < DSV4_HC; ++ib) {
                    yy += (ia == ib ? 1.0f : 2.0f)*pre[ia]*pre[ib]*m[g++];
                }
            }
            if (lane == 0) {
                // the quadratic form can round below zero when the streams cancel
                np.rs[t] = rsqrtf(ap.scale*ap.scale*fmaxf(yy, 0.0f)/ap.n_embd + np.eps);
            }
        }
    }
    if constexpr (apply) {
        // with comb_apart only warp 0 wrote what is published, so the sinkhorn warp starts without waiting on it
        if constexpr (comb_apart) {
            __syncwarp();
        } else {
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            __threadfence();
            atomicExch(launch_epoch, epoch + 1);
        }
    }
    if (comb_warp) {
        dsv4_hc_params_comb(m, scale_base, scale_base + nscale, dst + t*sd1, 1, 1, 1, 1, eps, n_iter);
    }
}

bool ggml_cuda_dsv4_hc_pre_fused_supported(const ggml_tensor * rms, const ggml_tensor * mm, const ggml_tensor * params) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * w = mm->src[0];
    return x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && mm->src[1] == rms && params->src[0] == mm &&
        x->ne[1] >= 1 && x->ne[1] <= DSV4_HC_PRE_FUSED_MAX_NODE_TOKENS && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) &&
        w->ne[0] == x->ne[0] && w->ne[1] == DSV4_HC_MIX && w->ne[2] == 1 && w->ne[3] == 1 &&
        mm->ne[0] == DSV4_HC_MIX && mm->ne[1] == x->ne[1] && mm->ne[2] == 1 && mm->ne[3] == 1 &&
        params->src[1]->type == GGML_TYPE_F32 && params->src[2]->type == GGML_TYPE_F32 &&
        params->type == GGML_TYPE_F32 && params->nb[0] == sizeof(float) &&
        x->ne[0] % DSV4_HC == 0;
}

bool ggml_cuda_dsv4_hc_post_fold_supported(const ggml_tensor * hc_post, const ggml_tensor * rms) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * comb = hc_post->src[3];
    return hc_post->op == GGML_OP_DSV4_HC_POST && comb != nullptr && ggml_get_op_params_i32(hc_post, 0) == 0 &&
        hc_post->type == GGML_TYPE_F32 && hc_post->src[0]->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 &&
        hc_post->src[2]->type == GGML_TYPE_F32 && comb->type == GGML_TYPE_F32 &&
        residual->ne[1] == DSV4_HC && hc_post->ne[1] == DSV4_HC && ggml_is_contiguous(hc_post) &&
        ggml_cuda_is_whole_reshape(x, hc_post) && x->ne[1] == hc_post->ne[2];
}

bool ggml_cuda_dsv4_hc_pre_norm_supported(const ggml_tensor * x, const ggml_tensor * hc_pre, const ggml_tensor * rms,
        const ggml_tensor * mul) {
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != hc_pre || rms->type != GGML_TYPE_F32 ||
            mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms)) {
        return false;
    }
    // the norm comes from the Gram matrix of the streams the hc_pre dot reads, so they must be what it mixes
    if (!ggml_is_contiguous(hc_pre->src[0]) || !ggml_cuda_is_whole_reshape(x, hc_pre->src[0])) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    return w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == hc_pre->ne[0] && ggml_nrows(w) == 1 &&
        mul->type == GGML_TYPE_F32 && ggml_are_same_shape(mul, hc_pre) && mul->nb[0] == sizeof(float);
}

bool ggml_cuda_dsv4_hc_pre_apply_supported(const ggml_tensor * params, const ggml_tensor * hc_pre) {
    const ggml_tensor * x   = hc_pre->src[0];
    const ggml_tensor * pre = hc_pre->src[1];
    return hc_pre->op == GGML_OP_DSV4_HC_PRE && ggml_get_op_params_i32(hc_pre, 1) == 0 &&
        hc_pre->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 &&
        pre->view_src == params && pre->view_offs == 0 && pre->nb[0] == params->nb[0] && pre->nb[1] == params->nb[1] &&
        pre->ne[0] == DSV4_HC && pre->ne[1] == params->ne[1] &&
        x->ne[1] == DSV4_HC && x->ne[2] == params->ne[1] && x->ne[3] == 1 &&
        hc_pre->ne[0] == x->ne[0] && hc_pre->ne[1] == x->ne[2];
}

using dsv4_hc_pre_fused_kernel_t = decltype(&dsv4_hc_pre_fused_f32<1, false, false, false>);

// indexed [apply][fold][norm]; norm needs apply
template <int NT>
static dsv4_hc_pre_fused_kernel_t dsv4_hc_pre_fused_kernel(bool apply, bool fold, bool norm) {
    static const dsv4_hc_pre_fused_kernel_t kernels[2][2][2] = {
        { { dsv4_hc_pre_fused_f32<NT, false, false, false>, nullptr },
          { dsv4_hc_pre_fused_f32<NT, false, true,  false>, nullptr } },
        { { dsv4_hc_pre_fused_f32<NT, true,  false, false>, dsv4_hc_pre_fused_f32<NT, true, false, true> },
          { dsv4_hc_pre_fused_f32<NT, true,  true,  false>, dsv4_hc_pre_fused_f32<NT, true, true,  true> } },
    };
    return kernels[apply][fold][norm];
}

static dsv4_hc_pre_fused_kernel_t dsv4_hc_pre_fused_kernel(int n_tokens, bool apply, bool fold, bool norm) {
    switch (n_tokens) {
        case 1: return dsv4_hc_pre_fused_kernel<1>(apply, fold, norm);
        case 2: return dsv4_hc_pre_fused_kernel<2>(apply, fold, norm);
        case 3: return dsv4_hc_pre_fused_kernel<3>(apply, fold, norm);
        case 4: return dsv4_hc_pre_fused_kernel<4>(apply, fold, norm);
        default: GGML_ABORT("unsupported token count");
    }
}

// co-resident blocks of an apply kernel, whose mixing blocks spin until the last block publishes
static int dsv4_hc_pre_fused_max_resident(int device, dsv4_hc_pre_fused_kernel_t kernel, int n_tokens, bool fold, bool norm) {
    static int occ[GGML_CUDA_MAX_DEVICES][DSV4_HC_PRE_FUSED_MAX_TOKENS][2][2] = {};
    int & o = occ[device][n_tokens - 1][fold][norm];
    if (o == 0) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, (const void *) kernel, DSV4_HC_PRE_FUSED_THREADS, 0));
    }
    return o * ggml_cuda_info().devices[device].nsm;
}

void ggml_cuda_op_dsv4_hc_pre_fused(ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms, const ggml_tensor * mm, ggml_tensor * params, ggml_tensor * hc_pre,
        ggml_tensor * hc_post, ggml_tensor * norm) {
    GGML_ASSERT(hc_pre || !norm);
    const ggml_tensor * x     = rms->src[0];
    const ggml_tensor * w     = mm->src[0];
    const ggml_tensor * scale = params->src[1];
    const ggml_tensor * base  = params->src[2];

    const int64_t k  = x->ne[0];
    const int     nt = (int) x->ne[1];
    // tokens are independent, so more than a launch takes run as balanced chunks
    const int nchunk = (nt + DSV4_HC_PRE_FUSED_MAX_TOKENS - 1)/DSV4_HC_PRE_FUSED_MAX_TOKENS;
    const int ntc    = (nt + nchunk - 1)/nchunk;
    // a stream column per thread, at least two blocks: with apply, the last block computes params while the others mix
    const int nthreads = DSV4_HC_PRE_FUSED_THREADS;
    const int nblocks_max = (int) std::max<int64_t>(2, std::min<int64_t>(nthreads, k/DSV4_HC/nthreads));

    // the norm's rms scales follow the block partials
    const size_t nmix = DSV4_HC_MIX + 1 + (norm ? DSV4_HC_GRAM : 0);
    ggml_cuda_pool_alloc<float> partials(ctx.pool(), nblocks_max*ntc*nmix + (norm ? ntc : 0));

    const float rms_eps = ggml_get_op_params_f32(rms, 0);
    const float eps     = ggml_get_op_params_f32(params, 0);
    const int32_t n_iter = ggml_get_op_params_i32(params, 1);

    dsv4_hc_pre_apply_args ap = {};
    if (hc_pre) {
        const ggml_tensor * hx = hc_pre->src[0];
        ap.x      = (const float *) hx->data;
        ap.dst    = (float *) hc_pre->data;
        ap.n_embd = hx->ne[0];
        ap.sx0    = hx->nb[0]/sizeof(float);
        ap.sx1    = hx->nb[1]/sizeof(float);
        ap.sx2    = hx->nb[2]/sizeof(float);
        ap.sd0    = hc_pre->nb[0]/sizeof(float);
        ap.sd1    = hc_pre->nb[1]/sizeof(float);
        ap.scale  = ggml_get_op_params_f32(hc_pre, 0);
    }

    dsv4_hc_post_fold_args hp = {};
    if (hc_post) {
        const ggml_tensor * px = hc_post->src[0];
        const ggml_tensor * pr = hc_post->src[1];
        const ggml_tensor * pp = hc_post->src[2];
        const ggml_tensor * pc = hc_post->src[3];
        hp.x        = (const float *) px->data;
        hp.residual = (const float *) pr->data;
        hp.post     = (const float *) pp->data;
        hp.comb     = (const float *) pc->data;
        hp.dst      = (float *) hc_post->data;
        hp.sx0 = px->nb[0]/sizeof(float); hp.sx1 = px->nb[1]/sizeof(float);
        hp.sr0 = pr->nb[0]/sizeof(float); hp.sr1 = pr->nb[1]/sizeof(float); hp.sr2 = pr->nb[2]/sizeof(float);
        hp.sp0 = pp->nb[0]/sizeof(float); hp.sp1 = pp->nb[1]/sizeof(float);
        hp.sc0 = pc->nb[0]/sizeof(float); hp.sc1 = pc->nb[1]/sizeof(float); hp.sc2 = pc->nb[2]/sizeof(float);
    }

    dsv4_hc_pre_norm_args np = {};
    if (norm) {
        const bool rms_first = norm->src[0]->op == GGML_OP_RMS_NORM && norm->src[0]->src[0] == hc_pre;
        np.w        = (const float *) norm->src[rms_first ? 1 : 0]->data;
        np.dst      = (float *) norm->data;
        np.sd1      = norm->nb[1]/sizeof(float);
        np.eps      = ggml_get_op_params_f32(norm->src[rms_first ? 0 : 1], 0);
    }

    const int64_t sx1 = x->nb[1]/sizeof(float);
    const int64_t sd1 = params->nb[1]/sizeof(float);
    for (int t0 = 0; t0 < nt; t0 += ntc) {
        const int ntk = std::min(ntc, nt - t0);
        const dsv4_hc_pre_fused_kernel_t kernel = dsv4_hc_pre_fused_kernel(ntk, hc_pre, hc_post, norm);
        int nblocks = nblocks_max;
        dsv4_hc_pre_apply_args apk = ap;
        dsv4_hc_post_fold_args hpk = hp;
        dsv4_hc_pre_norm_args  npk = np;
        if (hc_pre) {
            nblocks = std::min(nblocks, dsv4_hc_pre_fused_max_resident(ctx.device, kernel, ntk, hc_post, norm));
            apk.x   += t0*ap.sx2;
            apk.dst += t0*ap.sd1;
        }
        if (hc_post) {
            hpk.x        += t0*hp.sx1;
            hpk.residual += t0*hp.sr2;
            hpk.post     += t0*hp.sp1;
            hpk.comb     += t0*hp.sc2;
            hpk.dst      += t0*sx1;
        }
        if (norm) {
            npk.dst += t0*np.sd1;
            npk.rs   = partials.get() + nblocks*ntk*nmix;
        }

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                dim3(nblocks, 1, 1), dim3(nthreads, 1, 1), 0, ctx.stream());

        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data + t0*sx1, (const float *) w->data, (const float *) scale->data,
                (const float *) base->data, partials.get(), (float *) params->data + t0*sd1,
                ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_DSV4_HC_PRE),
                ggml_cuda_ticket_counter(ctx, GGML_CUDA_TICKET_DSV4_HC_PRE_EPOCH), k,
                sx1, int64_t(w->nb[1]/sizeof(float)),
                int64_t(scale->nb[0]/sizeof(float)), int64_t(base->nb[0]/sizeof(float)),
                sd1, rms_eps, eps, n_iter, apk, hpk, npk);
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    float comb[DSV4_HC*DSV4_HC];
    dsv4_hc_comb_sinkhorn(comb, mixes + it*sm1, scale[2*ss0], base, sm0, sb0, eps, n_iter);

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated, bool x_bf16 = false, bool w_bf16 = false>
static __global__ void dsv4_hc_pre_f32(
        const void * x_raw,
        const void * weights_raw,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        float xv;
        if constexpr (x_bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            xv = __bfloat162float(static_cast<const nv_bfloat16 *>(x_raw)[i0*sx0 + ih*sx1 + it*sx2]);
#else
            xv = static_cast<const float *>(x_raw)[i0*sx0 + ih*sx1 + it*sx2];
#endif
        } else {
            xv = static_cast<const float *>(x_raw)[i0*sx0 + ih*sx1 + it*sx2];
        }
        float wv;
        if constexpr (gated) {
            float raw_w;
            if constexpr (w_bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                raw_w = __bfloat162float(static_cast<const nv_bfloat16 *>(weights_raw)[i0*sw0 + ih*sw1 + it*sw2]);
#else
                raw_w = static_cast<const float *>(weights_raw)[i0*sw0 + ih*sw1 + it*sw2];
#endif
            } else {
                raw_w = static_cast<const float *>(weights_raw)[i0*sw0 + ih*sw1 + it*sw2];
            }
            wv = 1.0f / (1.0f + expf(-raw_w));
            const float product = __fmul_rn(xv, wv);
            sum = ih == 0 ? product : __fadd_rn(sum, product);
        } else {
            wv = static_cast<const float *>(weights_raw)[ih*sw0 + it*sw1];
            if (ih == 0) {
                sum = xv * wv;
            } else {
                sum += xv * wv;
            }
        }
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool gated, bool x_bf16, bool w_bf16 = false>
static __global__ void dsv4_hc_pre_vec4_f32(
        const void * x_raw,
        const void * weights_raw,
        float * dst,
        int64_t n4,
        int64_t sw0,
        int64_t sw1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;

    if (i4 >= n4) {
        return;
    }

    ggml_cuda_pdl_sync();

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        const int64_t idx4 = (it * DSV4_HC + ih) * n4 + i4;
        float4 xv;
        if constexpr (x_bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const uint2 raw = reinterpret_cast<const uint2 *>(x_raw)[idx4];
            const nv_bfloat162 b0 = *reinterpret_cast<const nv_bfloat162 *>(&raw.x);
            const nv_bfloat162 b1 = *reinterpret_cast<const nv_bfloat162 *>(&raw.y);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            xv = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
            xv = reinterpret_cast<const float4 *>(x_raw)[idx4];
#endif
        } else {
            xv = reinterpret_cast<const float4 *>(x_raw)[idx4];
        }

        if constexpr (gated) {
            float4 wv;
            if constexpr (w_bf16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                const uint2 raw = reinterpret_cast<const uint2 *>(weights_raw)[idx4];
                const nv_bfloat162 b0 = *reinterpret_cast<const nv_bfloat162 *>(&raw.x);
                const nv_bfloat162 b1 = *reinterpret_cast<const nv_bfloat162 *>(&raw.y);
                const float2 f0 = __bfloat1622float2(b0);
                const float2 f1 = __bfloat1622float2(b1);
                wv = make_float4(f0.x, f0.y, f1.x, f1.y);
#else
                wv = reinterpret_cast<const float4 *>(weights_raw)[idx4];
#endif
            } else {
                wv = reinterpret_cast<const float4 *>(weights_raw)[idx4];
            }
            const float gx = 1.0f / (1.0f + expf(-wv.x));
            const float gy = 1.0f / (1.0f + expf(-wv.y));
            const float gz = 1.0f / (1.0f + expf(-wv.z));
            const float gw = 1.0f / (1.0f + expf(-wv.w));
            const float px = __fmul_rn(xv.x, gx);
            const float py = __fmul_rn(xv.y, gy);
            const float pz = __fmul_rn(xv.z, gz);
            const float pw = __fmul_rn(xv.w, gw);
            if (ih == 0) {
                sx = px; sy = py; sz = pz; sw = pw;
            } else {
                sx = __fadd_rn(sx, px);
                sy = __fadd_rn(sy, py);
                sz = __fadd_rn(sz, pz);
                sw = __fadd_rn(sw, pw);
            }
        } else {
            const float wv = static_cast<const float *>(weights_raw)[ih*sw0 + it*sw1];
            if (ih == 0) {
                sx = xv.x * wv; sy = xv.y * wv; sz = xv.z * wv; sw = xv.w * wv;
            } else {
                sx += xv.x * wv; sy += xv.y * wv; sz += xv.z * wv; sw += xv.w * wv;
            }
        }
    }

    reinterpret_cast<float4 *>(dst)[it * n4 + i4] = make_float4(
        scale * sx, scale * sy, scale * sz, scale * sw);
}

static __device__ __forceinline__ float4 dsv4_ldcs_f4(const float4 * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return *p;
#else
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#endif
}

static __device__ __forceinline__ void dsv4_stcs_f4(float4 * p, float4 v) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    *p = v;
#else
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#endif
}

// GGML_QWEN4_HC_R16: 4-stream residual in BF16 (idx4 counts 4-element groups in both layouts).
template <bool R16>
static __device__ __forceinline__ float4 dsv4_ld_res4(const void * p, int64_t idx4) {
    if constexpr (R16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        uint2 u;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(reinterpret_cast<const uint2 *>(p) + idx4));
        const float2 a = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
#else
        const nv_bfloat16 * q = reinterpret_cast<const nv_bfloat16 *>(p) + idx4 * 4;
        return make_float4(__bfloat162float(q[0]), __bfloat162float(q[1]), __bfloat162float(q[2]), __bfloat162float(q[3]));
#endif
    }
    return dsv4_ldcs_f4(reinterpret_cast<const float4 *>(p) + idx4);
}

template <bool R16>
static __device__ __forceinline__ float4 dsv4_st_res4(void * p, int64_t idx4, float4 v) {
    if constexpr (R16) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
        const nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
        const uint32_t ua = *reinterpret_cast<const uint32_t *>(&a);
        const uint32_t ub = *reinterpret_cast<const uint32_t *>(&b);
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(reinterpret_cast<uint2 *>(p) + idx4), "r"(ua), "r"(ub));
        const float2 fa = __bfloat1622float2(a);
        const float2 fb = __bfloat1622float2(b);
        return make_float4(fa.x, fa.y, fb.x, fb.y);
#else
        nv_bfloat16 * q = reinterpret_cast<nv_bfloat16 *>(p) + idx4 * 4;
        q[0] = __float2bfloat16(v.x); q[1] = __float2bfloat16(v.y);
        q[2] = __float2bfloat16(v.z); q[3] = __float2bfloat16(v.w);
        return make_float4(__bfloat162float(q[0]), __bfloat162float(q[1]), __bfloat162float(q[2]), __bfloat162float(q[3]));
#endif
    }
    dsv4_stcs_f4(reinterpret_cast<float4 *>(p) + idx4, v);
    return v;
}

template <bool has_comb, bool R16 = false>
static __global__ void dsv4_hc_post_vec4_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        bool    from_inject,
        float   inject_scale) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;

    ggml_cuda_pdl_sync();

    __shared__ float s_pv[DSV4_HC];
    __shared__ float s_comb[DSV4_HC * DSV4_HC];
    if (threadIdx.x < DSV4_HC) {
        float pv = post[threadIdx.x * sp0 + it * sp1];
        if (from_inject) {
            const float scaled = __fmaf_rn(inject_scale, pv, 0.0f);
            pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
        s_pv[threadIdx.x] = pv;
    }
    if constexpr (has_comb) {
        if (threadIdx.x < DSV4_HC * DSV4_HC) {
            const int idst = threadIdx.x / DSV4_HC;
            const int isrc = threadIdx.x % DSV4_HC;
            s_comb[threadIdx.x] = comb[idst * sc0 + isrc * sc1 + it * sc2];
        }
    }
    __syncthreads();

    if (i4 >= n4) {
        return;
    }

    const float4 xv = reinterpret_cast<const float4 *>(x)[it * n4 + i4];
    const float4 * res4 = reinterpret_cast<const float4 *>(residual);
    float4 * dst4 = reinterpret_cast<float4 *>(dst);

    if constexpr (has_comb) {
        float4 r[DSV4_HC];
#pragma unroll
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            r[isrc] = res4[(it * DSV4_HC + isrc) * n4 + i4];
        }
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const float pv = s_pv[idst];
            float sx = __fmul_rn(xv.x, pv);
            float sy = __fmul_rn(xv.y, pv);
            float sz = __fmul_rn(xv.z, pv);
            float sw = __fmul_rn(xv.w, pv);
#pragma unroll
            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                const float c = s_comb[idst * DSV4_HC + isrc];
                sx += r[isrc].x * c;
                sy += r[isrc].y * c;
                sz += r[isrc].z * c;
                sw += r[isrc].w * c;
            }
            dst4[(it * DSV4_HC + idst) * n4 + i4] = make_float4(sx, sy, sz, sw);
        }
    } else {
#pragma unroll
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const float pv = s_pv[idst];
            const int64_t idx4 = (it * DSV4_HC + idst) * n4 + i4;
            if constexpr (R16) {
                const float4 rv = dsv4_ld_res4<true>(residual, idx4);
                dsv4_st_res4<true>(dst, idx4, make_float4(
                    __fadd_rn(__fmul_rn(xv.x, pv), rv.x),
                    __fadd_rn(__fmul_rn(xv.y, pv), rv.y),
                    __fadd_rn(__fmul_rn(xv.z, pv), rv.z),
                    __fadd_rn(__fmul_rn(xv.w, pv), rv.w)));
            } else {
                const float4 rv = res4[idx4];
                dst4[idx4] = make_float4(
                    __fadd_rn(__fmul_rn(xv.x, pv), rv.x),
                    __fadd_rn(__fmul_rn(xv.y, pv), rv.y),
                    __fadd_rn(__fmul_rn(xv.z, pv), rv.z),
                    __fadd_rn(__fmul_rn(xv.w, pv), rv.w));
            }
        }
    }
}

template <bool has_comb>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t tiles_per_token,
        int64_t hc,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        bool    from_inject,
        float   inject_scale) {
    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x / tiles_per_token;
    const int64_t tile = (int64_t) blockIdx.x - it*tiles_per_token;
    const int64_t i0 = tile*DSV4_HC_POST_TILE_EMBD + threadIdx.x;
    const int64_t idst = blockIdx.y * blockDim.y + threadIdx.y;

    ggml_cuda_pdl_sync();

    if (i0 >= n_embd || idst >= hc) {
        return;
    }

    float pv = post[idst*sp0 + it*sp1];
    if (from_inject) {
        // same SCALE -> SIGMOID -> SCALE boundaries as the unfused graph
        const float scaled = __fmaf_rn(inject_scale, pv, 0.0f);
        pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    float sum = __fmul_rn(x[i0*sx0 + it*sx1], pv);
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum = __fadd_rn(sum, residual[i0*sr0 + idst*sr1 + it*sr2]);
    }
    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_params(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mixes->ne[0] == 24);
    GGML_ASSERT(dst->ne[0] == 24);
    GGML_ASSERT(dst->ne[1] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == 24);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int tokens_per_block = 8;
    const dim3 block_dims(WARP_SIZE, tokens_per_block, 1);
    const dim3 grid_dims((n_tokens + tokens_per_block - 1) / tokens_per_block, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
            grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_params_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data,
            (float *) dst->data, n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float), nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool w_is_bf16) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const void * x_data = ctx.retained_bf16_activation_data(x);
    const bool x_is_bf16 = ctx.consume_bf16_activation(x);
    if (x_is_bf16) {
        GGML_ASSERT(ggml_is_contiguous(x));
    }
    if (w_is_bf16) {
        GGML_ASSERT(gated && ggml_is_contiguous(weights));
    }
#else
    const void * x_data = x->data;
    const bool x_is_bf16 = false;
    w_is_bf16 = false;
#endif

    const bool x_aligned = x_is_bf16
        ? ((uintptr_t(x_data) & 7) == 0)
        : ((uintptr_t(x_data) & 15) == 0);
    const bool w_aligned = !gated || (ggml_is_contiguous(weights) &&
        (w_is_bf16 ? ((uintptr_t(weights->data) & 7) == 0) : ((uintptr_t(weights->data) & 15) == 0)));
    const bool vec4_ok = hc == DSV4_HC && (n_embd % 4) == 0 &&
        n_tokens > 0 && n_tokens <= 65535 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(dst) &&
        x_aligned && w_aligned && ((uintptr_t(dst->data) & 15) == 0);

    if (vec4_ok) {
        const int block_size = 256;
        const int64_t n4 = n_embd / 4;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n4 + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        auto kernel = w_is_bf16
            ? (x_is_bf16 ? dsv4_hc_pre_vec4_f32<true, true, true> : dsv4_hc_pre_vec4_f32<true, false, true>)
            : (x_is_bf16
                ? (gated ? dsv4_hc_pre_vec4_f32<true,  true,  false> : dsv4_hc_pre_vec4_f32<false, true,  false>)
                : (gated ? dsv4_hc_pre_vec4_f32<true,  false, false> : dsv4_hc_pre_vec4_f32<false, false, false>));
        ggml_cuda_kernel_launch(kernel, launch_params,
                x_data, weights->data, (float *) dst->data,
                n4, nbw0 / sizeof(float), nbw1 / sizeof(float), scale);
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = w_is_bf16
        ? (x_is_bf16 ? dsv4_hc_pre_f32<true, true, true> : dsv4_hc_pre_f32<true, false, true>)
        : (x_is_bf16
            ? (gated ? dsv4_hc_pre_f32<true,  true,  false> : dsv4_hc_pre_f32<false, true,  false>)
            : (gated ? dsv4_hc_pre_f32<true,  false, false> : dsv4_hc_pre_f32<false, false, false>));
    ggml_cuda_kernel_launch(kernel, launch_params,
            x_data, weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ uint2 dsv4_f4_to_bf16x4(float4 v) {
    nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 out;
    out.x = *reinterpret_cast<const unsigned int *>(&b0);
    out.y = *reinterpret_cast<const unsigned int *>(&b1);
    return out;
}

static __device__ __forceinline__ float4 dsv4_bf16x4_to_f4(uint2 raw) {
    const nv_bfloat162 b0 = *reinterpret_cast<const nv_bfloat162 *>(&raw.x);
    const nv_bfloat162 b1 = *reinterpret_cast<const nv_bfloat162 *>(&raw.y);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
#endif

// Fused DSV4_HC_POST (identity comb, from_inject) + grouped RMS_NORM + MUL(w_norm)
// + optional MUL_MAT(w_inject [4*ne0, 4] BF16, xn).
// One 256-thread CTA per token reads block_out once, writes res_hc (F32) and xn (BF16 or F32),
// and computes the 4-row w_inject projection while xn is still in registers.
template <bool xn_bf16, bool has_inject, bool fast_2048, bool R16 = false>
static __global__ void dsv4_hc_post_rms_norm_inject_vec4(
        const float * __restrict__ x,
        const void * residual,
        const float * prev_inject,
        void * res_hc_dst,
        const float * __restrict__ w_norm,
        void * xn_dst,
        const void * __restrict__ w_inject_raw,
        float * inject_dst,
        int64_t n4,
        int64_t sp0,
        int64_t sp1,
        bool    from_inject,
        float   inject_scale,
        float   eps,
        bool    w_norm_grouped) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int64_t it  = blockIdx.x;

    __shared__ float s_pv[DSV4_HC];
    __shared__ float s_red[8 * DSV4_HC];

    if (tid < DSV4_HC) {
        float pv = prev_inject[tid * sp0 + it * sp1];
        if (from_inject) {
            const float scaled = __fmaf_rn(inject_scale, pv, 0.0f);
            pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
        }
        s_pv[tid] = pv;
    }
    __syncthreads();

    const float4 * x4   = reinterpret_cast<const float4 *>(x);
    const float4 * res4 = reinterpret_cast<const float4 *>(residual);
    float4 * dst4       = reinterpret_cast<float4 *>(res_hc_dst);
    const float4 * g4   = reinterpret_cast<const float4 *>(w_norm);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint2 * winj2 = reinterpret_cast<const uint2 *>(w_inject_raw);
#endif

    float inj_acc[DSV4_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float inv_ne0 = 1.0f / float(n4 * 4);

    if constexpr (fast_2048) {
        const float4 xv0 = x4[it * 512 + tid];
        const float4 xv1 = x4[it * 512 + tid + 256];

#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const float pv = s_pv[ih];
            const int64_t base0 = (it * DSV4_HC + ih) * 512 + tid;
            const int64_t base1 = base0 + 256;

            const float4 rv0 = dsv4_ld_res4<R16>(residual, base0);
            const float4 rv1 = dsv4_ld_res4<R16>(residual, base1);
            float4 v0 = make_float4(
                __fadd_rn(__fmul_rn(xv0.x, pv), rv0.x),
                __fadd_rn(__fmul_rn(xv0.y, pv), rv0.y),
                __fadd_rn(__fmul_rn(xv0.z, pv), rv0.z),
                __fadd_rn(__fmul_rn(xv0.w, pv), rv0.w));
            float4 v1 = make_float4(
                __fadd_rn(__fmul_rn(xv1.x, pv), rv1.x),
                __fadd_rn(__fmul_rn(xv1.y, pv), rv1.y),
                __fadd_rn(__fmul_rn(xv1.z, pv), rv1.z),
                __fadd_rn(__fmul_rn(xv1.w, pv), rv1.w));

            v0 = dsv4_st_res4<R16>(res_hc_dst, base0, v0);
            v1 = dsv4_st_res4<R16>(res_hc_dst, base1, v1);

            float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                     + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            ss = warp_reduce_sum(ss);
            if (lane == 0) {
                s_red[ih * 8 + warp_id] = ss;
            }
            __syncthreads();
            float total_ss = (lane < 8) ? s_red[ih * 8 + lane] : 0.0f;
            total_ss = warp_reduce_sum(total_ss);
            const float inv_rms = rsqrtf(total_ss * inv_ne0 + eps);

            const int64_t g_off = w_norm_grouped ? (int64_t(ih) * 512) : 0;
            const float4 gv0 = g4[g_off + tid];
            const float4 gv1 = g4[g_off + tid + 256];
            const float4 n0 = make_float4(
                v0.x * inv_rms * gv0.x, v0.y * inv_rms * gv0.y,
                v0.z * inv_rms * gv0.z, v0.w * inv_rms * gv0.w);
            const float4 n1 = make_float4(
                v1.x * inv_rms * gv1.x, v1.y * inv_rms * gv1.y,
                v1.z * inv_rms * gv1.z, v1.w * inv_rms * gv1.w);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if constexpr (xn_bf16) {
                const uint2 b0 = dsv4_f4_to_bf16x4(n0);
                const uint2 b1 = dsv4_f4_to_bf16x4(n1);
                reinterpret_cast<uint2 *>(xn_dst)[base0] = b0;
                reinterpret_cast<uint2 *>(xn_dst)[base1] = b1;
                if constexpr (has_inject) {
                    const float4 q0 = dsv4_bf16x4_to_f4(b0);
                    const float4 q1 = dsv4_bf16x4_to_f4(b1);
#pragma unroll
                    for (int k = 0; k < DSV4_HC; ++k) {
                        const int64_t w_base = (int64_t(k) * DSV4_HC + ih) * 512 + tid;
                        const float4 w0 = dsv4_bf16x4_to_f4(winj2[w_base]);
                        const float4 w1 = dsv4_bf16x4_to_f4(winj2[w_base + 256]);
                        inj_acc[k] += w0.x * q0.x + w0.y * q0.y + w0.z * q0.z + w0.w * q0.w
                                    + w1.x * q1.x + w1.y * q1.y + w1.z * q1.z + w1.w * q1.w;
                    }
                }
            } else {
                reinterpret_cast<float4 *>(xn_dst)[base0] = n0;
                reinterpret_cast<float4 *>(xn_dst)[base1] = n1;
                if constexpr (has_inject) {
                    const float4 q0 = dsv4_bf16x4_to_f4(dsv4_f4_to_bf16x4(n0));
                    const float4 q1 = dsv4_bf16x4_to_f4(dsv4_f4_to_bf16x4(n1));
#pragma unroll
                    for (int k = 0; k < DSV4_HC; ++k) {
                        const int64_t w_base = (int64_t(k) * DSV4_HC + ih) * 512 + tid;
                        const float4 w0 = dsv4_bf16x4_to_f4(winj2[w_base]);
                        const float4 w1 = dsv4_bf16x4_to_f4(winj2[w_base + 256]);
                        inj_acc[k] += w0.x * q0.x + w0.y * q0.y + w0.z * q0.z + w0.w * q0.w
                                    + w1.x * q1.x + w1.y * q1.y + w1.z * q1.z + w1.w * q1.w;
                    }
                }
            }
#else
            reinterpret_cast<float4 *>(xn_dst)[base0] = n0;
            reinterpret_cast<float4 *>(xn_dst)[base1] = n1;
#endif
        }
    } else {
#pragma unroll
        for (int ih = 0; ih < DSV4_HC; ++ih) {
            const float pv = s_pv[ih];
            const int64_t stream_base = (it * DSV4_HC + ih) * n4;
            float ss = 0.0f;
            for (int64_t i4 = tid; i4 < n4; i4 += 256) {
                const float4 xv = x4[it * n4 + i4];
                const float4 rv = res4[stream_base + i4];
                const float4 v = make_float4(
                    __fadd_rn(__fmul_rn(xv.x, pv), rv.x),
                    __fadd_rn(__fmul_rn(xv.y, pv), rv.y),
                    __fadd_rn(__fmul_rn(xv.z, pv), rv.z),
                    __fadd_rn(__fmul_rn(xv.w, pv), rv.w));
                dst4[stream_base + i4] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) {
                s_red[ih * 8 + warp_id] = ss;
            }
            __syncthreads();
            float total_ss = (lane < 8) ? s_red[ih * 8 + lane] : 0.0f;
            total_ss = warp_reduce_sum(total_ss);
            const float inv_rms = rsqrtf(total_ss * inv_ne0 + eps);

            const int64_t g_off = w_norm_grouped ? (int64_t(ih) * n4) : 0;
            for (int64_t i4 = tid; i4 < n4; i4 += 256) {
                const float4 v  = dst4[stream_base + i4];
                const float4 gv = g4[g_off + i4];
                const float4 nv = make_float4(
                    v.x * inv_rms * gv.x, v.y * inv_rms * gv.y,
                    v.z * inv_rms * gv.z, v.w * inv_rms * gv.w);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (xn_bf16) {
                    const uint2 bv = dsv4_f4_to_bf16x4(nv);
                    reinterpret_cast<uint2 *>(xn_dst)[stream_base + i4] = bv;
                    if constexpr (has_inject) {
                        const float4 qv = dsv4_bf16x4_to_f4(bv);
#pragma unroll
                        for (int k = 0; k < DSV4_HC; ++k) {
                            const float4 wv = dsv4_bf16x4_to_f4(winj2[(int64_t(k) * DSV4_HC + ih) * n4 + i4]);
                            inj_acc[k] += wv.x * qv.x + wv.y * qv.y + wv.z * qv.z + wv.w * qv.w;
                        }
                    }
                } else {
                    reinterpret_cast<float4 *>(xn_dst)[stream_base + i4] = nv;
                    if constexpr (has_inject) {
                        const float4 qv = dsv4_bf16x4_to_f4(dsv4_f4_to_bf16x4(nv));
#pragma unroll
                        for (int k = 0; k < DSV4_HC; ++k) {
                            const float4 wv = dsv4_bf16x4_to_f4(winj2[(int64_t(k) * DSV4_HC + ih) * n4 + i4]);
                            inj_acc[k] += wv.x * qv.x + wv.y * qv.y + wv.z * qv.z + wv.w * qv.w;
                        }
                    }
                }
#else
                reinterpret_cast<float4 *>(xn_dst)[stream_base + i4] = nv;
#endif
            }
        }
    }

    if constexpr (has_inject) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < DSV4_HC; ++k) {
            const float wsum = warp_reduce_sum(inj_acc[k]);
            if (lane == 0) {
                s_red[k * 8 + warp_id] = wsum;
            }
        }
        __syncthreads();
        if (tid < DSV4_HC) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_red[tid * 8 + w];
            }
            inject_dst[it * DSV4_HC + tid] = sum;
        }
    }
}

// Wave 26A: 4-stream-parallel (grid = (n_tokens, 4)) variant for low-token counts (n_tokens <= 128, n4 == 512).
// Launches 4x more CTAs across SMs and cuts 4 sequential RMSNorm barriers down to 1 barrier per CTA.
static __global__ void dsv4_inject_reduce4_kernel(
        const float * __restrict__ partial,
        float *       __restrict__ dst,
        int64_t n_tokens) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_tokens * DSV4_HC) {
        const int64_t it = idx >> 2;
        const int64_t k  = idx & 3;
        const float * p  = partial + it * (DSV4_HC * DSV4_HC);
        dst[idx] = ((p[0 * DSV4_HC + k] + p[1 * DSV4_HC + k]) + p[2 * DSV4_HC + k]) + p[3 * DSV4_HC + k];
    }
}

template <bool xn_bf16, bool has_inject>
static __global__ void dsv4_hc_post_rms_norm_inject_split4_vec4(
        const float * __restrict__ x,
        const float * residual,
        const float * prev_inject,
        float * res_hc_dst,
        const float * __restrict__ w_norm,
        void * xn_dst,
        const void * __restrict__ w_inject_raw,
        float * partial_inject_dst,
        int64_t sp0,
        int64_t sp1,
        bool    from_inject,
        float   inject_scale,
        float   eps,
        bool    w_norm_grouped) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int64_t it  = blockIdx.x;
    const int     ih  = blockIdx.y;

    __shared__ float s_red[8 * DSV4_HC];

    float pv = prev_inject[ih * sp0 + it * sp1];
    if (from_inject) {
        const float scaled = __fmaf_rn(inject_scale, pv, 0.0f);
        pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }

    const float4 * x4   = reinterpret_cast<const float4 *>(x);
    const float4 * res4 = reinterpret_cast<const float4 *>(residual);
    float4 * dst4       = reinterpret_cast<float4 *>(res_hc_dst);
    const float4 * g4   = reinterpret_cast<const float4 *>(w_norm);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint2 * winj2 = reinterpret_cast<const uint2 *>(w_inject_raw);
#endif

    const float4 xv0 = x4[it * 512 + tid];
    const float4 xv1 = x4[it * 512 + tid + 256];

    const int64_t base0 = (it * DSV4_HC + ih) * 512 + tid;
    const int64_t base1 = base0 + 256;
    const float4 rv0 = dsv4_ldcs_f4(res4 + base0);
    const float4 rv1 = dsv4_ldcs_f4(res4 + base1);
    const float4 v0 = make_float4(
        __fadd_rn(__fmul_rn(xv0.x, pv), rv0.x),
        __fadd_rn(__fmul_rn(xv0.y, pv), rv0.y),
        __fadd_rn(__fmul_rn(xv0.z, pv), rv0.z),
        __fadd_rn(__fmul_rn(xv0.w, pv), rv0.w));
    const float4 v1 = make_float4(
        __fadd_rn(__fmul_rn(xv1.x, pv), rv1.x),
        __fadd_rn(__fmul_rn(xv1.y, pv), rv1.y),
        __fadd_rn(__fmul_rn(xv1.z, pv), rv1.z),
        __fadd_rn(__fmul_rn(xv1.w, pv), rv1.w));

    dsv4_stcs_f4(dst4 + base0, v0);
    dsv4_stcs_f4(dst4 + base1, v1);

    float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
             + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    ss = warp_reduce_sum(ss);
    if (lane == 0) {
        s_red[warp_id] = ss;
    }
    __syncthreads();
    float total_ss = (lane < 8) ? s_red[lane] : 0.0f;
    total_ss = warp_reduce_sum(total_ss);
    const float inv_rms = rsqrtf(total_ss * (1.0f / 2048.0f) + eps);

    const int64_t g_off = w_norm_grouped ? (int64_t(ih) * 512) : 0;
    const float4 gv0 = g4[g_off + tid];
    const float4 gv1 = g4[g_off + tid + 256];
    const float4 n0 = make_float4(
        v0.x * inv_rms * gv0.x, v0.y * inv_rms * gv0.y,
        v0.z * inv_rms * gv0.z, v0.w * inv_rms * gv0.w);
    const float4 n1 = make_float4(
        v1.x * inv_rms * gv1.x, v1.y * inv_rms * gv1.y,
        v1.z * inv_rms * gv1.z, v1.w * inv_rms * gv1.w);

    float inj_acc[DSV4_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (xn_bf16) {
        const uint2 b0 = dsv4_f4_to_bf16x4(n0);
        const uint2 b1 = dsv4_f4_to_bf16x4(n1);
        reinterpret_cast<uint2 *>(xn_dst)[base0] = b0;
        reinterpret_cast<uint2 *>(xn_dst)[base1] = b1;
        if constexpr (has_inject) {
            const float4 q0 = dsv4_bf16x4_to_f4(b0);
            const float4 q1 = dsv4_bf16x4_to_f4(b1);
#pragma unroll
            for (int k = 0; k < DSV4_HC; ++k) {
                const int64_t w_base = (int64_t(k) * DSV4_HC + ih) * 512 + tid;
                const float4 w0 = dsv4_bf16x4_to_f4(winj2[w_base]);
                const float4 w1 = dsv4_bf16x4_to_f4(winj2[w_base + 256]);
                inj_acc[k] = w0.x * q0.x + w0.y * q0.y + w0.z * q0.z + w0.w * q0.w
                           + w1.x * q1.x + w1.y * q1.y + w1.z * q1.z + w1.w * q1.w;
            }
        }
    } else {
        reinterpret_cast<float4 *>(xn_dst)[base0] = n0;
        reinterpret_cast<float4 *>(xn_dst)[base1] = n1;
        if constexpr (has_inject) {
            const float4 q0 = dsv4_bf16x4_to_f4(dsv4_f4_to_bf16x4(n0));
            const float4 q1 = dsv4_bf16x4_to_f4(dsv4_f4_to_bf16x4(n1));
#pragma unroll
            for (int k = 0; k < DSV4_HC; ++k) {
                const int64_t w_base = (int64_t(k) * DSV4_HC + ih) * 512 + tid;
                const float4 w0 = dsv4_bf16x4_to_f4(winj2[w_base]);
                const float4 w1 = dsv4_bf16x4_to_f4(winj2[w_base + 256]);
                inj_acc[k] = w0.x * q0.x + w0.y * q0.y + w0.z * q0.z + w0.w * q0.w
                           + w1.x * q1.x + w1.y * q1.y + w1.z * q1.z + w1.w * q1.w;
            }
        }
    }
#else
    GGML_UNUSED(w_inject_raw);
    reinterpret_cast<float4 *>(xn_dst)[base0] = n0;
    reinterpret_cast<float4 *>(xn_dst)[base1] = n1;
#endif

    if constexpr (has_inject) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < DSV4_HC; ++k) {
            const float wsum = warp_reduce_sum(inj_acc[k]);
            if (lane == 0) {
                s_red[k * 8 + warp_id] = wsum;
            }
        }
        __syncthreads();
        if (tid < DSV4_HC) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_red[tid * 8 + w];
            }
            partial_inject_dst[(it * DSV4_HC + ih) * DSV4_HC + tid] = sum;
        }
    } else {
        GGML_UNUSED_VARS(partial_inject_dst, inj_acc);
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_inject(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * post,
        const ggml_tensor * rms,
        ggml_tensor * mul,
        const ggml_tensor * mul_src,
        bool retain_bf16,
        const ggml_tensor * w_inject,
        ggml_tensor * inject_dst,
        void * xn_dst_override,
        float * inject_tmp,
        bool r16) {
    const ggml_tensor * x           = post->src[0];
    const ggml_tensor * residual    = post->src[1];
    const ggml_tensor * prev_inject = post->src[2];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t n4       = n_embd / 4;
    const bool from_inject  = ggml_get_op_params_i32(post, 0) != 0;
    const float inject_scale = ggml_get_op_params_f32(post, 1);
    const float eps = ggml_get_op_params_f32(rms, 0);
    const bool w_norm_grouped = mul_src->ne[1] == DSV4_HC;
    const bool has_inject = (w_inject != nullptr && inject_dst != nullptr);

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_ASSERT(!retain_bf16 && !has_inject);
#endif

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned int) n_tokens, 1, 1);
    cudaStream_t stream = ctx.stream();

    const int64_t sp0 = prev_inject->nb[0] / sizeof(float);
    const int64_t sp1 = prev_inject->nb[1] / sizeof(float);
    const float * x_d        = (const float *) x->data;
    const float * res_d      = (const float *) residual->data;
    const float * pinj_d     = (const float *) prev_inject->data;
    float *       res_hc_d   = (float *) post->data;
    const float * w_norm_d   = (const float *) mul_src->data;
    void *        xn_d       = xn_dst_override ? xn_dst_override : mul->data;
    const void *  w_inj_d    = w_inject ? w_inject->data : nullptr;
    float *       inj_dst_d  = inject_tmp ? inject_tmp : (inject_dst ? (float *) inject_dst->data : nullptr);

    if (n4 == 512) {
        if (r16) {
            auto launch_r16 = [&](auto xb_tag, auto inj_tag) {
                constexpr bool XB  = decltype(xb_tag)::value;
                constexpr bool INJ = decltype(inj_tag)::value;
                dsv4_hc_post_rms_norm_inject_vec4<XB, INJ, true, true><<<grid_dims, block_dims, 0, stream>>>(
                    x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                    n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
            };
            if (retain_bf16) {
                if (has_inject) { launch_r16(std::true_type{}, std::true_type{}); } else { launch_r16(std::true_type{}, std::false_type{}); }
            } else {
                if (has_inject) { launch_r16(std::false_type{}, std::true_type{}); } else { launch_r16(std::false_type{}, std::false_type{}); }
            }
        } else {
            bool use_split4 = (n_tokens >= 1 && n_tokens <= 128);
            ggml_cuda_pool_alloc<float> split4_partial;
            if (use_split4 && has_inject) {
                try {
                    split4_partial.alloc(ctx.pool(), (size_t) n_tokens * DSV4_HC * DSV4_HC);
                } catch (const ggml_cuda_pool_alloc_failure &) {
                    use_split4 = false;
                }
            }
            if (use_split4) {
                const dim3 grid_split4((unsigned int) n_tokens, DSV4_HC, 1);
                if (retain_bf16) {
                    if (has_inject) {
                        dsv4_hc_post_rms_norm_inject_split4_vec4<true, true><<<grid_split4, block_dims, 0, stream>>>(
                            x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, split4_partial.get(),
                            sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                    } else {
                        dsv4_hc_post_rms_norm_inject_split4_vec4<true, false><<<grid_split4, block_dims, 0, stream>>>(
                            x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, nullptr,
                            sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                    }
                } else {
                    if (has_inject) {
                        dsv4_hc_post_rms_norm_inject_split4_vec4<false, true><<<grid_split4, block_dims, 0, stream>>>(
                            x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, split4_partial.get(),
                            sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                    } else {
                        dsv4_hc_post_rms_norm_inject_split4_vec4<false, false><<<grid_split4, block_dims, 0, stream>>>(
                            x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, nullptr,
                            sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                    }
                }
                if (has_inject) {
                    const dim3 red_grid((unsigned int) ((n_tokens * DSV4_HC + 255) / 256));
                    dsv4_inject_reduce4_kernel<<<red_grid, block_dims, 0, stream>>>(
                        split4_partial.get(), inj_dst_d, n_tokens);
                }
            } else if (retain_bf16) {
                if (has_inject) {
                    dsv4_hc_post_rms_norm_inject_vec4<true, true, true><<<grid_dims, block_dims, 0, stream>>>(
                        x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                        n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                } else {
                    dsv4_hc_post_rms_norm_inject_vec4<true, false, true><<<grid_dims, block_dims, 0, stream>>>(
                        x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                        n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                }
            } else {
                if (has_inject) {
                    dsv4_hc_post_rms_norm_inject_vec4<false, true, true><<<grid_dims, block_dims, 0, stream>>>(
                        x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                        n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                } else {
                    dsv4_hc_post_rms_norm_inject_vec4<false, false, true><<<grid_dims, block_dims, 0, stream>>>(
                        x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                        n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
                }
            }
        }
    } else {
        if (retain_bf16) {
            if (has_inject) {
                dsv4_hc_post_rms_norm_inject_vec4<true, true, false><<<grid_dims, block_dims, 0, stream>>>(
                    x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                    n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
            } else {
                dsv4_hc_post_rms_norm_inject_vec4<true, false, false><<<grid_dims, block_dims, 0, stream>>>(
                    x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                    n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
            }
        } else {
            if (has_inject) {
                dsv4_hc_post_rms_norm_inject_vec4<false, true, false><<<grid_dims, block_dims, 0, stream>>>(
                    x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                    n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
            } else {
                dsv4_hc_post_rms_norm_inject_vec4<false, false, false><<<grid_dims, block_dims, 0, stream>>>(
                    x_d, res_d, pinj_d, res_hc_d, w_norm_d, xn_d, w_inj_d, inj_dst_d,
                    n4, sp0, sp1, from_inject, inject_scale, eps, w_norm_grouped);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (has_inject && inject_tmp != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            inject_dst->data, inject_tmp, (size_t) DSV4_HC * (size_t) n_tokens * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
}

// Wave 5B: Fused BF16 hc_up GEMM + gated DSV4_HC_PRE in one Tensor-Core pass (SM80+).
// Computes gate[d, ih, t] = dot(w_up[ih*n_embd + d, :], bf16(lo[:, t])) in FP32 accumulators
// without materializing the 4*n_embd*T gate tensor or rounding gate to BF16, then applies
// sigmoid(gate) * xn[d, ih, t] and averages across the 4 HC streams.
// Uses TM=64, TN=128, BK=32 with s_lo cached in shared memory across all 4 streams (32 KiB)
// and 2-stage cp.async double-buffered s_w (16 KiB) + ldmatrix.x4 (48 KiB total -> 2 CTAs/SM).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void dsv4_cp_async_16(void * smem_ptr, const void * glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    GGML_UNUSED_VARS(smem_ptr, glob_ptr);
#endif
}

static __device__ __forceinline__ void dsv4_ldmatrix_x4(
        uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
#else
    GGML_UNUSED_VARS(r0, r1, r2, r3, smem_ptr);
#endif
}

static constexpr int DSV4_HC_UP_PRE_SMEM_BYTES = 32 * 256 * 2 + 2 * 128 * 64 * 2; // 49152 bytes (48 KiB -> 2 CTAs/SM on sm_86+)

template <bool x_bf16>
static __global__ void __launch_bounds__(256, 2) dsv4_hc_up_pre_bf16_mma_kernel(
        const nv_bfloat16 * __restrict__ w_up,
        const float *       __restrict__ lo,
        const void *        __restrict__ x_raw,
        float *             __restrict__ dst,
        int64_t n_embd,
        int64_t K,
        int64_t n_tokens,
        float   scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static constexpr int TM     = 32;
    static constexpr int TN     = 128;
    static constexpr int BK     = 64;
    static constexpr int MAX_K  = 256;

    // 16 KiB s_lo (32 x 256 bf16, 128B-chunk XOR swizzled -> 0 bank conflicts)
    // + 32 KiB s_w (2 stages x 128 x 64 bf16, 128B-row XOR swizzled -> 0 bank conflicts) = 48 KiB (2 CTAs/SM).
    extern __shared__ __align__(16) uint8_t smem_raw[];
    nv_bfloat16 (*s_lo)[MAX_K]  = reinterpret_cast<nv_bfloat16 (*)[MAX_K]>(smem_raw);
    nv_bfloat16 (*s_w)[TN][BK]  = reinterpret_cast<nv_bfloat16 (*)[TN][BK]>(smem_raw + TM * MAX_K * sizeof(nv_bfloat16));

    const int tid      = threadIdx.x; // 0..255 (8 warps)
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int warp_m   = warp_id >> 2; // 0..1 (16 tokens per warp = 1 x m16)
    const int warp_n   = warp_id & 3;  // 0..3 (32 channels per warp = 4 x n8)
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_g = lane & 3;     // 0..3

    const int t0 = int(blockIdx.x) * TM;
    const int d0 = int(blockIdx.y) * TN;

    // Load entire lo[t0..t0+31, 0..K-1] F32 -> BF16 into s_lo ONCE across all 4 streams.
    const int n_k8 = int(K >> 3); // K / 8 (<= 32)
    const int total_lo_chunks = TM * n_k8;
    for (int idx = tid; idx < total_lo_chunks; idx += 256) {
        const int r  = idx / n_k8;
        const int c8 = idx - r * n_k8;
        const int c8_blk = c8 & ~7;
        const int c8_swz = c8_blk + ((c8 & 7) ^ (r & 7));
        const int64_t t = int64_t(t0) + r;
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (t < n_tokens) {
            const float4 * lp = reinterpret_cast<const float4 *>(lo + t * K + (c8 << 3));
            const float4 v0 = lp[0];
            const float4 v1 = lp[1];
            const nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v0.x, v0.y));
            const nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v0.z, v0.w));
            const nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v1.x, v1.y));
            const nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(v1.z, v1.w));
            packed.x = *reinterpret_cast<const uint32_t *>(&b0);
            packed.y = *reinterpret_cast<const uint32_t *>(&b1);
            packed.z = *reinterpret_cast<const uint32_t *>(&b2);
            packed.w = *reinterpret_cast<const uint32_t *>(&b3);
        }
        *reinterpret_cast<uint4 *>(&s_lo[r][c8_swz << 3]) = packed;
    }

    // 256 threads x 4 chunks of 8 BF16 (16B) = 16 KiB = entire 128 x 64 s_w stage.
    const int w_r0     = tid >> 3; // 0..31
    const int w_c8     = tid & 7;  // 0..7 (x8 bf16 = 64 = 128 bytes)
    const int w_c8_swz = w_c8 ^ (w_r0 & 7);

    auto load_w_stage = [&](int stg, int ih_idx, int k_off) {
        const int64_t row0 = int64_t(ih_idx) * n_embd + d0 + w_r0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            dsv4_cp_async_16(&s_w[stg][w_r0 + p * 32][w_c8_swz << 3],
                             w_up + (row0 + p * 32) * K + k_off + (w_c8 << 3));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w_stage(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        acc[ns][0] = 0.0f;
        acc[ns][1] = 0.0f;
        acc[ns][2] = 0.0f;
        acc[ns][3] = 0.0f;
    }

    int stage = 0;
    const int a_lane_r = lane & 15;
    const int a_lane_c = (lane >> 4);
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int64_t t_hi = int64_t(t0) + warp_m * 16 + group_id;
    const int64_t t_lo = t_hi + 8;
    const bool valid_hi = (t_hi < n_tokens);
    const bool valid_lo = (t_lo < n_tokens);

#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        // Prefetch x_raw for this stream into registers so HBM latency hides behind the K-loop MMAs.
        nv_bfloat162 xh_bf[4], xl_bf[4];
        float2       xh_f[4],  xl_f[4];
#pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int64_t d_col = int64_t(d0) + warp_n * 32 + ns * 8 + tid_in_g * 2;
            if constexpr (x_bf16) {
                xh_bf[ns] = valid_hi
                    ? *reinterpret_cast<const nv_bfloat162 *>(static_cast<const nv_bfloat16 *>(x_raw) + (t_hi * DSV4_HC + ih) * n_embd + d_col)
                    : __float2bfloat162_rn(0.0f);
                xl_bf[ns] = valid_lo
                    ? *reinterpret_cast<const nv_bfloat162 *>(static_cast<const nv_bfloat16 *>(x_raw) + (t_lo * DSV4_HC + ih) * n_embd + d_col)
                    : __float2bfloat162_rn(0.0f);
            } else {
                xh_f[ns] = valid_hi
                    ? *reinterpret_cast<const float2 *>(static_cast<const float *>(x_raw) + (t_hi * DSV4_HC + ih) * n_embd + d_col)
                    : make_float2(0.0f, 0.0f);
                xl_f[ns] = valid_lo
                    ? *reinterpret_cast<const float2 *>(static_cast<const float *>(x_raw) + (t_lo * DSV4_HC + ih) * n_embd + d_col)
                    : make_float2(0.0f, 0.0f);
            }
        }

        float gate[4][4];
#pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            gate[ns][0] = 0.0f;
            gate[ns][1] = 0.0f;
            gate[ns][2] = 0.0f;
            gate[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < int(K); k0 += BK) {
            const bool has_next_k  = (k0 + BK < int(K));
            const bool has_next_ih = (!has_next_k && ih + 1 < DSV4_HC);
            if (has_next_k) {
                load_w_stage(stage ^ 1, ih, k0 + BK);
            } else if (has_next_ih) {
                load_w_stage(stage ^ 1, ih + 1, 0);
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int b_c8_loc = (ks << 1) + b_lane_c; // 0..7
                uint32_t b_frag[4][2];
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int br = warp_n * 32 + np * 16 + b_lane_r;
                    const int bc_swz = b_c8_loc ^ (br & 7);
                    dsv4_ldmatrix_x4(b_frag[np * 2 + 0][0], b_frag[np * 2 + 0][1],
                                     b_frag[np * 2 + 1][0], b_frag[np * 2 + 1][1],
                                     &s_w[stage][br][bc_swz << 3]);
                }

                const int k_c8_abs = (k0 >> 3) + (ks << 1) + a_lane_c;
                const int k_c8_blk = k_c8_abs & ~7;
                const int ar = warp_m * 16 + a_lane_r;
                const int ac_swz = k_c8_blk + ((k_c8_abs & 7) ^ (ar & 7));
                uint32_t a0, a1, a2, a3;
                dsv4_ldmatrix_x4(a0, a1, a2, a3, &s_lo[ar][ac_swz << 3]);
#pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(gate[ns][0]), "+f"(gate[ns][1]),
                          "+f"(gate[ns][2]), "+f"(gate[ns][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[ns][0]), "r"(b_frag[ns][1]));
                }
            }

            if (has_next_k) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                stage ^= 1;
            }
        }

        // Fuse sigmoid(gate) * prefetched x_raw while next stream's w_up cp.async is in flight.
#pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            if (valid_hi) {
                const float2 xv = x_bf16 ? __bfloat1622float2(xh_bf[ns]) : xh_f[ns];
                const float p0 = __fmul_rn(xv.x, __fdividef(1.0f, 1.0f + __expf(-gate[ns][0])));
                const float p1 = __fmul_rn(xv.y, __fdividef(1.0f, 1.0f + __expf(-gate[ns][1])));
                if (ih == 0) {
                    acc[ns][0] = p0;
                    acc[ns][1] = p1;
                } else {
                    acc[ns][0] = __fadd_rn(acc[ns][0], p0);
                    acc[ns][1] = __fadd_rn(acc[ns][1], p1);
                }
            }
            if (valid_lo) {
                const float2 xv = x_bf16 ? __bfloat1622float2(xl_bf[ns]) : xl_f[ns];
                const float p2 = __fmul_rn(xv.x, __fdividef(1.0f, 1.0f + __expf(-gate[ns][2])));
                const float p3 = __fmul_rn(xv.y, __fdividef(1.0f, 1.0f + __expf(-gate[ns][3])));
                if (ih == 0) {
                    acc[ns][2] = p2;
                    acc[ns][3] = p3;
                } else {
                    acc[ns][2] = __fadd_rn(acc[ns][2], p2);
                    acc[ns][3] = __fadd_rn(acc[ns][3], p3);
                }
            }
        }
        if (ih + 1 < DSV4_HC) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            stage ^= 1;
        }
    }

#pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        const int64_t d_col = int64_t(d0) + warp_n * 32 + ns * 8 + tid_in_g * 2;
        if (valid_hi) {
            *reinterpret_cast<float2 *>(dst + t_hi * n_embd + d_col) =
                make_float2(scale * acc[ns][0], scale * acc[ns][1]);
        }
        if (valid_lo) {
            *reinterpret_cast<float2 *>(dst + t_lo * n_embd + d_col) =
                make_float2(scale * acc[ns][2], scale * acc[ns][3]);
        }
    }
#else
    GGML_UNUSED_VARS(w_up, lo, x_raw, dst, n_embd, K, n_tokens, scale);
    NO_DEVICE_CODE;
#endif
}
static __global__ void dsv4_lo_to_bf16_kernel(
        const float * __restrict__ lo,
        nv_bfloat16 * __restrict__ lo_bf16,
        int64_t n_vec8) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) {
        return;
    }
    const float4 * lp = reinterpret_cast<const float4 *>(lo + idx * 8);
    const float4 v0 = lp[0];
    const float4 v1 = lp[1];
    const nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v0.x, v0.y));
    const nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v0.z, v0.w));
    const nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v1.x, v1.y));
    const nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(v1.z, v1.w));
    uint4 packed;
    packed.x = *reinterpret_cast<const uint32_t *>(&b0);
    packed.y = *reinterpret_cast<const uint32_t *>(&b1);
    packed.z = *reinterpret_cast<const uint32_t *>(&b2);
    packed.w = *reinterpret_cast<const uint32_t *>(&b3);
    reinterpret_cast<uint4 *>(lo_bf16)[idx] = packed;
}

// Wave 23B/24A: 1-warp (TM=16, TN=16, BK=64, 12 KiB SMEM, 0 __syncthreads) high-parallelism
// BF16 hc_up + gated DSV4_HC_PRE kernel for T <= 64 (128 CTAs at T<=16, 512 CTAs at T=64).
template <bool x_bf16, int TM = 16, bool LO_BF16 = false>
static __global__ void __launch_bounds__(TM * 2, (TM == 16) ? 4 : ((TM == 32) ? 4 : 2)) dsv4_hc_up_pre_bf16_mma_tn16_kernel(
        const nv_bfloat16 * __restrict__ w_up,
        const void *        __restrict__ lo_raw,
        const void *        __restrict__ x_raw,
        float *             __restrict__ dst,
        int64_t n_embd,
        int64_t K,
        int64_t n_tokens,
        float   scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static constexpr int TN       = 16;
    static constexpr int BK       = 64;
    static constexpr int MAX_K    = 256;
    static constexpr int NTHREADS = TM * 2;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    nv_bfloat16 (*s_lo)[MAX_K] = reinterpret_cast<nv_bfloat16 (*)[MAX_K]>(smem_raw);
    nv_bfloat16 (*s_w)[TN][BK] = reinterpret_cast<nv_bfloat16 (*)[TN][BK]>(smem_raw + TM * MAX_K * sizeof(nv_bfloat16));

    const int tid      = threadIdx.x;
    const int warp_m   = tid >> 5;
    const int lane     = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_g = lane & 3;

    const int t0 = int(blockIdx.x) * TM;
    const int d0 = int(blockIdx.y) * TN;

    auto load_w_stage = [&](int stg, int ih_idx, int k_off) {
#pragma unroll
        for (int c = tid; c < 128; c += NTHREADS) {
            const int w_r      = c >> 3;
            const int w_c8     = c & 7;
            const int w_c8_swz = w_c8 ^ (w_r & 7);
            const int64_t row  = int64_t(ih_idx) * n_embd + d0 + w_r;
            dsv4_cp_async_16(&s_w[stg][w_r][w_c8_swz << 3],
                             w_up + row * K + k_off + (w_c8 << 3));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w_stage(0, 0, 0);

    const int n_k8 = int(K >> 3);
    const int total_lo_chunks = TM * n_k8;
    if constexpr (LO_BF16) {
        const nv_bfloat16 * lo_b = static_cast<const nv_bfloat16 *>(lo_raw);
        for (int idx = tid; idx < total_lo_chunks; idx += NTHREADS) {
            const int r  = idx / n_k8;
            const int c8 = idx - r * n_k8;
            const int c8_blk = c8 & ~7;
            const int c8_swz = c8_blk + ((c8 & 7) ^ (r & 7));
            const int64_t t = int64_t(t0) + r;
            if (t < n_tokens) {
                dsv4_cp_async_16(&s_lo[r][c8_swz << 3], lo_b + t * K + (c8 << 3));
            } else {
                *reinterpret_cast<uint4 *>(&s_lo[r][c8_swz << 3]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    } else {
        const float * lo = static_cast<const float *>(lo_raw);
        for (int idx = tid; idx < total_lo_chunks; idx += NTHREADS) {
            const int r  = idx / n_k8;
            const int c8 = idx - r * n_k8;
            const int c8_blk = c8 & ~7;
            const int c8_swz = c8_blk + ((c8 & 7) ^ (r & 7));
            const int64_t t = int64_t(t0) + r;
            uint4 packed = make_uint4(0u, 0u, 0u, 0u);
            if (t < n_tokens) {
                const float4 * lp = reinterpret_cast<const float4 *>(lo + t * K + (c8 << 3));
                const float4 v0 = lp[0];
                const float4 v1 = lp[1];
                const nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v0.x, v0.y));
                const nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v0.z, v0.w));
                const nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v1.x, v1.y));
                const nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(v1.z, v1.w));
                packed.x = *reinterpret_cast<const uint32_t *>(&b0);
                packed.y = *reinterpret_cast<const uint32_t *>(&b1);
                packed.z = *reinterpret_cast<const uint32_t *>(&b2);
                packed.w = *reinterpret_cast<const uint32_t *>(&b3);
            }
            *reinterpret_cast<uint4 *>(&s_lo[r][c8_swz << 3]) = packed;
        }
    }

    asm volatile("cp.async.wait_group 0;\n");
    if constexpr (NTHREADS > 32) {
        __syncthreads();
    } else {
        __syncwarp();
    }

    float acc[2][4];
#pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        acc[ns][0] = 0.0f; acc[ns][1] = 0.0f; acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
    }

    int stage = 0;
    const int a_lane_r = lane & 15;
    const int a_lane_c = (lane >> 4);
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

#pragma unroll
    for (int ih = 0; ih < DSV4_HC; ++ih) {
        float gate[2][4];
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            gate[ns][0] = 0.0f; gate[ns][1] = 0.0f; gate[ns][2] = 0.0f; gate[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < int(K); k0 += BK) {
            const bool has_next_k  = (k0 + BK < int(K));
            const bool has_next_ih = (!has_next_k && ih + 1 < DSV4_HC);
            if (has_next_k) {
                load_w_stage(stage ^ 1, ih, k0 + BK);
            } else if (has_next_ih) {
                load_w_stage(stage ^ 1, ih + 1, 0);
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int b_c8_loc = (ks << 1) + b_lane_c;
                const int bc_swz   = b_c8_loc ^ (b_lane_r & 7);
                uint32_t b0, b1, b2, b3;
                dsv4_ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][b_lane_r][bc_swz << 3]);

                const int k_c8_abs = (k0 >> 3) + (ks << 1) + a_lane_c;
                const int k_c8_blk = k_c8_abs & ~7;
                const int ar       = warp_m * 16 + a_lane_r;
                const int ac_swz   = k_c8_blk + ((k_c8_abs & 7) ^ (ar & 7));
                uint32_t a0, a1, a2, a3;
                dsv4_ldmatrix_x4(a0, a1, a2, a3, &s_lo[ar][ac_swz << 3]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(gate[0][0]), "+f"(gate[0][1]), "+f"(gate[0][2]), "+f"(gate[0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(gate[1][0]), "+f"(gate[1][1]), "+f"(gate[1][2]), "+f"(gate[1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }

            if (has_next_k) {
                asm volatile("cp.async.wait_group 0;\n");
                if constexpr (NTHREADS > 32) {
                    __syncthreads();
                } else {
                    __syncwarp();
                }
                stage ^= 1;
            }
        }

        const int64_t t_hi = int64_t(t0) + warp_m * 16 + group_id;
        const int64_t t_lo = t_hi + 8;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int64_t d_col = int64_t(d0) + ns * 8 + tid_in_g * 2;
            if (t_hi < n_tokens) {
                const int64_t idx = (t_hi * DSV4_HC + ih) * n_embd + d_col;
                float2 xv;
                if constexpr (x_bf16) {
                    const nv_bfloat162 bx = *reinterpret_cast<const nv_bfloat162 *>(
                        static_cast<const nv_bfloat16 *>(x_raw) + idx);
                    xv = __bfloat1622float2(bx);
                } else {
                    xv = *reinterpret_cast<const float2 *>(static_cast<const float *>(x_raw) + idx);
                }
                const float p0 = __fmul_rn(xv.x, __fdividef(1.0f, 1.0f + __expf(-gate[ns][0])));
                const float p1 = __fmul_rn(xv.y, __fdividef(1.0f, 1.0f + __expf(-gate[ns][1])));
                if (ih == 0) {
                    acc[ns][0] = p0; acc[ns][1] = p1;
                } else {
                    acc[ns][0] = __fadd_rn(acc[ns][0], p0);
                    acc[ns][1] = __fadd_rn(acc[ns][1], p1);
                }
            }
            if (t_lo < n_tokens) {
                const int64_t idx = (t_lo * DSV4_HC + ih) * n_embd + d_col;
                float2 xv;
                if constexpr (x_bf16) {
                    const nv_bfloat162 bx = *reinterpret_cast<const nv_bfloat162 *>(
                        static_cast<const nv_bfloat16 *>(x_raw) + idx);
                    xv = __bfloat1622float2(bx);
                } else {
                    xv = *reinterpret_cast<const float2 *>(static_cast<const float *>(x_raw) + idx);
                }
                const float p2 = __fmul_rn(xv.x, __fdividef(1.0f, 1.0f + __expf(-gate[ns][2])));
                const float p3 = __fmul_rn(xv.y, __fdividef(1.0f, 1.0f + __expf(-gate[ns][3])));
                if (ih == 0) {
                    acc[ns][2] = p2; acc[ns][3] = p3;
                } else {
                    acc[ns][2] = __fadd_rn(acc[ns][2], p2);
                    acc[ns][3] = __fadd_rn(acc[ns][3], p3);
                }
            }
        }

        if (ih + 1 < DSV4_HC) {
            asm volatile("cp.async.wait_group 0;\n");
            if constexpr (NTHREADS > 32) {
                __syncthreads();
            } else {
                __syncwarp();
            }
            stage ^= 1;
        }
    }

    if (((uintptr_t) dst & 15) == 0) {
        if constexpr (NTHREADS > 32) {
            __syncthreads();
        } else {
            __syncwarp();
        }
        float (*s_out)[TN] = reinterpret_cast<float (*)[TN]>(smem_raw);
        const int r_hi = warp_m * 16 + group_id;
        const int r_lo = r_hi + 8;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c_loc = ns * 8 + tid_in_g * 2;
            *reinterpret_cast<float2 *>(&s_out[r_hi][c_loc]) = make_float2(scale * acc[ns][0], scale * acc[ns][1]);
            *reinterpret_cast<float2 *>(&s_out[r_lo][c_loc]) = make_float2(scale * acc[ns][2], scale * acc[ns][3]);
        }
        if constexpr (NTHREADS > 32) {
            __syncthreads();
        } else {
            __syncwarp();
        }
        const int o_r0 = tid >> 2;
        const int o_c4 = tid & 3;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = o_r0 + p * (TM / 2);
            const int64_t t = int64_t(t0) + r;
            if (t < n_tokens) {
                *reinterpret_cast<float4 *>(dst + t * n_embd + d0 + (o_c4 << 2)) =
                    *reinterpret_cast<const float4 *>(&s_out[r][o_c4 << 2]);
            }
        }
    } else {
        const int64_t t_hi = int64_t(t0) + warp_m * 16 + group_id;
        const int64_t t_lo = t_hi + 8;
#pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int64_t d_col = int64_t(d0) + ns * 8 + tid_in_g * 2;
            if (t_hi < n_tokens) {
                *reinterpret_cast<float2 *>(dst + t_hi * n_embd + d_col) =
                    make_float2(scale * acc[ns][0], scale * acc[ns][1]);
            }
            if (t_lo < n_tokens) {
                *reinterpret_cast<float2 *>(dst + t_lo * n_embd + d_col) =
                    make_float2(scale * acc[ns][2], scale * acc[ns][3]);
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, lo_raw, x_raw, dst, n_embd, K, n_tokens, scale);
    NO_DEVICE_CODE;
#endif
}
#endif

void ggml_cuda_op_dsv4_hc_up_pre_bf16_mma(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo,
        ggml_tensor * pre,
        const float * lo_override,
        void * mm_scratch,
        bool pre_overlaps_lo) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, w_up, lo, pre, lo_override, mm_scratch, pre_overlaps_lo);
    GGML_ABORT("ggml_cuda_op_dsv4_hc_up_pre_bf16_mma is only supported on CUDA SM80+");
#else
    const ggml_tensor * x = pre->src[0];
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t K        = w_up->ne[0];
    const float   scale    = ggml_get_op_params_f32(pre, 0);

    GGML_ASSERT(hc == DSV4_HC);
    GGML_ASSERT(n_embd % 128 == 0 && K > 0 && K % 64 == 0 && K <= 256);
    GGML_ASSERT(n_tokens > 0 && n_tokens <= INT_MAX);

    const void * x_data = ctx.retained_bf16_activation_data(x);
    const bool x_is_bf16 = ctx.consume_bf16_activation(x);
    if (x_is_bf16) {
        GGML_ASSERT(((uintptr_t) x_data & 3) == 0);
    } else {
        GGML_ASSERT(((uintptr_t) x_data & 7) == 0);
    }

    const float * lo_ptr = lo_override != nullptr ? lo_override : static_cast<const float *>(lo->data);
    GGML_ASSERT(((uintptr_t) lo_ptr & 15) == 0);

    cudaStream_t stream = ctx.stream();

    if (n_tokens <= 64) {
        constexpr int TM = 16;
        constexpr int smem_bytes = TM * 256 * 2 + 2 * 16 * 64 * 2; // 12 KiB
        const dim3 grid_tn16((unsigned int) ((n_tokens + TM - 1) / TM), (unsigned int) (n_embd / 16));
        const dim3 block_tn16(TM * 2);
        if (mm_scratch != nullptr) {
            const int64_t n_vec8 = (n_tokens * K) >> 3;
            dsv4_lo_to_bf16_kernel<<<(unsigned int) ((n_vec8 + 255) / 256), 256, 0, stream>>>(
                lo_ptr, static_cast<nv_bfloat16 *>(mm_scratch), n_vec8);
            if (x_is_bf16) {
                dsv4_hc_up_pre_bf16_mma_tn16_kernel<true, TM, true><<<grid_tn16, block_tn16, smem_bytes, stream>>>(
                    static_cast<const nv_bfloat16 *>(w_up->data), mm_scratch, x_data,
                    static_cast<float *>(pre->data), n_embd, K, n_tokens, scale);
            } else {
                dsv4_hc_up_pre_bf16_mma_tn16_kernel<false, TM, true><<<grid_tn16, block_tn16, smem_bytes, stream>>>(
                    static_cast<const nv_bfloat16 *>(w_up->data), mm_scratch, x_data,
                    static_cast<float *>(pre->data), n_embd, K, n_tokens, scale);
            }
        } else {
            if (x_is_bf16) {
                dsv4_hc_up_pre_bf16_mma_tn16_kernel<true, TM, false><<<grid_tn16, block_tn16, smem_bytes, stream>>>(
                    static_cast<const nv_bfloat16 *>(w_up->data), lo_ptr, x_data,
                    static_cast<float *>(pre->data), n_embd, K, n_tokens, scale);
            } else {
                dsv4_hc_up_pre_bf16_mma_tn16_kernel<false, TM, false><<<grid_tn16, block_tn16, smem_bytes, stream>>>(
                    static_cast<const nv_bfloat16 *>(w_up->data), lo_ptr, x_data,
                    static_cast<float *>(pre->data), n_embd, K, n_tokens, scale);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (pre_overlaps_lo && lo_override == nullptr) {
        GGML_ASSERT(mm_scratch != nullptr);
        CUDA_CHECK(cudaMemcpyAsync(
            mm_scratch, lo->data, ggml_nbytes(lo), cudaMemcpyDeviceToDevice, stream));
        lo_ptr = static_cast<const float *>(mm_scratch);
    }

    const dim3 grid_dims((unsigned int) ((n_tokens + 31) / 32), (unsigned int) (n_embd / 128));
    const dim3 block_dims(256);

    static std::atomic<bool> smem_attr_set[GGML_CUDA_MAX_DEVICES];
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES &&
            !smem_attr_set[ctx.device].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(dsv4_hc_up_pre_bf16_mma_kernel<true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, DSV4_HC_UP_PRE_SMEM_BYTES));
        CUDA_CHECK(cudaFuncSetAttribute(dsv4_hc_up_pre_bf16_mma_kernel<false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, DSV4_HC_UP_PRE_SMEM_BYTES));
        (void) cudaFuncSetAttribute(dsv4_hc_up_pre_bf16_mma_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaFuncSetAttribute(dsv4_hc_up_pre_bf16_mma_kernel<false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void) cudaGetLastError();
        smem_attr_set[ctx.device].store(true, std::memory_order_release);
    }

    if (x_is_bf16) {
        dsv4_hc_up_pre_bf16_mma_kernel<true><<<grid_dims, block_dims, DSV4_HC_UP_PRE_SMEM_BYTES, stream>>>(
            static_cast<const nv_bfloat16 *>(w_up->data),
            lo_ptr,
            x_data,
            static_cast<float *>(pre->data),
            n_embd, K, n_tokens, scale);
    } else {
        dsv4_hc_up_pre_bf16_mma_kernel<false><<<grid_dims, block_dims, DSV4_HC_UP_PRE_SMEM_BYTES, stream>>>(
            static_cast<const nv_bfloat16 *>(w_up->data),
            lo_ptr,
            x_data,
            static_cast<float *>(pre->data),
            n_embd, K, n_tokens, scale);
    }
    CUDA_CHECK(cudaGetLastError());
#endif
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_BF16);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == residual->type);
    const bool r16 = residual->type == GGML_TYPE_BF16;

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    GGML_ASSERT(hc > 0);

    const bool from_inject  = ggml_get_op_params_i32(dst, 0) != 0;
    const float inject_scale = ggml_get_op_params_f32(dst, 1);

    const bool vec4_ok = hc == DSV4_HC && (n_embd % 4) == 0 &&
        n_tokens > 0 && n_tokens <= 65535 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(residual) && ggml_is_contiguous(dst) &&
        (((uintptr_t(x->data) | uintptr_t(residual->data) | uintptr_t(dst->data)) & 15) == 0);
    if (vec4_ok) {
        const int64_t n4 = n_embd / 4;
        const int block_size = (n_tokens == 1 && n4 >= 256) ? 32 : 256;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((n4 + block_size - 1) / block_size, (unsigned int) n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        GGML_ASSERT(!r16 || comb == nullptr);
        auto kernel = r16 ? dsv4_hc_post_vec4_f32<false, true> : (comb ? dsv4_hc_post_vec4_f32<true> : dsv4_hc_post_vec4_f32<false>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
                n4,
                nbp0 / sizeof(float), nbp1 / sizeof(float),
                nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
                from_inject, inject_scale);
        return;
    }
    GGML_ASSERT(!r16 && "BF16 residual requires vec4_ok in dsv4_hc_post");

    const int64_t tiles_per_token = (n_embd + DSV4_HC_POST_TILE_EMBD - 1) / DSV4_HC_POST_TILE_EMBD;
    const dim3 block_dims(DSV4_HC_POST_TILE_EMBD, DSV4_HC, 1);
    const dim3 grid_dims(tiles_per_token*n_tokens, (hc + DSV4_HC - 1)/DSV4_HC, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? dsv4_hc_post_f32<true> : dsv4_hc_post_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, tiles_per_token, hc,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            from_inject, inject_scale);
}

void ggml_cuda_op_hc_combine_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * residual, const ggml_tensor * block,
        const ggml_tensor * repeated, const ggml_tensor * inject,
        ggml_tensor * dst, bool use_repeated_block) {
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(block->type    == GGML_TYPE_F32);
    GGML_ASSERT(repeated->type == GGML_TYPE_F32);
    GGML_ASSERT(inject->type   == GGML_TYPE_F32);
    GGML_ASSERT(dst->type      == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(residual));
    GGML_ASSERT(ggml_is_contiguous(block));
    GGML_ASSERT(ggml_is_contiguous(repeated));
    GGML_ASSERT(ggml_is_contiguous(inject));
    GGML_ASSERT(ggml_is_contiguous(dst));

    ggml_cuda_set_device(ctx.device);
    const int64_t n_embd = residual->ne[0];
    const int64_t hc = residual->ne[1];
    const float inv_hc = 1.0f / (float) hc;
    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, hc, residual->ne[2]);

    // This kernel has no ggml_cuda_pdl_sync(), so it must use ordinary stream
    // ordering rather than the PDL-capable ggml_cuda_kernel_launch() helper.
    if (use_repeated_block) {
        hc_combine_f32<true><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float *) residual->data, (const float *) repeated->data,
            (const float *) inject->data, (float *) dst->data,
            n_embd, hc, inv_hc);
    } else {
        hc_combine_f32<false><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const float *) residual->data, (const float *) block->data,
            (const float *) inject->data, (float *) dst->data,
            n_embd, hc, inv_hc);
    }
    CUDA_CHECK(cudaGetLastError());
}

// hc_mix: the gated pre-mix of one hyper-connection for a few tokens (decode and MTP verify).
// Two launches. The down + inject matvec folds in the per-stream RMSNorm: the warps of a block
// split hc_dim, so the block sees every stream whole and scales its partial dot products by the
// stream's norm. The up matvec applies the sigmoid gate and the stream mean. The bf16 weights
// are read once for all tokens.

static constexpr int DSV4_HC_MIX_DOWN_WARPS = 8; // split hc_dim, DSV4_HC_MIX_DOWN_WARPS/DSV4_HC per stream
static constexpr int DSV4_HC_MIX_UP_WARPS   = 8;

static __device__ __forceinline__ void dsv4_hc_bf16x8(const uint4 v, float * f) {
    const uint32_t u[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        f[2*k + 0] = __uint_as_float(u[k] << 16);
        f[2*k + 1] = __uint_as_float(u[k] & 0xffff0000u);
    }
}

static __device__ __forceinline__ uint4 dsv4_hc_stream_weight(const uint4 * p) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return *p;
#else
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}

template <int nt>
static __device__ __noinline__ float dsv4_hc_mix_norm_first_dot(
        const float * x, const float * gamma, const uint4 * w,
        const float (*ss)[nt], int t, int n_embd, float eps) {
    constexpr int parts = DSV4_HC_MIX_DOWN_WARPS / DSV4_HC;
    float sum = 0.0f;
    for (int h = 0; h < DSV4_HC; ++h) {
        float sq = 0.0f;
        for (int p = h*parts; p < (h + 1)*parts; ++p) {
            sq += ss[p][t];
        }
        const float s = rsqrtf(sq/n_embd + eps);
        for (int i = h*n_embd; i < (h + 1)*n_embd; i += 8) {
            float wf[8];
            dsv4_hc_bf16x8(dsv4_hc_stream_weight(w + i/8), wf);
            for (int k = 0; k < 8; ++k) {
                sum += wf[k] * ((s*x[i+k])*gamma[i+k]);
            }
        }
    }
    return sum;
}

template <int nt>
static __global__ void dsv4_hc_mix_down_bf16(
        const float * x, const float * gamma, const uint4 * w_down, const uint4 * w_inject,
        float * lo, float * inject, float * rs,
        const int n_embd, const int r,
        const int64_t sw_down, const int64_t sw_inject, const float eps, const float scale) {
    constexpr int W     = DSV4_HC_MIX_DOWN_WARPS;
    constexpr int parts = W/DSV4_HC;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int warp   = threadIdx.x / WARP_SIZE;
    const int lane   = threadIdx.x % WARP_SIZE;
    const int row    = blockIdx.x;
    const int hc_dim = DSV4_HC*n_embd;
    const int n8w    = hc_dim/8/W;

    const uint4 * w = row < r ? w_down + row*sw_down : w_inject + (row - r)*sw_inject;

    const float4 * x4 = (const float4 *) x;
    const float4 * g4 = (const float4 *) gamma;
    float acc[nt] = {};
    float ss[nt] = {};
#pragma unroll 2
    for (int j = warp*n8w + lane; j < (warp + 1)*n8w; j += WARP_SIZE) {
        float wf[8];
        dsv4_hc_bf16x8(dsv4_hc_stream_weight(w + j), wf);
        const float4 ga = g4[2*j + 0];
        const float4 gb = g4[2*j + 1];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 a = x4[t*(hc_dim/4) + 2*j + 0];
            const float4 b = x4[t*(hc_dim/4) + 2*j + 1];
            ss[t] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + b.x*b.x + b.y*b.y + b.z*b.z + b.w*b.w;
            const float xg[8] = { a.x*ga.x, a.y*ga.y, a.z*ga.z, a.w*ga.w, b.x*gb.x, b.y*gb.y, b.z*gb.z, b.w*gb.w };
            acc[t] += wf[0]*xg[0] + wf[1]*xg[1] + wf[2]*xg[2] + wf[3]*xg[3]
                    + wf[4]*xg[4] + wf[5]*xg[5] + wf[6]*xg[6] + wf[7]*xg[7];
        }
    }

    __shared__ float s_acc[W][nt];
    __shared__ float s_ss[W][nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        ss[t] = warp_reduce_sum(ss[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            s_acc[warp][t] = acc[t];
            s_ss[warp][t] = ss[t];
        }
    }
    __syncthreads();

    if (threadIdx.x >= nt) {
        return;
    }
    const int t = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        float sq = 0.0f;
        float d  = 0.0f;
#pragma unroll
        for (int p = h*parts; p < (h + 1)*parts; ++p) {
            sq += s_ss[p][t];
            d  += s_acc[p][t];
        }
        const float s = rsqrtf(sq/n_embd + eps);
        sum += s*d;
        if (row == 0) {
            rs[t*DSV4_HC + h] = s;
        }
    }

    // Applying RMS after the dot can overflow an intermediate even when the normalized dot is finite.
    if (!isfinite(sum)) {
        sum = dsv4_hc_mix_norm_first_dot<nt>(x + t*hc_dim, gamma, w, s_ss, t, n_embd, eps);
    }
    if (row < r) {
        const float v = scale*sum;
        lo[t*r + row] = v/(1.0f + expf(-v));
    } else {
        inject[t*DSV4_HC + row - r] = sum;
    }
}

template <int nt>
static __global__ void dsv4_hc_mix_up_bf16(
        const float * x, const float * gamma, const float * rs, const float * lo, const uint4 * w_up,
        float * mixed, const int n_embd, const int r, const int64_t sw_up, const float scale) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int h    = lane / 8; // lanes 8h..8h+7 reduce the gate row of stream h
    const int sub  = lane % 8;
    const int hc_dim = DSV4_HC*n_embd;
    const int i = blockIdx.x*DSV4_HC_MIX_UP_WARPS + warp;
    const int ih = i + n_embd*h;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    float xv[nt];
    const float gv = gamma[ih];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        xv[t] = x[t*hc_dim + ih];
    }

    extern __shared__ float4 lo_s4[]; // [nt][r/4]
    const float4 * lo4 = (const float4 *) lo;
    for (int k = threadIdx.x; k < nt*r/4; k += blockDim.x) {
        lo_s4[k] = lo4[k];
    }
    __syncthreads();

    const uint4 * w = w_up + ih*sw_up;
    float acc[nt] = {};
#pragma unroll 5
    for (int j = sub; j < r/8; j += 8) {
        float wf[8];
        dsv4_hc_bf16x8(dsv4_hc_stream_weight(w + j), wf);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 a = lo_s4[t*(r/4) + 2*j + 0];
            const float4 b = lo_s4[t*(r/4) + 2*j + 1];
            acc[t] += wf[0]*a.x + wf[1]*a.y + wf[2]*a.z + wf[3]*a.w
                    + wf[4]*b.x + wf[5]*b.y + wf[6]*b.z + wf[7]*b.w;
        }
    }

#pragma unroll
    for (int t = 0; t < nt; ++t) {
        float g = acc[t];
        g += __shfl_xor_sync(0xffffffff, g, 4, 8);
        g += __shfl_xor_sync(0xffffffff, g, 2, 8);
        g += __shfl_xor_sync(0xffffffff, g, 1, 8);
        // same product and stream order as dsv4_hc_pre_f32<true>
        const float xn = rs[t*DSV4_HC + h]*xv[t]*gv;
        const float p  = __fmul_rn(xn, 1.0f/(1.0f + expf(-g)));
        const float p1 = __shfl_sync(0xffffffff, p,  8, WARP_SIZE);
        const float p2 = __shfl_sync(0xffffffff, p, 16, WARP_SIZE);
        const float p3 = __shfl_sync(0xffffffff, p, 24, WARP_SIZE);
        if (lane == 0) {
            mixed[t*n_embd + i] = scale*__fadd_rn(__fadd_rn(__fadd_rn(p, p1), p2), p3);
        }
    }
}

template <int nt>
static void dsv4_hc_mix_launch(
        cudaStream_t stream, const float * x, const float * gamma, const uint4 * w_down, const uint4 * w_inject,
        const uint4 * w_up, float * lo, float * rs, float * mixed, float * inject, int n_embd, int r, int n_inject,
        int64_t sw_down, int64_t sw_inject, int64_t sw_up, float eps, float scale) {
    const int n_rows = r + n_inject;
    const ggml_cuda_kernel_launch_params down(dim3(n_rows),
            dim3(DSV4_HC_MIX_DOWN_WARPS*WARP_SIZE), 0, stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_down_bf16<nt>, down,
            x, gamma, w_down, w_inject, lo, inject, rs, n_embd, r, sw_down, sw_inject, eps, scale);

    // The support predicate requires n_embd divisible by 16, hence every output warp is live.
    static_assert(16 % DSV4_HC_MIX_UP_WARPS == 0);
    const ggml_cuda_kernel_launch_params up(dim3(n_embd/DSV4_HC_MIX_UP_WARPS),
            dim3(DSV4_HC_MIX_UP_WARPS*WARP_SIZE), nt*r*sizeof(float), stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_up_bf16<nt>, up,
            x, gamma, rs, lo, w_up, mixed, n_embd, r, sw_up, scale);
}

// High-bandwidth T=1 BF16 dsv4_hc_mix path:
// - down_splitk: RPB=4 rows/CTA x KS=8 split-K (520 CTAs, 4 warps = 1 warp/stream, zero smem/sync,
//   4x less x+gamma L2 traffic and 4x weight MLP, eliminates 260-CTA tail wave on 188-SM Blackwell).
// - down_reduce: 1 thread/row deterministic reduction over coalesced [KS][DSV4_HC][n_rows] partials.
// - up_fast: 1 warp/row, 2 warps/CTA (1024 CTAs, zero smem/sync, full 512-byte coalesced bursts
//   with all 4 streams preloaded in parallel and lo held in registers).
static constexpr int DSV4_HC_MIX_T1_RPB = 4;
static constexpr int DSV4_HC_MIX_T1_KS  = 8;

static __global__ void dsv4_hc_mix_down_bf16_t1_splitk(
        const float * x,
        const float * gamma,
        const uint4 * w_down,
        const uint4 * w_inject,
        float * partials,
        float * ss_partials,
        const int n_embd,
        const int r,
        const int n_rows,
        const int64_t sw_down,
        const int64_t sw_inject) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x;
    const int h      = threadIdx.y; // 0..DSV4_HC-1
    const int row0   = blockIdx.x * DSV4_HC_MIX_T1_RPB;
    const int ks     = blockIdx.y;  // 0..KS-1
    const int chunk8 = (n_embd / 8) / DSV4_HC_MIX_T1_KS;
    const int j0     = h * (n_embd / 8) + ks * chunk8;
    const int j1     = j0 + chunk8;

    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const float4 * g4 = reinterpret_cast<const float4 *>(gamma);

    float acc[DSV4_HC_MIX_T1_RPB] = {};
    float ss = 0.0f;

    for (int j = j0 + lane; j < j1; j += WARP_SIZE) {
        const float4 ga = g4[2 * j + 0];
        const float4 gb = g4[2 * j + 1];
        const float4 a  = x4[2 * j + 0];
        const float4 b  = x4[2 * j + 1];
        if (blockIdx.x == 0) {
            ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + b.x*b.x + b.y*b.y + b.z*b.z + b.w*b.w;
        }
        const float xg[8] = {
            a.x*ga.x, a.y*ga.y, a.z*ga.z, a.w*ga.w,
            b.x*gb.x, b.y*gb.y, b.z*gb.z, b.w*gb.w
        };
        uint4 wv[DSV4_HC_MIX_T1_RPB];
#pragma unroll
        for (int ri = 0; ri < DSV4_HC_MIX_T1_RPB; ++ri) {
            const int row = row0 + ri;
            if (row < n_rows) {
                const uint4 * wp = row < r ? (w_down + (int64_t) row * sw_down)
                                           : (w_inject + (int64_t) (row - r) * sw_inject);
                wv[ri] = dsv4_hc_stream_weight(wp + j);
            }
        }
#pragma unroll
        for (int ri = 0; ri < DSV4_HC_MIX_T1_RPB; ++ri) {
            if (row0 + ri < n_rows) {
                float wf[8];
                dsv4_hc_bf16x8(wv[ri], wf);
                acc[ri] += wf[0]*xg[0] + wf[1]*xg[1] + wf[2]*xg[2] + wf[3]*xg[3]
                         + wf[4]*xg[4] + wf[5]*xg[5] + wf[6]*xg[6] + wf[7]*xg[7];
            }
        }
    }

    if (blockIdx.x == 0) {
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            ss_partials[h * DSV4_HC_MIX_T1_KS + ks] = ss;
        }
    }
    const int64_t plane_base = ((int64_t) ks * DSV4_HC + h) * n_rows;
#pragma unroll
    for (int ri = 0; ri < DSV4_HC_MIX_T1_RPB; ++ri) {
        const int row = row0 + ri;
        if (row < n_rows) {
            const float s = warp_reduce_sum(acc[ri]);
            if (lane == 0) {
                partials[plane_base + row] = s;
            }
        }
    }
}

static __device__ __noinline__ float dsv4_hc_mix_norm_first_dot_t1_bf16(
        const float * x, const float * gamma, const uint4 * w,
        const float * rs_local, int n_embd) {
    float sum = 0.0f;
    for (int h = 0; h < DSV4_HC; ++h) {
        const float s = rs_local[h];
        for (int i = h * n_embd; i < (h + 1) * n_embd; i += 8) {
            float wf[8];
            dsv4_hc_bf16x8(dsv4_hc_stream_weight(w + i / 8), wf);
            for (int k = 0; k < 8; ++k) {
                sum += wf[k] * ((s * x[i + k]) * gamma[i + k]);
            }
        }
    }
    return sum;
}

static __global__ void dsv4_hc_mix_down_reduce_bf16_t1(
        const float * x,
        const float * gamma,
        const uint4 * w_down,
        const uint4 * w_inject,
        const float * partials,
        const float * ss_partials,
        float * lo,
        float * inject,
        float * rs,
        const int n_embd,
        const int r,
        const int n_rows,
        const int64_t sw_down,
        const int64_t sw_inject,
        const float eps,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) {
        return;
    }

    float rs_local[DSV4_HC];
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        float sq = 0.0f;
        float dv = 0.0f;
        const float * sp = ss_partials + h * DSV4_HC_MIX_T1_KS;
#pragma unroll
        for (int ks = 0; ks < DSV4_HC_MIX_T1_KS; ++ks) {
            sq += sp[ks];
            dv += partials[((int64_t) ks * DSV4_HC + h) * n_rows + row];
        }
        const float s = rsqrtf(sq / n_embd + eps);
        rs_local[h] = s;
        sum += s * dv;
        if (row == 0) {
            rs[h] = s;
        }
    }

    if (!isfinite(sum)) {
        const uint4 * w = row < r ? (w_down + (int64_t) row * sw_down)
                                  : (w_inject + (int64_t) (row - r) * sw_inject);
        sum = dsv4_hc_mix_norm_first_dot_t1_bf16(x, gamma, w, rs_local, n_embd);
    }
    if (row < r) {
        const float v = scale * sum;
        lo[row] = v / (1.0f + expf(-v));
    } else {
        inject[row - r] = sum;
    }
}

static __global__ void dsv4_hc_mix_up_bf16_t1_fast(
        const float * x,
        const float * gamma,
        const float * rs,
        const float * lo,
        const uint4 * w_up,
        float * mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x;
    const int i    = blockIdx.x * 2 + threadIdx.y;
    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);

    float acc[DSV4_HC] = {};
    const int n_chunks = r / 256;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int j = ch * WARP_SIZE + lane;
        const float4 lo_a = lo4[2 * j + 0];
        const float4 lo_b = lo4[2 * j + 1];

        uint4 wv[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            wv[h] = dsv4_hc_stream_weight(w_up + (int64_t) ih * sw_up + j);
        }
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            float wf[8];
            dsv4_hc_bf16x8(wv[h], wf);
            acc[h] += wf[0]*lo_a.x + wf[1]*lo_a.y + wf[2]*lo_a.z + wf[3]*lo_a.w
                    + wf[4]*lo_b.x + wf[5]*lo_b.y + wf[6]*lo_b.z + wf[7]*lo_b.w;
        }
    }

#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        acc[h] = warp_reduce_sum(acc[h]);
    }

    if (lane == 0) {
        float p[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            const float xn = rs[h] * x[ih] * gamma[ih];
            p[h] = __fmul_rn(xn, 1.0f / (1.0f + expf(-acc[h])));
        }
        mixed[i] = scale * __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), p[2]), p[3]);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Fast m16n8k16 BF16 Tensor Core path for dsv4_hc_mix at speculative verify widths (2 <= nt <= 8).
// Computes per-stream RMSNorm once into BF16, runs split-K m16n8k16 MMA for w_down + w_inject,
// reduces partials deterministically into BF16 lo + F32 inject, and runs 4-warp m16n8k16 MMA
// for w_up fused with sigmoid gate and exact 4-stream mean.
struct dsv4_hc_mix_post_args {
    const float * x;
    const float * res;
    const float * inj;
    float       * dst;
    int64_t       sp0;
    int64_t       sp1;
    int           from_inject;
    float         inject_scale;
};

static __device__ __forceinline__ float dsv4_hc_mix_post_pv(
        const dsv4_hc_mix_post_args & hp, int h, int t) {
    float pv = hp.inj[(int64_t) h * hp.sp0 + (int64_t) t * hp.sp1];
    if (hp.from_inject) {
        const float scaled = __fmaf_rn(hp.inject_scale, pv, 0.0f);
        pv = __fmaf_rn(2.0f, 1.0f / (1.0f + expf(-scaled)), 0.0f);
    }
    return pv;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Non-volatile streaming 16B load so the compiler can overlap multiple weight rows in flight.
static __device__ __forceinline__ uint4 dsv4_hc_ldcs_u4(const uint4 * p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// 4-row warp sum in 6 shuffles: lanes 0..3 return the full warp sums of (a0, a1, a2, a3).
static __device__ __forceinline__ float dsv4_hc_warp_sum4(float a0, float a1, float a2, float a3) {
    const int lane = threadIdx.x;
    const float p01 = ((lane & 1) == 0 ? a0 : a1) + __shfl_xor_sync(0xffffffff, (lane & 1) == 0 ? a1 : a0, 1);
    const float p23 = ((lane & 1) == 0 ? a2 : a3) + __shfl_xor_sync(0xffffffff, (lane & 1) == 0 ? a3 : a2, 1);
    float q = ((lane & 2) == 0 ? p01 : p23) + __shfl_xor_sync(0xffffffff, (lane & 2) == 0 ? p23 : p01, 2);
    q += __shfl_xor_sync(0xffffffff, q, 4);
    q += __shfl_xor_sync(0xffffffff, q, 8);
    q += __shfl_xor_sync(0xffffffff, q, 16);
    return q;
}

// Contiguous 4-stream T=1 BF16 dsv4_hc_mix up kernel:
// 512 CTAs x 4 warps (1 warp/stream), reads 4 CONTIGUOUS rows of w_up per warp via non-volatile
// ld.global.cs (eliminating the 1 MiB power-of-2 stride), reduces 4 rows in 6 shuffles via
// dsv4_hc_warp_sum4, reads L2-hot lo[r] directly, and writes coalesced 4-float outputs.
static __global__ __launch_bounds__(DSV4_HC * WARP_SIZE) void dsv4_hc_mix_up_bf16_t1_contig(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const float * __restrict__ lo,
        const uint4 * __restrict__ w_up,
        float * __restrict__ mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x; // 0..31
    const int s      = threadIdx.y; // 0..3
    const int d0_idx = blockIdx.x * 4;
    const int base_r = s * n_embd + d0_idx;

    const uint4  * wu0 = w_up + (int64_t) (base_r + 0) * sw_up;
    const uint4  * wu1 = w_up + (int64_t) (base_r + 1) * sw_up;
    const uint4  * wu2 = w_up + (int64_t) (base_r + 2) * sw_up;
    const uint4  * wu3 = w_up + (int64_t) (base_r + 3) * sw_up;
    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const int n_chunks = r / 256;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int j = ch * WARP_SIZE + lane;
        const uint4 u0 = dsv4_hc_ldcs_u4(wu0 + j);
        const uint4 u1 = dsv4_hc_ldcs_u4(wu1 + j);
        const uint4 u2 = dsv4_hc_ldcs_u4(wu2 + j);
        const uint4 u3 = dsv4_hc_ldcs_u4(wu3 + j);
        const float4 lo_a = lo4[2 * j + 0];
        const float4 lo_b = lo4[2 * j + 1];

        float wf[8];
        dsv4_hc_bf16x8(u0, wf);
        acc0 += wf[0]*lo_a.x + wf[1]*lo_a.y + wf[2]*lo_a.z + wf[3]*lo_a.w
              + wf[4]*lo_b.x + wf[5]*lo_b.y + wf[6]*lo_b.z + wf[7]*lo_b.w;
        dsv4_hc_bf16x8(u1, wf);
        acc1 += wf[0]*lo_a.x + wf[1]*lo_a.y + wf[2]*lo_a.z + wf[3]*lo_a.w
              + wf[4]*lo_b.x + wf[5]*lo_b.y + wf[6]*lo_b.z + wf[7]*lo_b.w;
        dsv4_hc_bf16x8(u2, wf);
        acc2 += wf[0]*lo_a.x + wf[1]*lo_a.y + wf[2]*lo_a.z + wf[3]*lo_a.w
              + wf[4]*lo_b.x + wf[5]*lo_b.y + wf[6]*lo_b.z + wf[7]*lo_b.w;
        dsv4_hc_bf16x8(u3, wf);
        acc3 += wf[0]*lo_a.x + wf[1]*lo_a.y + wf[2]*lo_a.z + wf[3]*lo_a.w
              + wf[4]*lo_b.x + wf[5]*lo_b.y + wf[6]*lo_b.z + wf[7]*lo_b.w;
    }

    const float g = dsv4_hc_warp_sum4(acc0, acc1, acc2, acc3);

    __shared__ float s_p[DSV4_HC][4];
    if (lane < 4) {
        const int ih = base_r + lane;
        const float xn = rs[s] * x[ih] * gamma[ih];
        s_p[s][lane] = __fmul_rn(xn, 1.0f / (1.0f + expf(-g)));
    }
    __syncthreads();

    if (s == 0 && lane < 4) {
        mixed[d0_idx + lane] = scale * __fadd_rn(__fadd_rn(__fadd_rn(s_p[0][lane], s_p[1][lane]), s_p[2][lane]), s_p[3][lane]);
    }
}
#endif

static __global__ void dsv4_hc_mix_norm_bf16_kernel(
        const float * x_ptr,
        const float * gamma_ptr,
        nv_bfloat16 * xn_bf16_ptr,
        float * rs_ptr,
        const int n_embd,
        const float eps,
        const dsv4_hc_mix_post_args hp = {}) {
    const float * GGML_CUDA_RESTRICT x     = x_ptr;
    const float * GGML_CUDA_RESTRICT gamma = gamma_ptr;
    nv_bfloat16 * GGML_CUDA_RESTRICT xn    = xn_bf16_ptr;
    float *       GGML_CUDA_RESTRICT rs    = rs_ptr;

    ggml_cuda_pdl_sync();

    const int b      = blockIdx.x;
    const int t      = b / DSV4_HC;
    const int h      = b % DSV4_HC;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hc_dim = DSV4_HC * n_embd;

    const float4 * x4  = reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + (int64_t) h * n_embd);
    const float4 * g4  = reinterpret_cast<const float4 *>(gamma + (int64_t) h * n_embd);
    uint2 *        out = reinterpret_cast<uint2 *>(xn + (int64_t) t * hc_dim + (int64_t) h * n_embd);
    const int      n4  = n_embd >> 2;

    __shared__ float s_pv;
    if (hp.dst != nullptr) {
        if (tid == 0) {
            s_pv = dsv4_hc_mix_post_pv(hp, h, t);
        }
        __syncthreads();
    }
    const float pv = (hp.dst != nullptr) ? s_pv : 0.0f;
    const float4 * bx4   = (hp.dst != nullptr) ? reinterpret_cast<const float4 *>(hp.x + (int64_t) t * n_embd) : nullptr;
    const float4 * res4  = (hp.dst != nullptr) ? reinterpret_cast<const float4 *>(hp.res + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;
    float4 *       pdst4 = (hp.dst != nullptr) ? reinterpret_cast<float4 *>(hp.dst + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;

    float sq = 0.0f;
    if (n_embd == 2048) {
        float4 a0, a1;
        if (hp.dst != nullptr) {
            const float4 rv0 = res4[tid];
            const float4 rv1 = res4[tid + 256];
            const float4 b0  = bx4[tid];
            const float4 b1  = bx4[tid + 256];
            a0 = make_float4(
                __fadd_rn(__fmul_rn(b0.x, pv), rv0.x), __fadd_rn(__fmul_rn(b0.y, pv), rv0.y),
                __fadd_rn(__fmul_rn(b0.z, pv), rv0.z), __fadd_rn(__fmul_rn(b0.w, pv), rv0.w));
            a1 = make_float4(
                __fadd_rn(__fmul_rn(b1.x, pv), rv1.x), __fadd_rn(__fmul_rn(b1.y, pv), rv1.y),
                __fadd_rn(__fmul_rn(b1.z, pv), rv1.z), __fadd_rn(__fmul_rn(b1.w, pv), rv1.w));
            pdst4[tid]       = a0;
            pdst4[tid + 256] = a1;
        } else {
            a0 = x4[tid];
            a1 = x4[tid + 256];
        }
        const float4 ga0 = g4[tid];
        const float4 ga1 = g4[tid + 256];
        sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
             a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) {
            s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
        auto pack4 = [&](const float4 & a, const float4 & g) -> uint2 {
            const nv_bfloat162 h0 = __floats2bfloat162_rn(s * a.x * g.x, s * a.y * g.y);
            const nv_bfloat162 h1 = __floats2bfloat162_rn(s * a.z * g.z, s * a.w * g.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            return u;
        };
        out[tid]       = pack4(a0, ga0);
        out[tid + 256] = pack4(a1, ga1);
    } else {
        for (int i = tid; i < n4; i += 256) {
            float4 a;
            if (hp.dst != nullptr) {
                const float4 rv = res4[i];
                const float4 bv = bx4[i];
                a = make_float4(
                    __fadd_rn(__fmul_rn(bv.x, pv), rv.x), __fadd_rn(__fmul_rn(bv.y, pv), rv.y),
                    __fadd_rn(__fmul_rn(bv.z, pv), rv.z), __fadd_rn(__fmul_rn(bv.w, pv), rv.w));
                pdst4[i] = a;
            } else {
                a = x4[i];
            }
            sq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) {
            s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 a = x4[i];
            const float4 g = g4[i];
            const nv_bfloat162 h0 = __floats2bfloat162_rn(s * a.x * g.x, s * a.y * g.y);
            const nv_bfloat162 h1 = __floats2bfloat162_rn(s * a.z * g.z, s * a.w * g.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            out[i] = u;
        }
    }
    ggml_cuda_pdl_lc();
}

// V4 Zero-SMEM direct-register uint4 m16n8k16 helper for BF16 weight streaming loads.
static __device__ __forceinline__ uint4 dsv4_hc_ld_cs_u4(const void * ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
#else
    GGML_UNUSED(ptr);
    v = make_uint4(0u, 0u, 0u, 0u);
#endif
    return v;
}

template <int NWARPS, int N_TILES = 1>
static __global__ __launch_bounds__(NWARPS * 32, (NWARPS <= 4 && N_TILES == 1) ? 4 : 2) void dsv4_hc_mix_down_mma_bf16_kernel(
        const nv_bfloat16 * w_down_ptr,
        const nv_bfloat16 * w_inject_ptr,
        const nv_bfloat16 * xn_bf16_ptr,
        float * partials_ptr,
        const int r,
        const int M,
        const int K,
        const int K_per_cta,
        const int nt_in,
        const int64_t sw_down,
        const int64_t sw_inject,
        const int w_immutable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 32;
    constexpr int T_MAX  = 8 * N_TILES;

    // 16-token group tiling along gridDim.z for nt = 17..64
    int nt = nt_in;
    if (gridDim.z > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.z);
        xn_bf16_ptr  += (int64_t) 16 * blockIdx.z * K;
        partials_ptr += (int64_t) blockIdx.z * gridDim.y * M * 16;
    }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int m0   = blockIdx.x * M_TILE;
    const int ks   = blockIdx.y;
    const int k_beg = ks * K_per_cta;
    const int k_end = k_beg + K_per_cta;

    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    const int row0 = m0 + gid;
    const bool valid0 = (row0 < M);
    const nv_bfloat16 * w0_row = valid0
        ? ((row0 < r) ? (w_down_ptr + (int64_t) row0 * sw_down) : (w_inject_ptr + (int64_t) (row0 - r) * sw_inject)) + gth * 8
        : nullptr;
    const int row1 = m0 + gid + 8;
    const bool valid1 = (row1 < M);
    const nv_bfloat16 * w1_row = valid1
        ? ((row1 < r) ? (w_down_ptr + (int64_t) row1 * sw_down) : (w_inject_ptr + (int64_t) (row1 - r) * sw_inject)) + gth * 8
        : nullptr;

    const int k_stride = NWARPS * K_STEP;
    const int k_init   = k_beg + warp * K_STEP;

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_init = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_init = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < k_end) {
        if (valid0) { w0_init = dsv4_hc_ld_cs_u4(w0_row + k_init); }
        if (valid1) { w1_init = dsv4_hc_ld_cs_u4(w1_row + k_init); }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    float c[N_TILES][4];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
    }
    auto mma_step = [&](const uint4 w0, const uint4 w1, int k) {
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t_idx = it * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if (t_idx < nt) {
                const uint4 xv = *reinterpret_cast<const uint4 *>(xn_bf16_ptr + (int64_t) t_idx * K + k + gth * 8);
                b0 = xv.x; b1 = xv.y; b2 = xv.z; b3 = xv.w;
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b2), "r"(b3));
        }
    };

    if (k_init < k_end) {
        mma_step(w0_init, w1_init, k_init);
        for (int k = k_init + k_stride; k < k_end; k += k_stride) {
            uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
            if (valid0) { w0 = dsv4_hc_ld_cs_u4(w0_row + k); }
            if (valid1) { w1 = dsv4_hc_ld_cs_u4(w1_row + k); }
            mma_step(w0, w1, k);
        }
    }

    __shared__ float s_C[NWARPS][M_TILE][T_MAX + 1];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        s_C[warp][gid][it * 8 + 2 * gth + 0]     = c[it][0];
        s_C[warp][gid][it * 8 + 2 * gth + 1]     = c[it][1];
        s_C[warp][gid + 8][it * 8 + 2 * gth + 0] = c[it][2];
        s_C[warp][gid + 8][it * 8 + 2 * gth + 1] = c[it][3];
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += NWARPS * 32) {
        const int r_loc = idx / T_MAX;
        const int t     = idx % T_MAX;
        const int row   = m0 + r_loc;
        if (t < nt && row < M) {
            float val = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                val += s_C[w][r_loc][t];
            }
            partials_ptr[((int64_t) ks * M + row) * nt + t] = val;
        }
    }
#else
    GGML_UNUSED_VARS(w_down_ptr, w_inject_ptr, xn_bf16_ptr, partials_ptr, r, M, K, K_per_cta, nt_in, sw_down, sw_inject, w_immutable);
    NO_DEVICE_CODE;
#endif
}

static __global__ void dsv4_hc_mix_down_reduce_bf16_kernel(
        const float * partials_ptr,
        nv_bfloat16 * lo_bf16_ptr,
        float * inject_ptr,
        const int r,
        const int M,
        const int nt_in,
        const int ks_count,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    int nt = nt_in;
    if (gridDim.y > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.y);
        partials_ptr += (int64_t) blockIdx.y * ks_count * M * 16;
        lo_bf16_ptr  += (int64_t) 16 * blockIdx.y * r;
        if (inject_ptr != nullptr) {
            inject_ptr += (int64_t) 16 * blockIdx.y * DSV4_HC;
        }
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * nt;
    if (idx < total) {
        const int row = idx / nt;
        const int t   = idx - row * nt;
        float sum = 0.0f;
        const int64_t stride = (int64_t) M * nt;
        for (int ks = 0; ks < ks_count; ++ks) {
            sum += partials_ptr[(int64_t) ks * stride + idx];
        }
        if (row < r) {
            const float v = scale * sum;
            lo_bf16_ptr[(int64_t) t * r + row] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
        } else {
            inject_ptr[(int64_t) t * DSV4_HC + (row - r)] = sum;
        }
    }
}

template <int KW, int M_TILE, int N_TILES = 1>
static __global__ __launch_bounds__(DSV4_HC * KW * 32, N_TILES == 1 ? 4 : 2) void dsv4_hc_mix_up_mma_bf16_kernel(
        const float * x_ptr,
        const float * gamma_ptr,
        const float * rs_ptr,
        const nv_bfloat16 * lo_bf16_ptr,
        const nv_bfloat16 * w_up_ptr,
        float * mixed_ptr,
        const int n_embd,
        const int r,
        const int nt_in,
        const int64_t sw_up,
        const float scale,
        const int w_immutable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    constexpr int K_STEP = 32;
    constexpr int T_MAX  = 8 * N_TILES;
    const int hc_dim = DSV4_HC * n_embd;

    int nt = nt_in;
    if (gridDim.y > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.y);
        x_ptr       += (int64_t) 16 * blockIdx.y * hc_dim;
        rs_ptr      += (int64_t) 16 * blockIdx.y * DSV4_HC;
        lo_bf16_ptr += (int64_t) 16 * blockIdx.y * r;
        mixed_ptr   += (int64_t) 16 * blockIdx.y * n_embd;
    }

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y; // 0..DSV4_HC*KW-1
    const int h      = warp / KW;   // 0..3 (HC stream)
    const int kw     = warp % KW;   // 0..KW-1 (K split within stream)
    const int tid    = warp * 32 + lane;
    const int i0     = blockIdx.x * M_TILE;

    const int gid = lane >> 2; // 0..7
    const int gth = lane & 3;  // 0..3

    const int ih0 = h * n_embd + i0 + gid;
    const nv_bfloat16 * w0_row = w_up_ptr + (int64_t) ih0 * sw_up + gth * 8;
    const int ih1 = h * n_embd + i0 + gid + 8;
    const nv_bfloat16 * w1_row = (M_TILE == 16) ? (w_up_ptr + (int64_t) ih1 * sw_up + gth * 8) : nullptr;

    const int k_stride = KW * K_STEP;
    const int k_init   = kw * K_STEP;

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_init = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_init = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < r) {
        w0_init = dsv4_hc_ld_cs_u4(w0_row + k_init);
        if constexpr (M_TILE == 16) {
            w1_init = dsv4_hc_ld_cs_u4(w1_row + k_init);
        }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    float c[N_TILES][4];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
    }
    auto mma_step = [&](const uint4 w0, const uint4 w1, int k) {
        const uint32_t a1_0 = (M_TILE == 16) ? w1.x : 0u;
        const uint32_t a3_0 = (M_TILE == 16) ? w1.y : 0u;
        const uint32_t a1_1 = (M_TILE == 16) ? w1.z : 0u;
        const uint32_t a3_1 = (M_TILE == 16) ? w1.w : 0u;
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t_idx = it * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if (t_idx < nt) {
                const uint4 lv = *reinterpret_cast<const uint4 *>(lo_bf16_ptr + (int64_t) t_idx * r + k + gth * 8);
                b0 = lv.x; b1 = lv.y; b2 = lv.z; b3 = lv.w;
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.x), "r"(a1_0), "r"(w0.y), "r"(a3_0), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.z), "r"(a1_1), "r"(w0.w), "r"(a3_1), "r"(b2), "r"(b3));
        }
    };

    if (k_init < r) {
        mma_step(w0_init, w1_init, k_init);
        for (int k = k_init + k_stride; k < r; k += k_stride) {
            uint4 w0 = dsv4_hc_ld_cs_u4(w0_row + k);
            uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (M_TILE == 16) {
                w1 = dsv4_hc_ld_cs_u4(w1_row + k);
            }
            mma_step(w0, w1, k);
        }
    }

    __shared__ float s_g[KW][DSV4_HC][M_TILE][T_MAX + 1];
    if constexpr (KW > 1) {
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t0 = it * 8 + 2 * gth + 0;
            const int t1 = it * 8 + 2 * gth + 1;
            s_g[kw][h][gid][t0] = c[it][0];
            s_g[kw][h][gid][t1] = c[it][1];
            if constexpr (M_TILE == 16) {
                s_g[kw][h][gid + 8][t0] = c[it][2];
                s_g[kw][h][gid + 8][t1] = c[it][3];
            }
        }
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int it = 0; it < N_TILES; ++it) {
                const int t0 = it * 8 + 2 * gth + 0;
                const int t1 = it * 8 + 2 * gth + 1;
                c[it][0] = s_g[0][h][gid][t0];
                c[it][1] = s_g[0][h][gid][t1];
                if constexpr (M_TILE == 16) {
                    c[it][2] = s_g[0][h][gid + 8][t0];
                    c[it][3] = s_g[0][h][gid + 8][t1];
                }
#pragma unroll
                for (int k_i = 1; k_i < KW; ++k_i) {
                    c[it][0] += s_g[k_i][h][gid][t0];
                    c[it][1] += s_g[k_i][h][gid][t1];
                    if constexpr (M_TILE == 16) {
                        c[it][2] += s_g[k_i][h][gid + 8][t0];
                        c[it][3] += s_g[k_i][h][gid + 8][t1];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (kw == 0) {
        const float g0 = gamma_ptr[ih0];
        const float g1 = (M_TILE == 16) ? gamma_ptr[ih1] : 0.0f;

#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t0 = it * 8 + 2 * gth + 0;
            const int t1 = it * 8 + 2 * gth + 1;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (t0 < nt) {
                const float rs0 = rs_ptr[t0 * DSV4_HC + h];
                p0 = __fmul_rn(rs0 * x_ptr[(int64_t) t0 * hc_dim + ih0] * g0, 1.0f / (1.0f + expf(-c[it][0])));
                if constexpr (M_TILE == 16) {
                    p2 = __fmul_rn(rs0 * x_ptr[(int64_t) t0 * hc_dim + ih1] * g1, 1.0f / (1.0f + expf(-c[it][2])));
                }
            }
            if (t1 < nt) {
                const float rs1 = rs_ptr[t1 * DSV4_HC + h];
                p1 = __fmul_rn(rs1 * x_ptr[(int64_t) t1 * hc_dim + ih0] * g0, 1.0f / (1.0f + expf(-c[it][1])));
                if constexpr (M_TILE == 16) {
                    p3 = __fmul_rn(rs1 * x_ptr[(int64_t) t1 * hc_dim + ih1] * g1, 1.0f / (1.0f + expf(-c[it][3])));
                }
            }
            s_g[0][h][gid][t0] = p0;
            s_g[0][h][gid][t1] = p1;
            if constexpr (M_TILE == 16) {
                s_g[0][h][gid + 8][t0] = p2;
                s_g[0][h][gid + 8][t1] = p3;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += DSV4_HC * KW * 32) {
        const int r_loc = idx / T_MAX;
        const int t     = idx % T_MAX;
        if (t < nt) {
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_g[0][0][r_loc][t], s_g[0][1][r_loc][t]), s_g[0][2][r_loc][t]), s_g[0][3][r_loc][t]);
            mixed_ptr[(int64_t) t * n_embd + i0 + r_loc] = scale * sum;
        }
    }
#else
    GGML_UNUSED_VARS(x_ptr, gamma_ptr, rs_ptr, lo_bf16_ptr, w_up_ptr, mixed_ptr, n_embd, r, nt_in, sw_up, scale, w_immutable);
    NO_DEVICE_CODE;
#endif
}

#if CUDART_VERSION >= 12080
// Row-scaled FP8 E4M3 Tensor-Core FP16 MMA path for dsv4_hc_mix (1 <= nt <= 16).
static __device__ __forceinline__ uint4 dsv4_hc_ld_evict_u4(const void * ptr, uint64_t l2_pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(l2_pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    GGML_UNUSED(l2_pol);
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
#else
    GGML_UNUSED_VARS(ptr, l2_pol);
    v = make_uint4(0u, 0u, 0u, 0u);
#endif
    return v;
}

static __device__ __forceinline__ float dsv4_hc_fp8_restore_scale() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE && __CUDA_ARCH__ < 890
    return 256.0f;
#else
    return 1.0f;
#endif
}

static __device__ __forceinline__ uint32_t dsv4_hc_fp8x2_to_f16x2(uint16_t bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(bits));
    return h2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t b  = (uint32_t) bits;
    const uint32_t s  = ((b & 0x0080U) << 8) | ((b & 0x8000U) << 16);
    const uint32_t em = ((b & 0x007FU) << 7) | ((b & 0x7F00U) << 15);
    return s | em;
#else
    __nv_fp8x2_e4m3 fp8;
    fp8.__x = bits;
    const __half2 hp = static_cast<__half2>(fp8);
    return *reinterpret_cast<const uint32_t *>(&hp);
#endif
}

static __device__ __forceinline__ uint4 dsv4_hc_fp8_u2_to_f16_u4(uint2 w) {
    return make_uint4(
        dsv4_hc_fp8x2_to_f16x2((uint16_t)(w.x & 0xFFFFU)),
        dsv4_hc_fp8x2_to_f16x2((uint16_t)(w.x >> 16)),
        dsv4_hc_fp8x2_to_f16x2((uint16_t)(w.y & 0xFFFFU)),
        dsv4_hc_fp8x2_to_f16x2((uint16_t)(w.y >> 16)));
}

static __global__ void dsv4_hc_mix_norm_f16_kernel(
        const float * x_ptr,
        const float * gamma_ptr,
        __half * xn_f16_ptr,
        float * rs_ptr,
        const int n_embd,
        const float eps,
        const dsv4_hc_mix_post_args hp = {}) {
    const float * GGML_CUDA_RESTRICT x     = x_ptr;
    const float * GGML_CUDA_RESTRICT gamma = gamma_ptr;
    __half *      GGML_CUDA_RESTRICT xn    = xn_f16_ptr;
    float *       GGML_CUDA_RESTRICT rs    = rs_ptr;

    ggml_cuda_pdl_sync();

    const int b      = blockIdx.x;
    const int t      = b / DSV4_HC;
    const int h      = b % DSV4_HC;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hc_dim = DSV4_HC * n_embd;

    const float4 * x4  = reinterpret_cast<const float4 *>(x + (int64_t) t * hc_dim + (int64_t) h * n_embd);
    const float4 * g4  = reinterpret_cast<const float4 *>(gamma + (int64_t) h * n_embd);
    uint2 *        out = reinterpret_cast<uint2 *>(xn + (int64_t) t * hc_dim + (int64_t) h * n_embd);
    const int      n4  = n_embd >> 2;

    __shared__ float s_pv;
    if (hp.dst != nullptr) {
        if (tid == 0) {
            s_pv = dsv4_hc_mix_post_pv(hp, h, t);
        }
        __syncthreads();
    }
    const float pv = (hp.dst != nullptr) ? s_pv : 0.0f;
    const float4 * bx4   = (hp.dst != nullptr) ? reinterpret_cast<const float4 *>(hp.x + (int64_t) t * n_embd) : nullptr;
    const float4 * res4  = (hp.dst != nullptr) ? reinterpret_cast<const float4 *>(hp.res + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;
    float4 *       pdst4 = (hp.dst != nullptr) ? reinterpret_cast<float4 *>(hp.dst + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;

    float sq = 0.0f;
    if (n_embd == 2048) {
        float4 a0, a1;
        if (hp.dst != nullptr) {
            const float4 rv0 = res4[tid];
            const float4 rv1 = res4[tid + 256];
            const float4 b0  = bx4[tid];
            const float4 b1  = bx4[tid + 256];
            a0 = make_float4(
                __fadd_rn(__fmul_rn(b0.x, pv), rv0.x), __fadd_rn(__fmul_rn(b0.y, pv), rv0.y),
                __fadd_rn(__fmul_rn(b0.z, pv), rv0.z), __fadd_rn(__fmul_rn(b0.w, pv), rv0.w));
            a1 = make_float4(
                __fadd_rn(__fmul_rn(b1.x, pv), rv1.x), __fadd_rn(__fmul_rn(b1.y, pv), rv1.y),
                __fadd_rn(__fmul_rn(b1.z, pv), rv1.z), __fadd_rn(__fmul_rn(b1.w, pv), rv1.w));
            pdst4[tid]       = a0;
            pdst4[tid + 256] = a1;
        } else {
            a0 = x4[tid];
            a1 = x4[tid + 256];
        }
        const float4 ga0 = g4[tid];
        const float4 ga1 = g4[tid + 256];
        sq = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
             a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) { s_sq[warp] = sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
        auto pack4 = [&](const float4 & a, const float4 & g) -> uint2 {
            const __half2 h0 = __floats2half2_rn(s * a.x * g.x, s * a.y * g.y);
            const __half2 h1 = __floats2half2_rn(s * a.z * g.z, s * a.w * g.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            return u;
        };
        out[tid]       = pack4(a0, ga0);
        out[tid + 256] = pack4(a1, ga1);
    } else {
        for (int i = tid; i < n4; i += 256) {
            float4 a;
            if (hp.dst != nullptr) {
                const float4 rv = res4[i];
                const float4 bv = bx4[i];
                a = make_float4(
                    __fadd_rn(__fmul_rn(bv.x, pv), rv.x), __fadd_rn(__fmul_rn(bv.y, pv), rv.y),
                    __fadd_rn(__fmul_rn(bv.z, pv), rv.z), __fadd_rn(__fmul_rn(bv.w, pv), rv.w));
                pdst4[i] = a;
            } else {
                a = x4[i];
            }
            sq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) { s_sq[warp] = sq; }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
        for (int i = tid; i < n4; i += 256) {
            const float4 a = x4[i];
            const float4 g = g4[i];
            const __half2 h0 = __floats2half2_rn(s * a.x * g.x, s * a.y * g.y);
            const __half2 h1 = __floats2half2_rn(s * a.z * g.z, s * a.w * g.w);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t *>(&h0);
            u.y = *reinterpret_cast<const uint32_t *>(&h1);
            out[i] = u;
        }
    }
    ggml_cuda_pdl_lc();
}

template <int NWARPS, int N_TILES = 1, bool FUSED_REDUCE = false>
static __global__ __launch_bounds__(NWARPS * 32, (NWARPS <= 4 && N_TILES == 1) ? 4 : 2) void dsv4_hc_mix_down_mma_fp8_kernel(
        const uint8_t * w_down_ptr,
        const uint8_t * w_inject_ptr,
        const __half  * xn_f16_ptr,
        float         * partials_ptr,
        const int r,
        const int M,
        const int K,
        const int K_per_cta,
        const int nt_in,
        const int64_t sw_down,
        const int64_t sw_inject,
        const int w_immutable,
        unsigned int  * done_ptr       = nullptr,
        const float   * w_down_s_ptr   = nullptr,
        const float   * w_inject_s_ptr = nullptr,
        __half        * lo_f16_ptr     = nullptr,
        float         * inject_ptr     = nullptr,
        const int       ks_count       = 1,
        const float     scale          = 1.0f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;
    constexpr int T_MAX  = 8 * N_TILES;

    // 16-token group tiling along gridDim.z for nt = 17..64
    int nt = nt_in;
    if (gridDim.z > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.z);
        xn_f16_ptr   += (int64_t) 16 * blockIdx.z * K;
        partials_ptr += (int64_t) blockIdx.z * gridDim.y * M * 16;
    }

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int m0   = blockIdx.x * M_TILE;
    const int ks   = blockIdx.y;
    const int k_beg = ks * K_per_cta;
    const int k_end = k_beg + K_per_cta;

    const int gid = lane >> 2;
    const int gth = lane & 3;

    uint64_t l2_pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
#endif

    const int row0 = m0 + gid;
    const bool valid0 = (row0 < M);
    const uint8_t * w0_row = valid0
        ? ((row0 < r) ? (w_down_ptr + (int64_t) row0 * sw_down) : (w_inject_ptr + (int64_t) (row0 - r) * sw_inject)) + gth * 16
        : nullptr;
    const int row1 = m0 + gid + 8;
    const bool valid1 = (row1 < M);
    const uint8_t * w1_row = valid1
        ? ((row1 < r) ? (w_down_ptr + (int64_t) row1 * sw_down) : (w_inject_ptr + (int64_t) (row1 - r) * sw_inject)) + gth * 16
        : nullptr;

    const int k_stride = NWARPS * K_STEP;
    const int k_init   = k_beg + warp * K_STEP;

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < k_end) {
        if (valid0) { w0_nxt = dsv4_hc_ld_evict_u4(w0_row + k_init, l2_pol); }
        if (valid1) { w1_nxt = dsv4_hc_ld_evict_u4(w1_row + k_init, l2_pol); }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    float c[N_TILES][4];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
    }

    auto mma_half = [&](const uint4 w0, const uint4 w1, int k_off) {
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t_idx = it * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if (t_idx < nt) {
                const uint4 xv = *reinterpret_cast<const uint4 *>(xn_f16_ptr + (int64_t) t_idx * K + k_off);
                b0 = xv.x; b1 = xv.y; b2 = xv.z; b3 = xv.w;
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.x), "r"(w1.x), "r"(w0.y), "r"(w1.y), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.z), "r"(w1.z), "r"(w0.w), "r"(w1.w), "r"(b2), "r"(b3));
        }
    };

    if (k_init < k_end) {
        for (int k = k_init; k < k_end; k += k_stride) {
            const uint4 w0_cur = w0_nxt;
            const uint4 w1_cur = w1_nxt;
            const int kn = k + k_stride;
            if (kn < k_end) {
                if (valid0) { w0_nxt = dsv4_hc_ld_evict_u4(w0_row + kn, l2_pol); }
                if (valid1) { w1_nxt = dsv4_hc_ld_evict_u4(w1_row + kn, l2_pol); }
            }
            mma_half(dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w0_cur.x, w0_cur.y)),
                     dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w1_cur.x, w1_cur.y)), k + gth * 16);
            mma_half(dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w0_cur.z, w0_cur.w)),
                     dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w1_cur.z, w1_cur.w)), k + gth * 16 + 8);
        }
    }

    __shared__ float s_C[NWARPS][M_TILE][T_MAX + 1];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        s_C[warp][gid][it * 8 + 2 * gth + 0]     = c[it][0];
        s_C[warp][gid][it * 8 + 2 * gth + 1]     = c[it][1];
        s_C[warp][gid + 8][it * 8 + 2 * gth + 0] = c[it][2];
        s_C[warp][gid + 8][it * 8 + 2 * gth + 1] = c[it][3];
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += NWARPS * 32) {
        const int r_loc = idx / T_MAX;
        const int t     = idx % T_MAX;
        const int row   = m0 + r_loc;
        if (t < nt && row < M) {
            float val = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                val += s_C[w][r_loc][t];
            }
            partials_ptr[((int64_t) ks * M + row) * nt + t] = val;
        }
    }

    if constexpr (FUSED_REDUCE) {
        __syncthreads();
        __threadfence();
        __shared__ bool s_is_last;
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&done_ptr[blockIdx.x], 1u);
            s_is_last = (prev == (unsigned int) (ks_count - 1));
            if (s_is_last) {
                asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ptr[blockIdx.x]), "r"(0u) : "memory");
            }
        }
        __syncthreads();
        if (s_is_last) {
            const float rscale = dsv4_hc_fp8_restore_scale();
            const int64_t stride = (int64_t) M * nt;
            for (int idx = tid; idx < M_TILE * nt; idx += NWARPS * 32) {
                const int r_loc = idx / nt;
                const int t     = idx - r_loc * nt;
                const int row   = m0 + r_loc;
                if (row < M) {
                    const int64_t off = (int64_t) row * nt + t;
                    float sum = 0.0f;
                    for (int k_i = 0; k_i < ks_count; ++k_i) {
                        sum += __ldcg(partials_ptr + (int64_t) k_i * stride + off);
                    }
                    if (row < r) {
                        const float v = scale * (sum * (w_down_s_ptr[row] * rscale));
                        lo_f16_ptr[(int64_t) t * r + row] = __float2half_rn(v / (1.0f + expf(-v)));
                    } else {
                        inject_ptr[(int64_t) t * DSV4_HC + (row - r)] = sum * (w_inject_s_ptr[row - r] * rscale);
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_down_ptr, w_inject_ptr, xn_f16_ptr, partials_ptr, r, M, K, K_per_cta, nt_in, sw_down, sw_inject, w_immutable,
        done_ptr, w_down_s_ptr, w_inject_s_ptr, lo_f16_ptr, inject_ptr, ks_count, scale);
    NO_DEVICE_CODE;
#endif
}

static __global__ void dsv4_hc_mix_down_reduce_fp8_kernel(
        const float * partials_ptr,
        const float * w_down_s_ptr,
        const float * w_inject_s_ptr,
        __half * lo_f16_ptr,
        float * inject_ptr,
        const int r,
        const int M,
        const int nt_in,
        const int ks_count,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    int nt = nt_in;
    if (gridDim.y > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.y);
        partials_ptr += (int64_t) blockIdx.y * ks_count * M * 16;
        lo_f16_ptr   += (int64_t) 16 * blockIdx.y * r;
        if (inject_ptr != nullptr) {
            inject_ptr += (int64_t) 16 * blockIdx.y * DSV4_HC;
        }
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * nt;
    if (idx < total) {
        const int row = idx / nt;
        const int t   = idx - row * nt;
        float sum = 0.0f;
        const int64_t stride = (int64_t) M * nt;
        for (int ks = 0; ks < ks_count; ++ks) {
            sum += partials_ptr[(int64_t) ks * stride + idx];
        }
        const float rscale = dsv4_hc_fp8_restore_scale();
        if (row < r) {
            const float v = scale * (sum * (w_down_s_ptr[row] * rscale));
            lo_f16_ptr[(int64_t) t * r + row] = __float2half_rn(v / (1.0f + expf(-v)));
        } else {
            inject_ptr[(int64_t) t * DSV4_HC + (row - r)] = sum * (w_inject_s_ptr[row - r] * rscale);
        }
    }
}

template <int KW, int M_TILE, int N_TILES = 1>
static __global__ __launch_bounds__(DSV4_HC * KW * 32, N_TILES == 1 ? 4 : 2) void dsv4_hc_mix_up_mma_fp8_kernel(
        const __half * xn_f16_ptr,
        const __half * lo_f16_ptr,
        const uint8_t * w_up_ptr,
        const float * w_up_s_ptr,
        float * mixed_ptr,
        __half * mixed_f16_ptr,
        const int n_embd,
        const int r,
        const int nt_in,
        const int64_t sw_up,
        const float scale,
        const int w_immutable) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(M_TILE == 8 || M_TILE == 16, "M_TILE must be 8 or 16");
    constexpr int K_STEP = 64;
    constexpr int T_MAX  = 8 * N_TILES;
    const int hc_dim = DSV4_HC * n_embd;

    int nt = nt_in;
    if (gridDim.y > 1) {
        nt = min(16, nt_in - 16 * (int) blockIdx.y);
        xn_f16_ptr += (int64_t) 16 * blockIdx.y * hc_dim;
        lo_f16_ptr += (int64_t) 16 * blockIdx.y * r;
        mixed_ptr  += (int64_t) 16 * blockIdx.y * n_embd;
        if (mixed_f16_ptr != nullptr) {
            mixed_f16_ptr += (int64_t) 16 * blockIdx.y * n_embd;
        }
    }

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int h      = warp / KW;
    const int kw     = warp % KW;
    const int tid    = warp * 32 + lane;
    const int i0     = blockIdx.x * M_TILE;

    const int gid = lane >> 2;
    const int gth = lane & 3;

    uint64_t l2_pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2_pol));
#endif

    const int ih0 = h * n_embd + i0 + gid;
    const uint8_t * w0_row = w_up_ptr + (int64_t) ih0 * sw_up + gth * 16;
    const int ih1 = h * n_embd + i0 + gid + 8;
    const uint8_t * w1_row = (M_TILE == 16) ? (w_up_ptr + (int64_t) ih1 * sw_up + gth * 16) : nullptr;

    const int k_stride = KW * K_STEP;
    const int k_init   = kw * K_STEP;

    if (!w_immutable) {
        ggml_cuda_pdl_sync();
    }
    uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (k_init < r) {
        w0_nxt = dsv4_hc_ld_evict_u4(w0_row + k_init, l2_pol);
        if constexpr (M_TILE == 16) {
            w1_nxt = dsv4_hc_ld_evict_u4(w1_row + k_init, l2_pol);
        }
    }
    if (w_immutable) {
        ggml_cuda_pdl_sync();
    }
    ggml_cuda_pdl_lc();

    float c[N_TILES][4];
#pragma unroll
    for (int it = 0; it < N_TILES; ++it) {
        c[it][0] = 0.0f; c[it][1] = 0.0f; c[it][2] = 0.0f; c[it][3] = 0.0f;
    }

    auto mma_half = [&](const uint4 w0, const uint4 w1, int k_off) {
        const uint32_t a1_0 = (M_TILE == 16) ? w1.x : 0u;
        const uint32_t a3_0 = (M_TILE == 16) ? w1.y : 0u;
        const uint32_t a1_1 = (M_TILE == 16) ? w1.z : 0u;
        const uint32_t a3_1 = (M_TILE == 16) ? w1.w : 0u;
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t_idx = it * 8 + gid;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if (t_idx < nt) {
                const uint4 lv = *reinterpret_cast<const uint4 *>(lo_f16_ptr + (int64_t) t_idx * r + k_off);
                b0 = lv.x; b1 = lv.y; b2 = lv.z; b3 = lv.w;
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.x), "r"(a1_0), "r"(w0.y), "r"(a3_0), "r"(b0), "r"(b1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c[it][0]), "+f"(c[it][1]), "+f"(c[it][2]), "+f"(c[it][3])
                : "r"(w0.z), "r"(a1_1), "r"(w0.w), "r"(a3_1), "r"(b2), "r"(b3));
        }
    };

    if (k_init < r) {
        for (int k = k_init; k < r; k += k_stride) {
            const uint4 w0_cur = w0_nxt;
            const uint4 w1_cur = w1_nxt;
            const int kn = k + k_stride;
            if (kn < r) {
                w0_nxt = dsv4_hc_ld_evict_u4(w0_row + kn, l2_pol);
                if constexpr (M_TILE == 16) {
                    w1_nxt = dsv4_hc_ld_evict_u4(w1_row + kn, l2_pol);
                }
            }
            const uint4 w0_lo = dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w0_cur.x, w0_cur.y));
            const uint4 w1_lo = (M_TILE == 16) ? dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w1_cur.x, w1_cur.y)) : make_uint4(0u, 0u, 0u, 0u);
            mma_half(w0_lo, w1_lo, k + gth * 16);
            const uint4 w0_hi = dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w0_cur.z, w0_cur.w));
            const uint4 w1_hi = (M_TILE == 16) ? dsv4_hc_fp8_u2_to_f16_u4(make_uint2(w1_cur.z, w1_cur.w)) : make_uint4(0u, 0u, 0u, 0u);
            mma_half(w0_hi, w1_hi, k + gth * 16 + 8);
        }
    }

    __shared__ float s_g[KW][DSV4_HC][M_TILE][T_MAX + 1];
    if constexpr (KW > 1) {
#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t0 = it * 8 + 2 * gth + 0;
            const int t1 = it * 8 + 2 * gth + 1;
            s_g[kw][h][gid][t0] = c[it][0];
            s_g[kw][h][gid][t1] = c[it][1];
            if constexpr (M_TILE == 16) {
                s_g[kw][h][gid + 8][t0] = c[it][2];
                s_g[kw][h][gid + 8][t1] = c[it][3];
            }
        }
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int it = 0; it < N_TILES; ++it) {
                const int t0 = it * 8 + 2 * gth + 0;
                const int t1 = it * 8 + 2 * gth + 1;
                c[it][0] = s_g[0][h][gid][t0];
                c[it][1] = s_g[0][h][gid][t1];
                if constexpr (M_TILE == 16) {
                    c[it][2] = s_g[0][h][gid + 8][t0];
                    c[it][3] = s_g[0][h][gid + 8][t1];
                }
#pragma unroll
                for (int k_i = 1; k_i < KW; ++k_i) {
                    c[it][0] += s_g[k_i][h][gid][t0];
                    c[it][1] += s_g[k_i][h][gid][t1];
                    if constexpr (M_TILE == 16) {
                        c[it][2] += s_g[k_i][h][gid + 8][t0];
                        c[it][3] += s_g[k_i][h][gid + 8][t1];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (kw == 0) {
        const float rscale = dsv4_hc_fp8_restore_scale();
        const float s0 = w_up_s_ptr[ih0] * rscale;
        const float s1 = (M_TILE == 16) ? (w_up_s_ptr[ih1] * rscale) : 0.0f;

#pragma unroll
        for (int it = 0; it < N_TILES; ++it) {
            const int t0 = it * 8 + 2 * gth + 0;
            const int t1 = it * 8 + 2 * gth + 1;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (t0 < nt) {
                p0 = __fmul_rn(__half2float(xn_f16_ptr[(int64_t) t0 * hc_dim + ih0]), 1.0f / (1.0f + expf(-(c[it][0] * s0))));
                if constexpr (M_TILE == 16) {
                    p2 = __fmul_rn(__half2float(xn_f16_ptr[(int64_t) t0 * hc_dim + ih1]), 1.0f / (1.0f + expf(-(c[it][2] * s1))));
                }
            }
            if (t1 < nt) {
                p1 = __fmul_rn(__half2float(xn_f16_ptr[(int64_t) t1 * hc_dim + ih0]), 1.0f / (1.0f + expf(-(c[it][1] * s0))));
                if constexpr (M_TILE == 16) {
                    p3 = __fmul_rn(__half2float(xn_f16_ptr[(int64_t) t1 * hc_dim + ih1]), 1.0f / (1.0f + expf(-(c[it][3] * s1))));
                }
            }
            s_g[0][h][gid][t0] = p0;
            s_g[0][h][gid][t1] = p1;
            if constexpr (M_TILE == 16) {
                s_g[0][h][gid + 8][t0] = p2;
                s_g[0][h][gid + 8][t1] = p3;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_TILE * T_MAX; idx += DSV4_HC * KW * 32) {
        const int t     = idx / M_TILE;
        const int r_loc = idx % M_TILE;
        if (t < nt) {
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_g[0][0][r_loc][t], s_g[0][1][r_loc][t]), s_g[0][2][r_loc][t]), s_g[0][3][r_loc][t]);
            const float val = scale * sum;
            const int64_t out_idx = (int64_t) t * n_embd + i0 + r_loc;
            mixed_ptr[out_idx] = val;
            if (mixed_f16_ptr != nullptr) {
                mixed_f16_ptr[out_idx] = __float2half_rn(val);
            }
        }
    }
#else
    GGML_UNUSED_VARS(xn_f16_ptr, lo_f16_ptr, w_up_ptr, w_up_s_ptr, mixed_ptr, mixed_f16_ptr, n_embd, r, nt_in, sw_up, scale, w_immutable);
    NO_DEVICE_CODE;
#endif
}

// High-bandwidth Ampere T=1 streaming FP8 dsv4_hc_mix path:
// 2-kernel design (zero norm launch, zero split-K reduce launch):
//   1) dsv4_hc_mix_down_fp8_t1_m16_ks8_fused: M_TILE=16, KS=8 (4 streams x 2 K-chunks of 1024) = 136 CTAs,
//      4 warps/CTA = 4 rows/warp, cooperative 128-bit x+gamma load into bank-conflict-free s_xg[64][5],
//      software-pipelined 128-bit streaming weight loads, 4-row butterfly warp_sum4, fused split-K reduction.
//   2) dsv4_hc_mix_up_fp8_t1_fast: 256 CTAs x 4 warps/CTA x 2 rows/warp (half-warp 128-bit loads),
//      preloaded epilogue inputs, 4-shuffle 4-stream butterfly, 4-way parallel sigmoid epilogue.
static constexpr int DSV4_HC_FP8_T1_RPB = 16;
static constexpr int DSV4_HC_FP8_T1_KS  = 16;

static __device__ __forceinline__ float dsv4_hc_warp_sum4(float r0, float r1, float r2, float r3, int lane) {
    const bool u16 = (lane & 16) != 0;
    const float p0 = (u16 ? r2 : r0) + __shfl_xor_sync(0xffffffffu, u16 ? r0 : r2, 16);
    const float p1 = (u16 ? r3 : r1) + __shfl_xor_sync(0xffffffffu, u16 ? r1 : r3, 16);
    const bool u8  = (lane & 8) != 0;
    float s = (u8 ? p1 : p0) + __shfl_xor_sync(0xffffffffu, u8 ? p0 : p1, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

static __device__ __forceinline__ float dsv4_hc_fp8_u32_dot_f4(uint32_t w4, float4 xv) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const uint32_t h01 = dsv4_hc_fp8x2_to_f16x2((uint16_t)(w4 & 0xFFFFU));
    const uint32_t h23 = dsv4_hc_fp8x2_to_f16x2((uint16_t)(w4 >> 16));
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&h01));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&h23));
    return __fmaf_rn(f01.x, xv.x, __fmaf_rn(f01.y, xv.y, __fmaf_rn(f23.x, xv.z, f23.y * xv.w)));
#else
    GGML_UNUSED_VARS(w4, xv);
    return 0.0f;
#endif
}

static __global__ __launch_bounds__(4 * 32, 8) void dsv4_hc_mix_down_fp8_t1_m16_ks16_fused(
        const float   * __restrict__ x,
        const float   * __restrict__ gamma,
        const uint8_t * __restrict__ w_down,
        const uint8_t * __restrict__ w_inject,
        const float   * __restrict__ w_down_s,
        const float   * __restrict__ w_inject_s,
        float         * __restrict__ partials,
        float         * __restrict__ ss_tile,
        unsigned int  * __restrict__ done_ptr,
        float         * __restrict__ lo,
        float         * __restrict__ inject,
        float         * __restrict__ rs_out,
        const int n_embd,
        const int r,
        const int n_rows,
        const int64_t sw_down,
        const int64_t sw_inject,
        const float eps,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y; // 0..3 -> 4 rows per warp
    const int tid    = warp * WARP_SIZE + lane;
    const int tile   = (int) blockIdx.x;
    const int row0   = tile * DSV4_HC_FP8_T1_RPB;
    const int ks     = (int) blockIdx.y; // 0..15
    const int h      = ks >> 2;          // 0..3 (stream)
    const int c      = ks & 3;           // 0..3 (K-chunk)
    const int chunk  = n_embd >> 2;      // 512 for n_embd=2048
    const int k_base = c * chunk;

    const int64_t h_elem_off = (int64_t) h * n_embd;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + h_elem_off);
    const float4 * g4 = reinterpret_cast<const float4 *>(gamma + h_elem_off);

    // Padded stride=5 float4s (20 banks) guarantees 0 bank conflicts on LDS.128 across quarter-warps.
    __shared__ float4 s_xg[32][5];
    __shared__ float  s_ss[4];

    float ss_loc = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const int w_row_base = row0 + warp * 4;

    const uint8_t * wp_row[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int row = w_row_base + ri;
        wp_row[ri] = (row < n_rows)
            ? ((row < r) ? (w_down + (int64_t) row * sw_down) : (w_inject + (int64_t) (row - r) * sw_inject))
            : nullptr;
    }

    for (int off = 0; off < chunk; off += 512) {
        const int elem4 = ((k_base + off) >> 2) + tid;
        const float4 a = x4[elem4];
        const float4 g = g4[elem4];
        ss_loc += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        s_xg[tid >> 2][tid & 3] = make_float4(a.x*g.x, a.y*g.y, a.z*g.z, a.w*g.w);

        // Issue weight loads BEFORE __syncthreads() to overlap DRAM latency with s_xg setup!
        const int64_t byte_off = h_elem_off + k_base + off + lane * 16;
        uint4 wv[4];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (wp_row[ri] != nullptr) {
                asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(wv[ri].x), "=r"(wv[ri].y), "=r"(wv[ri].z), "=r"(wv[ri].w)
                    : "l"(wp_row[ri] + byte_off));
            } else {
                wv[ri] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const float4 xg0 = s_xg[lane][0];
        const float4 xg1 = s_xg[lane][1];
        const float4 xg2 = s_xg[lane][2];
        const float4 xg3 = s_xg[lane][3];
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            acc[ri] += (dsv4_hc_fp8_u32_dot_f4(wv[ri].x, xg0) + dsv4_hc_fp8_u32_dot_f4(wv[ri].y, xg1))
                     + (dsv4_hc_fp8_u32_dot_f4(wv[ri].z, xg2) + dsv4_hc_fp8_u32_dot_f4(wv[ri].w, xg3));
        }
        if (off + 512 < chunk) {
            __syncthreads();
        }
    }

    ss_loc = warp_reduce_sum(ss_loc);
    if (lane == 0) {
        s_ss[warp] = ss_loc;
    }

    // 4-row butterfly reduction in 6 shuffles (vs 20) + 4 parallel stores per warp!
    const float sum4 = dsv4_hc_warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    if ((lane & 7) == 0) {
        const int row = w_row_base + (lane >> 3);
        if (row < n_rows) {
            partials[(int64_t) ks * n_rows + row] = sum4;
        }
    }

    __syncthreads();
    if (tid == 0) {
        ss_tile[(int64_t) tile * DSV4_HC_FP8_T1_KS + ks] = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
    }
    __threadfence();
    __shared__ bool s_is_last;
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&done_ptr[tile], 1u);
        s_is_last = (prev == (unsigned int) (DSV4_HC_FP8_T1_KS - 1));
        if (s_is_last) {
            asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(&done_ptr[tile]), "r"(0u) : "memory");
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ float s_rs[DSV4_HC];
        if (tid < DSV4_HC) {
            const float * sp = ss_tile + (int64_t) tile * DSV4_HC_FP8_T1_KS + tid * 4;
            const float sq = __ldcg(sp + 0) + __ldcg(sp + 1) + __ldcg(sp + 2) + __ldcg(sp + 3);
            const float rsh = rsqrtf(sq / (float) n_embd + eps);
            s_rs[tid] = rsh;
            if (tile == 0) {
                rs_out[tid] = rsh;
            }
        }
        __syncthreads();
        if (tid < DSV4_HC_FP8_T1_RPB) {
            const int row = row0 + tid;
            if (row < n_rows) {
                float sum = 0.0f;
#pragma unroll
                for (int hh = 0; hh < DSV4_HC; ++hh) {
                    const float dv = __ldcg(partials + (int64_t) (hh * 4 + 0) * n_rows + row)
                                   + __ldcg(partials + (int64_t) (hh * 4 + 1) * n_rows + row)
                                   + __ldcg(partials + (int64_t) (hh * 4 + 2) * n_rows + row)
                                   + __ldcg(partials + (int64_t) (hh * 4 + 3) * n_rows + row);
                    sum += s_rs[hh] * dv;
                }
                const float rscale = dsv4_hc_fp8_restore_scale();
                if (row < r) {
                    const float v = scale * (sum * (w_down_s[row] * rscale));
                    lo[row] = v / (1.0f + expf(-v));
                } else {
                    inject[row - r] = sum * (w_inject_s[row - r] * rscale);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, gamma, w_down, w_inject, w_down_s, w_inject_s, partials, ss_tile, done_ptr,
        lo, inject, rs_out, n_embd, r, n_rows, sw_down, sw_inject, eps, scale);
    NO_DEVICE_CODE;
#endif
}

// High-occupancy Ampere T=1 FP8 HC mix-up: 512 CTAs (4 rows/CTA, 1 row/warp x 32 lanes x 8B = 256B),
// issues all 4 stream weight loads FIRST, overlaps epilogue x/gamma/w_up_s loads with FP8 decode/FMA.
static __global__ __launch_bounds__(4 * 32, 8) void dsv4_hc_mix_up_fp8_t1_512(
        const float   * __restrict__ x,
        const float   * __restrict__ gamma,
        const float   * __restrict__ rs,
        const float   * __restrict__ lo,
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ w_up_s,
        float         * __restrict__ mixed,
        __half        * __restrict__ mixed_f16,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane = threadIdx.x; // 0..31 -> 32 x 8B = 256B per pass
    const int warp = threadIdx.y; // 0..3 -> 4 rows per CTA
    const int i    = (int) blockIdx.x * 4 + warp;
    if (i >= n_embd) {
        return;
    }

    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);
    float acc[DSV4_HC] = {};
    float pre_xn = 0.0f;
    float pre_sc = 0.0f;
    for (int k = lane * 8; k < r; k += 256) {
        uint2 wv[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                : "=r"(wv[h].x), "=r"(wv[h].y)
                : "l"(w_up + (int64_t) ih * sw_up + k));
        }
        // Issue epilogue loads AFTER w_up DRAM loads so both overlap in flight!
        if (k == lane * 8 && (lane & 7) == 0) {
            const int hh = lane >> 3;
            const int ih = i + hh * n_embd;
            pre_xn = rs[hh] * x[ih] * gamma[ih];
            pre_sc = w_up_s[ih] * dsv4_hc_fp8_restore_scale();
        }
        const float4 l0 = lo4[(k >> 2) + 0];
        const float4 l1 = lo4[(k >> 2) + 1];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            acc[h] += dsv4_hc_fp8_u32_dot_f4(wv[h].x, l0) + dsv4_hc_fp8_u32_dot_f4(wv[h].y, l1);
        }
    }

    const float sum4 = dsv4_hc_warp_sum4(acc[0], acc[1], acc[2], acc[3], lane);
    float ph = 0.0f;
    if ((lane & 7) == 0) {
        ph = __fmul_rn(pre_xn, 1.0f / (1.0f + expf(-(sum4 * pre_sc))));
    }
    const float p1 = __shfl_down_sync(0xffffffffu, ph, 8);
    const float p2 = __shfl_down_sync(0xffffffffu, ph, 16);
    const float p3 = __shfl_down_sync(0xffffffffu, ph, 24);
    if (lane == 0) {
        const float out_val = scale * __fadd_rn(__fadd_rn(__fadd_rn(ph, p1), p2), p3);
        mixed[i] = out_val;
        if (mixed_f16 != nullptr) {
            mixed_f16[i] = __float2half_rn(out_val);
        }
    }
#else
    GGML_UNUSED_VARS(x, gamma, rs, lo, w_up, w_up_s, mixed, mixed_f16, n_embd, r, sw_up, scale);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(4 * 32, 8) void dsv4_hc_mix_up_fp8_t1_fast(
        const float   * __restrict__ x,
        const float   * __restrict__ gamma,
        const float   * __restrict__ rs,
        const float   * __restrict__ lo,
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ w_up_s,
        float         * __restrict__ mixed,
        __half        * __restrict__ mixed_f16,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = threadIdx.x;
    const int half_w = lane >> 4; // 0..1 -> 2 rows per warp
    const int sub    = lane & 15; // 0..15 -> 16 lanes x 16B = 256B/pass
    const int i      = (int) blockIdx.x * 8 + threadIdx.y * 2 + half_w;
    if (i >= n_embd) {
        return;
    }

    // Preload epilogue inputs (rs, x, gamma, w_up_s) on 4 lanes (1 per stream) so L2/DRAM latency
    // hides completely behind the streaming FP8 weight loads!
    float pre_xn = 0.0f;
    float pre_sc = 0.0f;
    if ((sub & 3) == 0) {
        const int hh = sub >> 2;
        const int ih = i + hh * n_embd;
        pre_xn = rs[hh] * x[ih] * gamma[ih];
        pre_sc = w_up_s[ih] * dsv4_hc_fp8_restore_scale();
    }

    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);
    float acc[DSV4_HC] = {};
    for (int k = sub * 16; k < r; k += 256) {
        uint4 wv[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                : "=r"(wv[h].x), "=r"(wv[h].y), "=r"(wv[h].z), "=r"(wv[h].w)
                : "l"(w_up + (int64_t) ih * sw_up + k));
        }
        const float4 l0 = lo4[(k >> 2) + 0];
        const float4 l1 = lo4[(k >> 2) + 1];
        const float4 l2 = lo4[(k >> 2) + 2];
        const float4 l3 = lo4[(k >> 2) + 3];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            acc[h] += (dsv4_hc_fp8_u32_dot_f4(wv[h].x, l0) + dsv4_hc_fp8_u32_dot_f4(wv[h].y, l1))
                    + (dsv4_hc_fp8_u32_dot_f4(wv[h].z, l2) + dsv4_hc_fp8_u32_dot_f4(wv[h].w, l3));
        }
    }

    // 4-stream 16-lane butterfly reduction in 4 shuffles (vs 16):
    // sub 0..3 -> stream 0, 4..7 -> stream 1, 8..11 -> stream 2, 12..15 -> stream 3.
    const bool u8  = (sub & 8) != 0;
    const float b0 = (u8 ? acc[2] : acc[0]) + __shfl_xor_sync(0xffffffffu, u8 ? acc[0] : acc[2], 8, 16);
    const float b1 = (u8 ? acc[3] : acc[1]) + __shfl_xor_sync(0xffffffffu, u8 ? acc[1] : acc[3], 8, 16);
    const bool u4  = (sub & 4) != 0;
    float s = (u4 ? b1 : b0) + __shfl_xor_sync(0xffffffffu, u4 ? b0 : b1, 4, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 2, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 1, 16);

    // 4-way parallel sigmoid epilogue across lanes sub = 0, 4, 8, 12.
    float ph = 0.0f;
    if ((sub & 3) == 0) {
        ph = __fmul_rn(pre_xn, 1.0f / (1.0f + expf(-(s * pre_sc))));
    }
    const float p1 = __shfl_down_sync(0xffffffffu, ph, 4, 16);
    const float p2 = __shfl_down_sync(0xffffffffu, ph, 8, 16);
    const float p3 = __shfl_down_sync(0xffffffffu, ph, 12, 16);
    if (sub == 0) {
        const float out_val = scale * __fadd_rn(__fadd_rn(__fadd_rn(ph, p1), p2), p3);
        mixed[i] = out_val;
        if (mixed_f16 != nullptr) {
            mixed_f16[i] = __float2half_rn(out_val);
        }
    }
#else
    GGML_UNUSED_VARS(x, gamma, rs, lo, w_up, w_up_s, mixed, mixed_f16, n_embd, r, sw_up, scale);
    NO_DEVICE_CODE;
#endif
}

static unsigned int * dsv4_hc_get_splitk_done_buf(ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    static constexpr int MAX_TILES = 256;
    const int stream_no = ctx.curr_stream_no;
    if (stream_no < 0 || stream_no >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    unsigned int * ptr = ctx.nvfp4_ctx.hc_done_buf[stream_no];
    if (ptr != nullptr) {
        return ptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    ggml_cuda_set_device(ctx.device);
    unsigned int * new_buf = nullptr;
    if (cudaMalloc(&new_buf, MAX_TILES * sizeof(unsigned int)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(new_buf, 0, MAX_TILES * sizeof(unsigned int), stream) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(new_buf);
        return nullptr;
    }
    ctx.nvfp4_ctx.hc_done_buf[stream_no] = new_buf;
    return new_buf;
}
#endif
#endif

template <int nt>
static __device__ __noinline__ float dsv4_hc_mix_norm_first_dot_q8_0(
        const float * x, const float * gamma, const block_q8_0 * w,
        const float (*ss)[nt], int t, int n_embd, float eps) {
    constexpr int parts = DSV4_HC_MIX_DOWN_WARPS / DSV4_HC;
    const int nb_stream = n_embd / QK8_0;
    float sum = 0.0f;
    for (int h = 0; h < DSV4_HC; ++h) {
        float sq = 0.0f;
        for (int p = h*parts; p < (h + 1)*parts; ++p) {
            sq += ss[p][t];
        }
        const float s = rsqrtf(sq/n_embd + eps);
        for (int b = h*nb_stream; b < (h + 1)*nb_stream; ++b) {
            const block_q8_0 * blk = w + b;
            const float d = __half2float(blk->d);
            const int base = b * QK8_0;
            for (int k = 0; k < QK8_0; ++k) {
                sum += (d * (float) blk->qs[k]) * ((s * x[base + k]) * gamma[base + k]);
            }
        }
    }
    return sum;
}

template <int nt>
static __global__ void dsv4_hc_mix_down_q8_0(
        const float * x, const float * gamma, const block_q8_0 * w_down, const block_q8_0 * w_inject,
        float * lo, float * inject, float * rs,
        const int n_embd, const int r,
        const int64_t sw_down, const int64_t sw_inject, const float eps, const float scale) {
    constexpr int W     = DSV4_HC_MIX_DOWN_WARPS;
    constexpr int parts = W/DSV4_HC;
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int warp   = threadIdx.x / WARP_SIZE;
    const int lane   = threadIdx.x % WARP_SIZE;
    const int g      = lane >> 2; // 0..7 blocks per step
    const int sub    = lane & 3;  // 0..3 -> 8 elements per lane
    const int row    = blockIdx.x;
    const int hc_dim = DSV4_HC*n_embd;
    const int nbw    = (hc_dim / QK8_0) / W;

    const block_q8_0 * w = row < r ? w_down + row*sw_down : w_inject + (row - r)*sw_inject;

    const bool x_vec4 = (((uintptr_t) x & 15) == 0);
    const bool g_vec4 = (((uintptr_t) gamma & 15) == 0);
    const float4 * x4 = x_vec4 ? (const float4 *) x : nullptr;
    const float4 * g4 = g_vec4 ? (const float4 *) gamma : nullptr;
    float acc[nt] = {};
    float ss[nt] = {};
    for (int b = warp*nbw + g; b < (warp + 1)*nbw; b += 8) {
        const block_q8_0 * blk = w + b;
        const float d = __half2float(blk->d);
        uint16_t q16[4];
        memcpy(q16, blk->qs + sub*8, 8);
        const float qf[8] = {
            (float) (int8_t) (q16[0] & 0xff), (float) (int8_t) (q16[0] >> 8),
            (float) (int8_t) (q16[1] & 0xff), (float) (int8_t) (q16[1] >> 8),
            (float) (int8_t) (q16[2] & 0xff), (float) (int8_t) (q16[2] >> 8),
            (float) (int8_t) (q16[3] & 0xff), (float) (int8_t) (q16[3] >> 8),
        };
        const int elem8 = b*4 + sub;
        const int elem0 = elem8*8;
        const float4 ga = g_vec4 ? g4[2*elem8 + 0] : make_float4(gamma[elem0 + 0], gamma[elem0 + 1], gamma[elem0 + 2], gamma[elem0 + 3]);
        const float4 gb = g_vec4 ? g4[2*elem8 + 1] : make_float4(gamma[elem0 + 4], gamma[elem0 + 5], gamma[elem0 + 6], gamma[elem0 + 7]);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const int xbase = t*hc_dim + elem0;
            const float4 a  = x_vec4 ? x4[t*(hc_dim/4) + 2*elem8 + 0] : make_float4(x[xbase + 0], x[xbase + 1], x[xbase + 2], x[xbase + 3]);
            const float4 bv = x_vec4 ? x4[t*(hc_dim/4) + 2*elem8 + 1] : make_float4(x[xbase + 4], x[xbase + 5], x[xbase + 6], x[xbase + 7]);
            ss[t] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + bv.x*bv.x + bv.y*bv.y + bv.z*bv.z + bv.w*bv.w;
            const float qdot = qf[0]*(a.x*ga.x) + qf[1]*(a.y*ga.y) + qf[2]*(a.z*ga.z) + qf[3]*(a.w*ga.w)
                             + qf[4]*(bv.x*gb.x) + qf[5]*(bv.y*gb.y) + qf[6]*(bv.z*gb.z) + qf[7]*(bv.w*gb.w);
            acc[t] += d * qdot;
        }
    }

    __shared__ float s_acc[W][nt];
    __shared__ float s_ss[W][nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        ss[t] = warp_reduce_sum(ss[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            s_acc[warp][t] = acc[t];
            s_ss[warp][t] = ss[t];
        }
    }
    __syncthreads();

    if (threadIdx.x >= nt) {
        return;
    }
    const int t = threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        float sq = 0.0f;
        float dv = 0.0f;
#pragma unroll
        for (int p = h*parts; p < (h + 1)*parts; ++p) {
            sq += s_ss[p][t];
            dv += s_acc[p][t];
        }
        const float s = rsqrtf(sq/n_embd + eps);
        sum += s*dv;
        if (row == 0) {
            rs[t*DSV4_HC + h] = s;
        }
    }

    if (!isfinite(sum)) {
        sum = dsv4_hc_mix_norm_first_dot_q8_0<nt>(x + t*hc_dim, gamma, w, s_ss, t, n_embd, eps);
    }
    if (row < r) {
        const float v = scale*sum;
        lo[t*r + row] = v/(1.0f + expf(-v));
    } else {
        inject[t*DSV4_HC + row - r] = sum;
    }
}

template <int nt>
static __global__ void dsv4_hc_mix_up_q8_0(
        const float * x, const float * gamma, const float * rs, const float * lo, const block_q8_0 * w_up,
        float * mixed, const int n_embd, const int r, const int64_t sw_up, const float scale) {
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int h    = lane / 8;
    const int sub  = lane % 8;
    const int hc_dim = DSV4_HC*n_embd;
    const int i = blockIdx.x*DSV4_HC_MIX_UP_WARPS + warp;
    const int ih = i + n_embd*h;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();
    float xv[nt];
    const float gv = gamma[ih];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        xv[t] = x[t*hc_dim + ih];
    }

    extern __shared__ float4 lo_s4[]; // [nt][r/4]
    const float4 * lo4 = (const float4 *) lo;
    for (int k = threadIdx.x; k < nt*r/4; k += blockDim.x) {
        lo_s4[k] = lo4[k];
    }
    __syncthreads();

    const block_q8_0 * w = w_up + ih*sw_up;
    const int n_blk_r = r / QK8_0;
    float acc[nt] = {};
    for (int b = sub; b < n_blk_r; b += 8) {
        const block_q8_0 * blk = w + b;
        const float d = __half2float(blk->d);
        uint16_t q16[16];
        memcpy(q16, blk->qs, 32);
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 * lo_blk = lo_s4 + t*(r/4) + b*8;
            float qdot = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 v = lo_blk[k];
                const uint16_t u0 = q16[2*k + 0];
                const uint16_t u1 = q16[2*k + 1];
                qdot += (float) (int8_t) (u0 & 0xff) * v.x
                      + (float) (int8_t) (u0 >> 8)   * v.y
                      + (float) (int8_t) (u1 & 0xff) * v.z
                      + (float) (int8_t) (u1 >> 8)   * v.w;
            }
            acc[t] += d * qdot;
        }
    }

#pragma unroll
    for (int t = 0; t < nt; ++t) {
        float g = acc[t];
        g += __shfl_xor_sync(0xffffffff, g, 4, 8);
        g += __shfl_xor_sync(0xffffffff, g, 2, 8);
        g += __shfl_xor_sync(0xffffffff, g, 1, 8);
        const float xn = rs[t*DSV4_HC + h]*xv[t]*gv;
        const float p  = __fmul_rn(xn, 1.0f/(1.0f + expf(-g)));
        const float p1 = __shfl_sync(0xffffffff, p,  8, WARP_SIZE);
        const float p2 = __shfl_sync(0xffffffff, p, 16, WARP_SIZE);
        const float p3 = __shfl_sync(0xffffffff, p, 24, WARP_SIZE);
        if (lane == 0) {
            mixed[t*n_embd + i] = scale*__fadd_rn(__fadd_rn(__fadd_rn(p, p1), p2), p3);
        }
    }
}

static __global__ void dsv4_hc_mix_up_q8_0_t1_fast(
        const float * x,
        const float * gamma,
        const float * rs,
        const float * lo,
        const block_q8_0 * w_up,
        float * mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x;
    const int g    = lane >> 2; // 0..7 blocks per 256-elem chunk
    const int sub  = lane & 3;  // 0..3 -> 8 elements per lane
    const int i    = blockIdx.x * 2 + threadIdx.y;
    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);

    float acc[DSV4_HC] = {};
    const int n_chunks = r / 256;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b = ch * 8 + g;
        const int elem8 = b * 4 + sub;
        const float4 lo_a = lo4[2 * elem8 + 0];
        const float4 lo_b = lo4[2 * elem8 + 1];

        float ds[DSV4_HC];
        uint16_t q16[DSV4_HC][4];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            const block_q8_0 * blk = w_up + (int64_t) ih * sw_up + b;
            ds[h] = __half2float(blk->d);
            memcpy(q16[h], blk->qs + sub * 8, 8);
        }
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const float qdot =
                (float) (int8_t) (q16[h][0] & 0xff) * lo_a.x +
                (float) (int8_t) (q16[h][0] >> 8)   * lo_a.y +
                (float) (int8_t) (q16[h][1] & 0xff) * lo_a.z +
                (float) (int8_t) (q16[h][1] >> 8)   * lo_a.w +
                (float) (int8_t) (q16[h][2] & 0xff) * lo_b.x +
                (float) (int8_t) (q16[h][2] >> 8)   * lo_b.y +
                (float) (int8_t) (q16[h][3] & 0xff) * lo_b.z +
                (float) (int8_t) (q16[h][3] >> 8)   * lo_b.w;
            acc[h] += ds[h] * qdot;
        }
    }

#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        acc[h] = warp_reduce_sum(acc[h]);
    }

    if (lane == 0) {
        float p[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            const float xn = rs[h] * x[ih] * gamma[ih];
            p[h] = __fmul_rn(xn, 1.0f / (1.0f + expf(-acc[h])));
        }
        mixed[i] = scale * __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), p[2]), p[3]);
    }
}

template <int nt>
static void dsv4_hc_mix_launch_q8_0(
        cudaStream_t stream, const float * x, const float * gamma, const block_q8_0 * w_down, const block_q8_0 * w_inject,
        const block_q8_0 * w_up, float * lo, float * rs, float * mixed, float * inject, int n_embd, int r, int n_inject,
        int64_t sw_down, int64_t sw_inject, int64_t sw_up, float eps, float scale) {
    const int n_rows = r + n_inject;
    const ggml_cuda_kernel_launch_params down(dim3(n_rows),
            dim3(DSV4_HC_MIX_DOWN_WARPS*WARP_SIZE), 0, stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0<nt>, down,
            x, gamma, w_down, w_inject, lo, inject, rs, n_embd, r, sw_down, sw_inject, eps, scale);

    static_assert(16 % DSV4_HC_MIX_UP_WARPS == 0);
    const ggml_cuda_kernel_launch_params up(dim3(n_embd/DSV4_HC_MIX_UP_WARPS),
            dim3(DSV4_HC_MIX_UP_WARPS*WARP_SIZE), nt*r*sizeof(float), stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_up_q8_0<nt>, up,
            x, gamma, rs, lo, w_up, mixed, n_embd, r, sw_up, scale);
}

template <int nt>
static __global__ void dsv4_hc_mix_up_q6_k(
        const float * x, const float * gamma, const float * rs, const float * lo, const block_q6_K * w_up,
        float * mixed, const int n_embd, const int r, const int64_t sw_up, const float scale) {
    const int warp   = threadIdx.x / WARP_SIZE;
    const int lane   = threadIdx.x % WARP_SIZE;
    const int il     = lane & 31;
    const int hc_dim = DSV4_HC * n_embd;
    const int i      = blockIdx.x * DSV4_HC_MIX_UP_WARPS + warp;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    extern __shared__ float lo_s[]; // [nt][r]
    float4 * lo_s4 = reinterpret_cast<float4 *>(lo_s);
    const float4 * lo4 = reinterpret_cast<const float4 *>(lo);
    for (int k = threadIdx.x; k < nt * r / 4; k += blockDim.x) {
        lo_s4[k] = lo4[k];
    }
    __syncthreads();

    const int n_blk_r = r / QK_K;
    constexpr int ip_step = WARP_SIZE >= 64 ? 2 : 1;
    const int ip_start = WARP_SIZE >= 64 ? (lane >> 5) : 0;

    float sum[nt] = {};
#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        const int ih = i + n_embd * h;
        const block_q6_K * w = w_up + (int64_t) ih * sw_up;
        float acc[nt] = {};
        for (int b = 0; b < n_blk_r; ++b) {
            const block_q6_K * blk = w + b;
            const float d = __half2float(blk->d);
            float bacc[nt] = {};
#pragma unroll
            for (int ip = ip_start; ip < 2; ip += ip_step) {
                const int is = 8 * ip + (il >> 4);
                const uint8_t * ql = blk->ql + 64 * ip + il;
                const uint8_t   qh = blk->qh[32 * ip + il];
                const int8_t  * sc = blk->scales + is;
                const float w0 = (float) ((int) sc[0] * ((int) ((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
                const float w1 = (float) ((int) sc[2] * ((int) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
                const float w2 = (float) ((int) sc[4] * ((int) ((ql[ 0] >> 4)  | (((qh >> 4) & 3) << 4)) - 32));
                const float w3 = (float) ((int) sc[6] * ((int) ((ql[32] >> 4)  | (((qh >> 6) & 3) << 4)) - 32));
                const int base = b * QK_K + 128 * ip + il;
#pragma unroll
                for (int t = 0; t < nt; ++t) {
                    const float * lt = lo_s + t * r + base;
                    bacc[t] += w0 * lt[0] + w1 * lt[32] + w2 * lt[64] + w3 * lt[96];
                }
            }
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                acc[t] += d * bacc[t];
            }
        }
        const float gv = lane == 0 ? gamma[ih] : 0.0f;
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float g = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float xn = rs[t * DSV4_HC + h] * x[t * hc_dim + ih] * gv;
                const float p  = __fmul_rn(xn, 1.0f / (1.0f + expf(-g)));
                sum[t] = (h == 0) ? p : __fadd_rn(sum[t], p);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            mixed[t * n_embd + i] = scale * sum[t];
        }
    }
}

static __global__ void dsv4_hc_mix_up_q6_k_t1_fast(
        const float * x,
        const float * gamma,
        const float * rs,
        const float * lo,
        const block_q6_K * w_up,
        float * mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane = threadIdx.x;
    const int il   = lane & 31;
    const int i    = blockIdx.x * 2 + threadIdx.y;

    const int n_blk_r = r / QK_K;
    constexpr int ip_step = WARP_SIZE >= 64 ? 2 : 1;
    const int ip_start = WARP_SIZE >= 64 ? (lane >> 5) : 0;

    float acc[DSV4_HC] = {};
    for (int b = 0; b < n_blk_r; ++b) {
        float ds[DSV4_HC];
        float bacc[DSV4_HC] = {};
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            ds[h] = __half2float(w_up[(int64_t) ih * sw_up + b].d);
        }
#pragma unroll
        for (int ip = ip_start; ip < 2; ip += ip_step) {
            const int base = b * QK_K + 128 * ip + il;
            const float lo0 = lo[base +  0];
            const float lo1 = lo[base + 32];
            const float lo2 = lo[base + 64];
            const float lo3 = lo[base + 96];
            const int is = 8 * ip + (il >> 4);
#pragma unroll
            for (int h = 0; h < DSV4_HC; ++h) {
                const int ih = i + h * n_embd;
                const block_q6_K * blk = w_up + (int64_t) ih * sw_up + b;
                const uint8_t * ql = blk->ql + 64 * ip + il;
                const uint8_t   qh = blk->qh[32 * ip + il];
                const int8_t  * sc = blk->scales + is;
                const float w0 = (float) ((int) sc[0] * ((int) ((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
                const float w1 = (float) ((int) sc[2] * ((int) ((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
                const float w2 = (float) ((int) sc[4] * ((int) ((ql[ 0] >> 4)  | (((qh >> 4) & 3) << 4)) - 32));
                const float w3 = (float) ((int) sc[6] * ((int) ((ql[32] >> 4)  | (((qh >> 6) & 3) << 4)) - 32));
                bacc[h] += w0 * lo0 + w1 * lo1 + w2 * lo2 + w3 * lo3;
            }
        }
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            acc[h] += ds[h] * bacc[h];
        }
    }

#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        acc[h] = warp_reduce_sum(acc[h]);
    }

    if (lane == 0) {
        float p[DSV4_HC];
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const int ih = i + h * n_embd;
            const float xn = rs[h] * x[ih] * gamma[ih];
            p[h] = __fmul_rn(xn, 1.0f / (1.0f + expf(-acc[h])));
        }
        mixed[i] = scale * __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), p[2]), p[3]);
    }
}

template <int nt>
static void dsv4_hc_mix_launch_q8_0_q6_k(
        cudaStream_t stream, const float * x, const float * gamma, const block_q8_0 * w_down, const block_q8_0 * w_inject,
        const block_q6_K * w_up, float * lo, float * rs, float * mixed, float * inject, int n_embd, int r, int n_inject,
        int64_t sw_down, int64_t sw_inject, int64_t sw_up, float eps, float scale) {
    const int n_rows = r + n_inject;
    const ggml_cuda_kernel_launch_params down(dim3(n_rows),
            dim3(DSV4_HC_MIX_DOWN_WARPS*WARP_SIZE), 0, stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0<nt>, down,
            x, gamma, w_down, w_inject, lo, inject, rs, n_embd, r, sw_down, sw_inject, eps, scale);

    static_assert(16 % DSV4_HC_MIX_UP_WARPS == 0);
    const ggml_cuda_kernel_launch_params up(dim3(n_embd/DSV4_HC_MIX_UP_WARPS),
            dim3(DSV4_HC_MIX_UP_WARPS*WARP_SIZE), nt*r*sizeof(float), stream);
    ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k<nt>, up,
            x, gamma, rs, lo, w_up, mixed, n_embd, r, sw_up, scale);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Fast dp4a path for Q8_0 down + Q6_K/Q8_0 up dsv4_hc_mix (1 <= nt <= 8).
// Computes per-stream RMSNorm once into Q8_1, runs 2-row-per-CTA dp4a for w_down + w_inject,
// and runs cooperative-SMEM Q8_1 + dp4a vec_dot_q6_K for w_up (matching standard MMVQ precision).
template <bool need_sum>
static __global__ void dsv4_hc_mix_norm_q8_1_kernel(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        block_q8_1  * __restrict__ xn_q8,
        float       * __restrict__ rs,
        const int n_embd,
        const float eps,
        const dsv4_hc_mix_post_args hp,
        uint32_t * __restrict__ counters) {
    ggml_cuda_pdl_sync();

    // The Q8/Q6 MMA path has r == QK_K. Its next two launches need
    // one clean completion counter per group of 32 output channels.
    if constexpr (!need_sum) {
        if (counters && blockIdx.x == 0) {
            const int n_cnt = (n_embd + QK_K) / QK8_1;
            for (int c = threadIdx.x; c < n_cnt; c += blockDim.x) {
                counters[c] = 0;
            }
        }
    }

    const int b      = blockIdx.x;
    const int t      = b / DSV4_HC;
    const int h      = b % DSV4_HC;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int hc_dim = DSV4_HC * n_embd;
    const int nb_emb = n_embd / QK8_1;

    const float * xs = x + (int64_t) t * hc_dim + (int64_t) h * n_embd;
    const float * gs = gamma + (int64_t) h * n_embd;
    block_q8_1  * qo = xn_q8 + (int64_t) t * (hc_dim / QK8_1) + (int64_t) h * nb_emb;

    __shared__ float s_pv;
    if (hp.dst != nullptr) {
        if (tid == 0) {
            s_pv = dsv4_hc_mix_post_pv(hp, h, t);
        }
        __syncthreads();
    }
    const float pv = (hp.dst != nullptr) ? s_pv : 0.0f;
    const float * hp_x   = (hp.dst != nullptr) ? (hp.x   + (int64_t) t * n_embd) : nullptr;
    const float * hp_res = (hp.dst != nullptr) ? (hp.res + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;
    float       * hp_dst = (hp.dst != nullptr) ? (hp.dst + (int64_t) t * hc_dim + (int64_t) h * n_embd) : nullptr;

    float sq = 0.0f;
    if (n_embd == 2048 && nwarps == 16) {
        float xv[4], gv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int blk = warp + k * 16;
            const int idx = blk * QK8_1 + lane;
            float v;
            if (hp_dst != nullptr) {
                v = __fadd_rn(__fmul_rn(hp_x[idx], pv), hp_res[idx]);
                hp_dst[idx] = v;
            } else {
                v = xs[idx];
            }
            xv[k] = v;
            gv[k] = gs[idx];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[16];
        if (lane == 0) {
            s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 16) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int blk = warp + k * 16;
            const float val = (s * xv[k]) * gv[k];
            const float amax = warp_reduce_max(fabsf(val));
            const float sum_val = need_sum ? warp_reduce_sum(val) : 0.0f;
            const float d     = amax / 127.0f;
            const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
            qo[blk].qs[lane]  = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) {
                qo[blk].ds = make_half2(__float2half(d), __float2half(sum_val));
            }
        }
    } else if (n_embd == 2048) {
        float xv[8], gv[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int blk = warp + k * 8;
            const int idx = blk * QK8_1 + lane;
            float v;
            if (hp_dst != nullptr) {
                v = __fadd_rn(__fmul_rn(hp_x[idx], pv), hp_res[idx]);
                hp_dst[idx] = v;
            } else {
                v = xs[idx];
            }
            xv[k] = v;
            gv[k] = gs[idx];
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[16];
        if (lane == 0) {
            s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int blk = warp + k * 8;
            const float val = (s * xv[k]) * gv[k];
            const float amax = warp_reduce_max(fabsf(val));
            const float sum_val = need_sum ? warp_reduce_sum(val) : 0.0f;
            const float d     = amax / 127.0f;
            const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
            qo[blk].qs[lane]  = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) {
                qo[blk].ds = make_half2(__float2half(d), __float2half(sum_val));
            }
        }
    } else {
        for (int blk = warp; blk < nb_emb; blk += nwarps) {
            const int idx = blk * QK8_1 + lane;
            float v;
            if (hp_dst != nullptr) {
                v = __fadd_rn(__fmul_rn(hp_x[idx], pv), hp_res[idx]);
                hp_dst[idx] = v;
            } else {
                v = xs[idx];
            }
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[16];
        if (lane == 0) {
            s_sq[warp] = sq;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? s_sq[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                const float s = rsqrtf(v / (float) n_embd + eps);
                s_sq[0] = s;
                rs[t * DSV4_HC + h] = s;
            }
        }
        __syncthreads();
        const float s = s_sq[0];
        const float * x_pass2 = (hp_dst != nullptr) ? hp_dst : xs;
        for (int blk = warp; blk < nb_emb; blk += nwarps) {
            const int idx = blk * QK8_1 + lane;
            const float val = (s * x_pass2[idx]) * gs[idx];
            const float amax = warp_reduce_max(fabsf(val));
            const float sum_val = need_sum ? warp_reduce_sum(val) : 0.0f;
            const float d     = amax / 127.0f;
            const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
            qo[blk].qs[lane]  = (int8_t) __float2int_rn(val * inv_d);
            if (lane == 0) {
                qo[blk].ds = make_half2(__float2half(d), __float2half(sum_val));
            }
        }
    }
    ggml_cuda_pdl_lc();
}

template <int nt>
static __global__ void dsv4_hc_mix_down_q8_0_dp4a(
        const block_q8_1 * __restrict__ xn_q8,
        const block_q8_0 * __restrict__ w_down,
        const block_q8_0 * __restrict__ w_inject,
        float * __restrict__ lo,
        float * __restrict__ inject,
        const int n_embd,
        const int r,
        const int n_rows,
        const int64_t sw_down,
        const int64_t sw_inject,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g0    = tid >> 2;        // 0..31 blocks per step (128 threads = 4 warps)
    const int iqs   = (tid & 3) * 2;   // 0, 2, 4, 6 int32s within block_q8_0/q8_1
    const int row0  = blockIdx.x * 2;
    const int row1  = row0 + 1;
    const bool has1 = row1 < n_rows;
    const int n_blk = (DSV4_HC * n_embd) / QK8_0;

    const block_q8_0 * w0 = row0 < r ? (w_down + (int64_t) row0 * sw_down)
                                     : (w_inject + (int64_t) (row0 - r) * sw_inject);
    const block_q8_0 * w1 = has1 ? (row1 < r ? (w_down + (int64_t) row1 * sw_down)
                                             : (w_inject + (int64_t) (row1 - r) * sw_inject))
                                 : nullptr;

    float acc0[nt] = {};
    float acc1[nt] = {};
    for (int b = g0; b < n_blk; b += 32) {
        int u0[nt], u1[nt];
        float d8[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const block_q8_1 * bq8 = xn_q8 + (int64_t) t * n_blk + b;
            u0[t] = get_int_b4(bq8->qs, iqs + 0);
            u1[t] = get_int_b4(bq8->qs, iqs + 1);
            d8[t] = __low2float(bq8->ds);
        }
        {
            const block_q8_0 * blk = w0 + b;
            const int v0 = get_int_b2(blk->qs, iqs + 0);
            const int v1 = get_int_b2(blk->qs, iqs + 1);
            const float d0 = __half2float(blk->d);
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const int dp = ggml_cuda_dp4a(v0, u0[t], ggml_cuda_dp4a(v1, u1[t], 0));
                acc0[t] += (d0 * d8[t]) * (float) dp;
            }
        }
        if (has1) {
            const block_q8_0 * blk = w1 + b;
            const int v0 = get_int_b2(blk->qs, iqs + 0);
            const int v1 = get_int_b2(blk->qs, iqs + 1);
            const float d1 = __half2float(blk->d);
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const int dp = ggml_cuda_dp4a(v0, u0[t], ggml_cuda_dp4a(v1, u1[t], 0));
                acc1[t] += (d1 * d8[t]) * (float) dp;
            }
        }
    }

    __shared__ float s_acc[4][2][nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        acc0[t] = warp_reduce_sum(acc0[t]);
        if (has1) {
            acc1[t] = warp_reduce_sum(acc1[t]);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            s_acc[warp][0][t] = acc0[t];
            if (has1) {
                s_acc[warp][1][t] = acc1[t];
            }
        }
    }
    __syncthreads();

    if (tid < 2 * nt) {
        const int rloc = tid / nt;
        const int t    = tid % nt;
        const int row  = row0 + rloc;
        if (row < n_rows) {
            const float sum = s_acc[0][rloc][t] + s_acc[1][rloc][t]
                            + s_acc[2][rloc][t] + s_acc[3][rloc][t];
            if (row < r) {
                const float v = scale * sum;
                lo[t * r + row] = v / (1.0f + expf(-v));
            } else {
                inject[t * DSV4_HC + row - r] = sum;
            }
        }
    }
}

template <int nt>
static __global__ void dsv4_hc_mix_up_q6_k_dp4a(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const float * __restrict__ lo,
        const block_q6_K * __restrict__ w_up,
        float * __restrict__ mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // 0..3
    const int i        = blockIdx.x * 4 + warp;
    const int hc_dim   = DSV4_HC * n_embd;
    const int n_blk_r  = r / QK_K;
    const int n_blk_q8 = r / QK8_1;
    const int total_q8 = nt * n_blk_q8;

    extern __shared__ block_q8_1 lo_q8[];
    for (int tb = warp; tb < total_q8; tb += 4) {
        const float val = lo[(int64_t) tb * QK8_1 + lane];
        const float amax = warp_reduce_max(fabsf(val));
        const float d     = amax / 127.0f;
        const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
        lo_q8[tb].qs[lane] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) {
            lo_q8[tb].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int bq8_offset   = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift     = 2 * ((lane & 15) >> 3);
    const int qh_idx       = 8 * (lane >> 4) + (lane & 7);
    const int q8_word      = lane & 7;

    float sum[nt] = {};
#pragma unroll
    for (int h = 0; h < DSV4_HC; ++h) {
        const int ih = i + h * n_embd;
        const block_q6_K * w = w_up + (int64_t) ih * sw_up;
        float acc[nt] = {};
        for (int b = 0; b < n_blk_r; ++b) {
            const block_q6_K * blk = w + b;
            const int vl = get_int_b2(blk->ql, lane);
            const int vh = get_int_b2(blk->qh, qh_idx) >> vh_shift;
            const int vi0 = __vsub4(((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const float d   = __half2float(blk->d);
            const float ds0 = d * (float) blk->scales[scale_offset + 0];
            const float ds1 = d * (float) blk->scales[scale_offset + 4];
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const block_q8_1 * y0 = &lo_q8[t * n_blk_q8 + b * 8 + bq8_offset + 0];
                const block_q8_1 * y1 = &lo_q8[t * n_blk_q8 + b * 8 + bq8_offset + 2];
                const int u0 = get_int_b4(y0->qs, q8_word);
                const int u1 = get_int_b4(y1->qs, q8_word);
                acc[t] += (ds0 * __low2float(y0->ds)) * (float) ggml_cuda_dp4a(vi0, u0, 0)
                        + (ds1 * __low2float(y1->ds)) * (float) ggml_cuda_dp4a(vi1, u1, 0);
            }
        }
        const float gv = lane == 0 ? gamma[ih] : 0.0f;
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float g = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float xn = rs[t * DSV4_HC + h] * x[t * hc_dim + ih] * gv;
                const float p  = __fmul_rn(xn, 1.0f / (1.0f + expf(-g)));
                sum[t] = (h == 0) ? p : __fadd_rn(sum[t], p);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            mixed[t * n_embd + i] = scale * sum[t];
        }
    }
}

static __device__ __forceinline__ uint32_t dsv4_atom_add_acq_rel_gpu(uint32_t * p, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, val);
#endif
}

static __device__ __forceinline__ uint32_t dsv4_lds_u32_b2(const uint8_t * p) {
    const uint16_t * p16 = reinterpret_cast<const uint16_t *>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void dsv4_mma_m16n8k32_s8(
        int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]));
}
#endif

// Vectorized Q8_0 down+inject GEMV (T=1..8) using per-warp 16B staging into SMEM (n_embd == 2048, 8704 B/row).
// Grid: dim3(n_rows) = 260 CTAs (zero atomics for T=1; optional lo_q8 emit for T=2..8 feeding up_q6_k_mma_16col).
template <int nt>
__launch_bounds__(8 * WARP_SIZE, 4)
static __global__ void dsv4_hc_mix_down_q8_0_dp4a_v4(
        const block_q8_1 * __restrict__ xn_q8,
        const block_q8_0 * __restrict__ w_down,
        const block_q8_0 * __restrict__ w_inject,
        float * __restrict__ lo,
        block_q8_1 * __restrict__ lo_q8,
        uint32_t * __restrict__ down_cnt,
        float * __restrict__ inject,
        const int r,
        const int64_t sw_down,
        const int64_t sw_inject,
        const float scale) {
    constexpr int N_BLK   = (DSV4_HC * 2048) / QK8_0; // 256 blocks
    constexpr int U4_WARP = (32 * (int) sizeof(block_q8_0)) / 16; // 1088 / 16 = 68 uint4s per warp

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x;

    const bool is_down = (row < r);
    const block_q8_0 * w_row = is_down
        ? (w_down   + (int64_t) row * sw_down)
        : (w_inject + (int64_t) (row - r) * sw_inject);

    __shared__ __align__(16) uint4 s_w[8][U4_WARP];
    const uint4 * w4_w = reinterpret_cast<const uint4 *>(w_row) + warp * U4_WARP;
#ifdef CP_ASYNC_AVAILABLE
    const uint32_t smem_w = ggml_cuda_cvta_generic_to_shared(s_w[warp]);
    cp_async_cg_16<0>(smem_w + (uint32_t) lane * 16u, w4_w + lane);
    cp_async_cg_16<0>(smem_w + (uint32_t) (lane + 32) * 16u, w4_w + lane + 32);
    if (lane < U4_WARP - 64) {
        cp_async_cg_16<0>(smem_w + (uint32_t) (lane + 64) * 16u, w4_w + lane + 64);
    }
    cp_async_wait_all();
#else
    s_w[warp][lane]      = __ldg(w4_w + lane);
    s_w[warp][lane + 32] = __ldg(w4_w + lane + 32);
    if (lane < U4_WARP - 64) {
        s_w[warp][lane + 64] = __ldg(w4_w + lane + 64);
    }
#endif
    __syncwarp();

    const uint32_t * s4 = reinterpret_cast<const uint32_t *>(s_w[warp]);
    const int w_off = (lane * (int) sizeof(block_q8_0)) >> 2;
    const uint32_t u0 = s4[w_off + 0];
    const uint32_t u1 = s4[w_off + 1];
    const uint32_t u2 = s4[w_off + 2];
    const uint32_t u3 = s4[w_off + 3];
    const uint32_t u4 = s4[w_off + 4];
    const uint32_t u5 = s4[w_off + 5];
    const uint32_t u6 = s4[w_off + 6];
    const uint32_t u7 = s4[w_off + 7];
    const uint32_t u8 = s4[w_off + 8];
    float dw;
    int v[8];
    if ((lane & 1) == 0) {
        dw = __half2float(__ushort_as_half((uint16_t) (u0 & 0xFFFFu)));
        v[0] = (int) __byte_perm(u0, u1, 0x5432u);
        v[1] = (int) __byte_perm(u1, u2, 0x5432u);
        v[2] = (int) __byte_perm(u2, u3, 0x5432u);
        v[3] = (int) __byte_perm(u3, u4, 0x5432u);
        v[4] = (int) __byte_perm(u4, u5, 0x5432u);
        v[5] = (int) __byte_perm(u5, u6, 0x5432u);
        v[6] = (int) __byte_perm(u6, u7, 0x5432u);
        v[7] = (int) __byte_perm(u7, u8, 0x5432u);
    } else {
        dw = __half2float(__ushort_as_half((uint16_t) (u0 >> 16)));
        v[0] = (int) u1; v[1] = (int) u2; v[2] = (int) u3; v[3] = (int) u4;
        v[4] = (int) u5; v[5] = (int) u6; v[6] = (int) u7; v[7] = (int) u8;
    }

    __shared__ float s_acc[nt][8];
    __shared__ int s_is_last;
    if constexpr (nt == 4) {
        float a[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const block_q8_1 * xb = xn_q8 + (int64_t) t * N_BLK + tid;
            int dp = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dp = ggml_cuda_dp4a(v[j], get_int_b4(xb->qs, j), dp);
            }
            a[t] = (dw * __low2float(xb->ds)) * (float) dp;
        }
        const bool p0 = (lane & 1) != 0;
        const float v0 = (p0 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, p0 ? a[0] : a[1], 1);
        const float v1 = (p0 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, p0 ? a[2] : a[3], 1);
        const bool p1 = (lane & 2) != 0;
        float vr = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
        vr += __shfl_xor_sync(0xffffffffu, vr, 4);
        vr += __shfl_xor_sync(0xffffffffu, vr, 8);
        vr += __shfl_xor_sync(0xffffffffu, vr, 16);
        if (lane < 4) {
            s_acc[lane][warp] = vr;
        }
    } else if constexpr (nt == 8) {
        // Two 4-token packed butterflies keep register count <= 32 (zero spills at 4 CTAs/SM).
        const bool p0 = (lane & 1) != 0;
        const bool p1 = (lane & 2) != 0;
#pragma unroll
        for (int t0 = 0; t0 < 8; t0 += 4) {
            float a[4];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const block_q8_1 * xb = xn_q8 + (int64_t) (t0 + dt) * N_BLK + tid;
                int dp = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dp = ggml_cuda_dp4a(v[j], get_int_b4(xb->qs, j), dp);
                }
                a[dt] = (dw * __low2float(xb->ds)) * (float) dp;
            }
            const float v0 = (p0 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, p0 ? a[0] : a[1], 1);
            const float v1 = (p0 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, p0 ? a[2] : a[3], 1);
            float vr = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
            vr += __shfl_xor_sync(0xffffffffu, vr, 4);
            vr += __shfl_xor_sync(0xffffffffu, vr, 8);
            vr += __shfl_xor_sync(0xffffffffu, vr, 16);
            if (lane < 4) {
                s_acc[t0 + lane][warp] = vr;
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const block_q8_1 * xb = xn_q8 + (int64_t) t * N_BLK + tid;
            int dp = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dp = ggml_cuda_dp4a(v[j], get_int_b4(xb->qs, j), dp);
            }
            float acc = (dw * __low2float(xb->ds)) * (float) dp;
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                s_acc[t][warp] = acc;
            }
        }
    }
    __syncthreads();

    if (warp < nt) {
        float sum = lane < 8 ? s_acc[warp][lane] : 0.0f;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off, 8);
        }
        if (lane == 0) {
            if (is_down) {
                const float v_s = scale * sum;
                lo[warp * r + row] = v_s / (1.0f + expf(-v_s));
            } else {
                inject[warp * DSV4_HC + (row - r)] = sum;
            }
        }
    }

    if constexpr (nt >= 2) {
        if (lo_q8 != nullptr && is_down) {
            __syncthreads();
            const int tile32 = row >> 5; // 32 rows = 1 block_q8_1
            if (tid == 0) {
                s_is_last = (dsv4_atom_add_acq_rel_gpu(down_cnt + tile32, 1u) == 31u) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                const int n_blk_r = r >> 5;
                const int r32 = tile32 << 5;
                for (int t = warp; t < nt; t += 8) {
                    const float val   = __ldcg(lo + t * r + r32 + lane);
                    const float amax  = warp_reduce_max(fabsf(val));
                    const float dq    = amax / 127.0f;
                    const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
                    block_q8_1 * qb   = lo_q8 + t * n_blk_r + tile32;
                    qb->qs[lane] = (int8_t) __float2int_rn(val * inv);
                    if (lane == 0) {
                        qb->ds = make_half2(__float2half(dq), __float2half(0.0f));
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    down_cnt[tile32] = 0u;
                }
            }
        }
    }
}

// Vectorized Q6_K up GEMV + sigmoid-gated HC mix (T=1): 4 cols x 4 HC streams per CTA (512 CTAs = 6.24 CTAs/SM),
// coalesced 8B uint2 loads across all 4 streams.
template <int nt>
__launch_bounds__(4 * WARP_SIZE, 8)
static __global__ void dsv4_hc_mix_up_q6_k_dp4a_v4(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const float * __restrict__ lo,
        const block_q6_K * __restrict__ w_up,
        float * __restrict__ mixed,
        const int n_embd,
        const float scale) {
    constexpr int COLS_PER_CTA = 4;
    constexpr int U2_PER_H     = (COLS_PER_CTA * (int) sizeof(block_q6_K)) / 8; // 840 / 8 = 105

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y; // 0..3 -> HC stream h
    const int tid    = warp * WARP_SIZE + lane;
    const int i0     = blockIdx.x * COLS_PER_CTA;
    const int hc_dim = DSV4_HC * n_embd;

    __shared__ __align__(16) uint2 s_w[DSV4_HC][U2_PER_H];
    __shared__ block_q8_1 s_lo_q8[nt][8];
    __shared__ float s_p[nt][DSV4_HC][COLS_PER_CTA];

    // Issue all 4 HC streams' 8B coalesced weight loads immediately in parallel (105 threads < 128).
    uint2 r_w[DSV4_HC];
    if (tid < U2_PER_H) {
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            const uint2 * src2 = reinterpret_cast<const uint2 *>(w_up + (int64_t) (i0 + h * n_embd));
            r_w[h] = __ldg(src2 + tid);
        }
    }

    // Overlap lo[0..nt-1][0..255] -> q8_1 quantization and coalesced x/gamma/rs loads with DRAM latency.
    for (int tb = warp; tb < nt * 8; tb += 4) {
        const float val   = lo[(int64_t) tb * QK8_1 + lane];
        const float amax  = warp_reduce_max(fabsf(val));
        const float d     = amax / 127.0f;
        const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int t_idx   = tb >> 3;
        const int b_idx   = tb & 7;
        s_lo_q8[t_idx][b_idx].qs[lane] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) {
            s_lo_q8[t_idx][b_idx].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    const float g_hk = (lane < COLS_PER_CTA) ? gamma[warp * n_embd + i0 + lane] : 0.0f;
    float xn_hk[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const float rs_h = rs[t * DSV4_HC + warp];
        const float x_hk = (lane < COLS_PER_CTA) ? x[t * hc_dim + warp * n_embd + i0 + lane] : 0.0f;
        xn_hk[t] = rs_h * x_hk * g_hk;
    }

    if (tid < U2_PER_H) {
#pragma unroll
        for (int h = 0; h < DSV4_HC; ++h) {
            s_w[h][tid] = r_w[h];
        }
    }
    __syncthreads();

    const int bq8_offset   = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift     = 2 * ((lane & 15) >> 3);
    const int qh_idx       = 8 * (lane >> 4) + (lane & 7);
    const int q8_word      = lane & 7;

    const block_q6_K * s_blks = reinterpret_cast<const block_q6_K *>(s_w[warp]);
    float g_col[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        g_col[t] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < COLS_PER_CTA; ++k) {
        const block_q6_K * blk = s_blks + k;
        const int vl  = get_int_b2(blk->ql, lane);
        const int vh  = get_int_b2(blk->qh, qh_idx) >> vh_shift;
        const int vi0 = __vsub4(((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030), 0x20202020);
        const int vi1 = __vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
        const float d   = __half2float(blk->d);
        const float ds0 = d * (float) blk->scales[scale_offset + 0];
        const float ds1 = d * (float) blk->scales[scale_offset + 4];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const block_q8_1 * y0 = &s_lo_q8[t][bq8_offset + 0];
            const block_q8_1 * y1 = &s_lo_q8[t][bq8_offset + 2];
            const int u0 = get_int_b4(y0->qs, q8_word);
            const int u1 = get_int_b4(y1->qs, q8_word);
            float acc = (ds0 * __low2float(y0->ds)) * (float) ggml_cuda_dp4a(vi0, u0, 0)
                      + (ds1 * __low2float(y1->ds)) * (float) ggml_cuda_dp4a(vi1, u1, 0);
            acc = warp_reduce_sum(acc);
            if (lane == k) {
                g_col[t] = acc;
            }
        }
    }

    if (lane < COLS_PER_CTA) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            s_p[t][warp][lane] = __fmul_rn(xn_hk[t], 1.0f / (1.0f + expf(-g_col[t])));
        }
    }
    __syncthreads();

    if (warp == 0 && lane < COLS_PER_CTA) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_p[t][0][lane], s_p[t][1][lane]), s_p[t][2][lane]), s_p[t][3][lane]);
            mixed[t * n_embd + i0 + lane] = scale * sum;
        }
    }
}

// Vectorized multi-token Q6_K up GEMV + sigmoid-gated HC mix (T=2..8): 8 warps/CTA (2 warps per HC stream,
// 4 cols/warp = 8 cols/CTA -> 256 CTAs), zero weight SMEM staging, register-hoisted lo_q8, and 6-shuffle
// packed 4-token butterfly reduction + 4-lane parallel sigmoid for T=4.
template <int nt>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
__launch_bounds__(8 * WARP_SIZE, 4)
#else
__launch_bounds__(8 * WARP_SIZE, 6)
#endif
static __global__ void dsv4_hc_mix_up_q6_k_dp4a_v4_mt(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const float * __restrict__ lo,
        const block_q6_K * __restrict__ w_up,
        float * __restrict__ mixed,
        const int n_embd,
        const float scale) {
    constexpr int COLS_PER_CTA  = 8;
    constexpr int COLS_PER_WARP = 4;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y; // 0..7 -> h = warp >> 1, k_off = (warp & 1) * 4
    const int i0     = blockIdx.x * COLS_PER_CTA;
    const int hc_dim = DSV4_HC * n_embd;
    const int h_my   = warp >> 1;
    const int k_off  = (warp & 1) * COLS_PER_WARP;

    __shared__ block_q8_1 s_lo_q8[nt][8];
    __shared__ float s_p[nt][DSV4_HC][COLS_PER_CTA];

    // Quantize lo[0..nt-1][0..255] -> q8_1 across 8 warps (only nt blocks/warp).
    for (int tb = warp; tb < nt * 8; tb += 8) {
        const float val   = lo[(int64_t) tb * QK8_1 + lane];
        const float amax  = warp_reduce_max(fabsf(val));
        const float d     = amax / 127.0f;
        const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int t_idx   = tb >> 3;
        const int b_idx   = tb & 7;
        s_lo_q8[t_idx][b_idx].qs[lane] = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) {
            s_lo_q8[t_idx][b_idx].ds = make_half2(__float2half(d), __float2half(0.0f));
        }
    }
    __syncthreads();

    const int bq8_offset   = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift     = 2 * ((lane & 15) >> 3);
    const int qh_idx       = 8 * (lane >> 4) + (lane & 7);
    const int q8_word      = lane & 7;

    const block_q6_K * w_base = w_up + (int64_t) h_my * n_embd + i0 + k_off;

    if constexpr (nt == 8) {
        // Keep s_lo_q8 in SMEM (2.3 KB, 1-cycle broadcast) and stream tokens via 8-token packed butterfly
        // so register count stays <= 36 regs/thread (zero local-memory spills at 6 CTAs/SM!).
        const float rs_lane = (lane < 8) ? rs[lane * DSV4_HC + h_my] : 0.0f;
        const bool p0 = (lane & 1) != 0;
        const bool p1 = (lane & 2) != 0;
        const bool p2 = (lane & 4) != 0;
#pragma unroll
        for (int kk = 0; kk < COLS_PER_WARP; ++kk) {
            const block_q6_K * blk = w_base + kk;
            const int vl  = ((kk & 1) == 0) ? get_int_b4(blk->ql, lane) : get_int_b2(blk->ql, lane);
            const int vh  = (((kk & 1) == 0) ? get_int_b4(blk->qh, qh_idx) : get_int_b2(blk->qh, qh_idx)) >> vh_shift;
            const int vi0 = __vsub4(((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const float d   = __half2float(blk->d);
            const float ds0 = d * (float) blk->scales[scale_offset + 0];
            const float ds1 = d * (float) blk->scales[scale_offset + 4];
            float a[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const block_q8_1 * y0 = &s_lo_q8[t][bq8_offset + 0];
                const block_q8_1 * y1 = &s_lo_q8[t][bq8_offset + 2];
                a[t] = (ds0 * __low2float(y0->ds)) * (float) ggml_cuda_dp4a(vi0, get_int_b4(y0->qs, q8_word), 0)
                     + (ds1 * __low2float(y1->ds)) * (float) ggml_cuda_dp4a(vi1, get_int_b4(y1->qs, q8_word), 0);
            }
            const float v0 = (p0 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, p0 ? a[0] : a[1], 1);
            const float v1 = (p0 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, p0 ? a[2] : a[3], 1);
            const float v2 = (p0 ? a[5] : a[4]) + __shfl_xor_sync(0xffffffffu, p0 ? a[4] : a[5], 1);
            const float v3 = (p0 ? a[7] : a[6]) + __shfl_xor_sync(0xffffffffu, p0 ? a[6] : a[7], 1);
            const float w0 = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
            const float w1 = (p1 ? v3 : v2) + __shfl_xor_sync(0xffffffffu, p1 ? v2 : v3, 2);
            float vr = (p2 ? w1 : w0) + __shfl_xor_sync(0xffffffffu, p2 ? w0 : w1, 4);
            vr += __shfl_xor_sync(0xffffffffu, vr, 8);
            vr += __shfl_xor_sync(0xffffffffu, vr, 16);
            if (lane < 8) {
                const int col    = i0 + k_off + kk;
                const float g_hk = gamma[h_my * n_embd + col];
                const float x_hk = x[lane * hc_dim + h_my * n_embd + col];
                const float xn   = rs_lane * x_hk * g_hk;
                s_p[lane][h_my][k_off + kk] = __fmul_rn(xn, 1.0f / (1.0f + expf(-vr)));
            }
        }
    } else if constexpr (nt == 4) {
        int   u0[4], u1[4];
        float yd0[4], yd1[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const block_q8_1 * y0 = &s_lo_q8[t][bq8_offset + 0];
            const block_q8_1 * y1 = &s_lo_q8[t][bq8_offset + 2];
            u0[t]  = get_int_b4(y0->qs, q8_word);
            u1[t]  = get_int_b4(y1->qs, q8_word);
            yd0[t] = __low2float(y0->ds);
            yd1[t] = __low2float(y1->ds);
        }
        const float rs_lane = (lane < 4) ? rs[lane * DSV4_HC + h_my] : 0.0f;
        const bool p0 = (lane & 1) != 0;
        const bool p1 = (lane & 2) != 0;
#pragma unroll
        for (int kk = 0; kk < COLS_PER_WARP; ++kk) {
            const block_q6_K * blk = w_base + kk;
            const int vl  = ((kk & 1) == 0) ? get_int_b4(blk->ql, lane) : get_int_b2(blk->ql, lane);
            const int vh  = (((kk & 1) == 0) ? get_int_b4(blk->qh, qh_idx) : get_int_b2(blk->qh, qh_idx)) >> vh_shift;
            const int vi0 = __vsub4(((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const float d   = __half2float(blk->d);
            const float ds0 = d * (float) blk->scales[scale_offset + 0];
            const float ds1 = d * (float) blk->scales[scale_offset + 4];
            float a[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                a[t] = (ds0 * yd0[t]) * (float) ggml_cuda_dp4a(vi0, u0[t], 0)
                     + (ds1 * yd1[t]) * (float) ggml_cuda_dp4a(vi1, u1[t], 0);
            }
            const float v0 = (p0 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, p0 ? a[0] : a[1], 1);
            const float v1 = (p0 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, p0 ? a[2] : a[3], 1);
            float vr = (p1 ? v1 : v0) + __shfl_xor_sync(0xffffffffu, p1 ? v0 : v1, 2);
            vr += __shfl_xor_sync(0xffffffffu, vr, 4);
            vr += __shfl_xor_sync(0xffffffffu, vr, 8);
            vr += __shfl_xor_sync(0xffffffffu, vr, 16);
            if (lane < 4) {
                const int col    = i0 + k_off + kk;
                const float g_hk = gamma[h_my * n_embd + col];
                const float x_hk = x[lane * hc_dim + h_my * n_embd + col];
                const float xn   = rs_lane * x_hk * g_hk;
                s_p[lane][h_my][k_off + kk] = __fmul_rn(xn, 1.0f / (1.0f + expf(-vr)));
            }
        }
    } else {
        const float g_hk = (lane < COLS_PER_WARP) ? gamma[h_my * n_embd + i0 + k_off + lane] : 0.0f;
        float xn_hk[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float rs_h = rs[t * DSV4_HC + h_my];
            const float x_hk = (lane < COLS_PER_WARP) ? x[t * hc_dim + h_my * n_embd + i0 + k_off + lane] : 0.0f;
            xn_hk[t] = rs_h * x_hk * g_hk;
        }
        float g_col[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            g_col[t] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < COLS_PER_WARP; ++kk) {
            const block_q6_K * blk = w_base + kk;
            const int vl  = ((kk & 1) == 0) ? get_int_b4(blk->ql, lane) : get_int_b2(blk->ql, lane);
            const int vh  = (((kk & 1) == 0) ? get_int_b4(blk->qh, qh_idx) : get_int_b2(blk->qh, qh_idx)) >> vh_shift;
            const int vi0 = __vsub4(((vl >> 0) & 0x0F0F0F0F) | (((vh >> 0) << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsub4(((vl >> 4) & 0x0F0F0F0F) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const float d   = __half2float(blk->d);
            const float ds0 = d * (float) blk->scales[scale_offset + 0];
            const float ds1 = d * (float) blk->scales[scale_offset + 4];
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const block_q8_1 * y0 = &s_lo_q8[t][bq8_offset + 0];
                const block_q8_1 * y1 = &s_lo_q8[t][bq8_offset + 2];
                float acc = (ds0 * __low2float(y0->ds)) * (float) ggml_cuda_dp4a(vi0, get_int_b4(y0->qs, q8_word), 0)
                          + (ds1 * __low2float(y1->ds)) * (float) ggml_cuda_dp4a(vi1, get_int_b4(y1->qs, q8_word), 0);
                acc = warp_reduce_sum(acc);
                if (lane == kk) {
                    g_col[t] = acc;
                }
            }
        }
        if (lane < COLS_PER_WARP) {
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                s_p[t][h_my][k_off + lane] = __fmul_rn(xn_hk[t], 1.0f / (1.0f + expf(-g_col[t])));
            }
        }
    }
    __syncthreads();

    if (warp < nt && lane < COLS_PER_CTA) {
        const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_p[warp][0][lane], s_p[warp][1][lane]), s_p[warp][2][lane]), s_p[warp][3][lane]);
        mixed[warp * n_embd + i0 + lane] = scale * sum;
    }
}

// INT8 Tensor Core (mma.m16n8k32.s8) 16-col/CTA Q6_K up GEMV + sigmoid-gated HC mix + fused mixed_q8 emit (T=2..8).
// Grid: dim3(n_embd/16) = 128 CTAs (1.00 CTA/SM on 128-SM GPUs) x 128 threads (4 warps = 1 warp per HC stream).
// Reads pre-quantized lo_q8 directly from L1 via __ldg (zero lo quantization inside UP, zero pre-compute CTA barrier).
template <int nt>
__launch_bounds__(4 * WARP_SIZE, 4)
static __global__ void dsv4_hc_mix_up_q6_k_mma_16col(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const block_q8_1 * __restrict__ lo_q8,
        const block_q6_K * __restrict__ w_up,
        float * __restrict__ mixed,
        block_q8_1 * __restrict__ mixed_q8,
        uint32_t * __restrict__ counter,
        const int n_embd,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int U4_GRP16 = (16 * (int) sizeof(block_q6_K)) / 16; // 3360 / 16 = 210 uint4s per HC stream
    union Smem {
        uint4 raw[DSV4_HC][U4_GRP16]; // 13,440 B
        float acc[DSV4_HC][nt][17];   // <= 2,176 B
    };
    __shared__ __align__(16) Smem sm;
    __shared__ int s_is_last;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;    // 0..3 -> HC stream h
    const int lane   = tid & 31;
    const int rg     = lane >> 2;   // 0..7
    const int tl     = lane & 3;    // 0..3
    const int bx     = blockIdx.x;  // 0..n_embd/16 - 1
    const int d0     = bx * 16;
    const int hc_dim = DSV4_HC * n_embd;

    // Each warp stages its own HC stream's 16 block_q6_K rows (3360 B = 210 uint4s) via cp.async with zero CTA barrier.
    const uint4 * src_w4 = reinterpret_cast<const uint4 *>(w_up + (int64_t) warp * n_embd + d0);
#ifdef CP_ASYNC_AVAILABLE
    const uint32_t smem_w = ggml_cuda_cvta_generic_to_shared(sm.raw[warp]);
#pragma unroll
    for (int o = lane; o < U4_GRP16; o += 32) {
        cp_async_cg_16<0>(smem_w + (uint32_t) o * 16u, src_w4 + o);
    }
    cp_async_wait_all();
#else
#pragma unroll
    for (int o = lane; o < U4_GRP16; o += 32) {
        sm.raw[warp][o] = __ldg(src_w4 + o);
    }
#endif
    __syncwarp();

    const uint8_t * pa = reinterpret_cast<const uint8_t *>(sm.raw[warp]) + rg * (int) sizeof(block_q6_K);
    const uint8_t * pb = pa + 8 * (int) sizeof(block_q6_K);
    const float d_a = __half2float(*reinterpret_cast<const half *>(pa + 208));
    const float d_b = __half2float(*reinterpret_cast<const half *>(pb + 208));

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto run_sub = [&](int sb, uint32_t wa0, uint32_t wb0, uint32_t wa1, uint32_t wb1,
                       uint32_t bx0, uint32_t bx1, float xd0, float xd1) {
        const float dsa0 = d_a * (float) reinterpret_cast<const int8_t *>(pa + 192)[2 * sb];
        const float dsb0 = d_b * (float) reinterpret_cast<const int8_t *>(pb + 192)[2 * sb];
        const float dsa1 = d_a * (float) reinterpret_cast<const int8_t *>(pa + 192)[2 * sb + 1];
        const float dsb1 = d_b * (float) reinterpret_cast<const int8_t *>(pb + 192)[2 * sb + 1];
        {
            const uint32_t a_op[4] = { wa0, wb0, 0u, 0u };
            int32_t d_int[4] = { 0, 0, 0, 0 };
            dsv4_mma_m16n8k32_s8(d_int, a_op, bx0, 0u);
            acc[0] = fmaf(dsa0 * xd0, (float) d_int[0], acc[0]);
            acc[1] = fmaf(dsa0 * xd1, (float) d_int[1], acc[1]);
            acc[2] = fmaf(dsb0 * xd0, (float) d_int[2], acc[2]);
            acc[3] = fmaf(dsb0 * xd1, (float) d_int[3], acc[3]);
        }
        {
            const uint32_t a_op[4] = { wa1, wb1, 0u, 0u };
            int32_t d_int[4] = { 0, 0, 0, 0 };
            dsv4_mma_m16n8k32_s8(d_int, a_op, bx1, 0u);
            acc[0] = fmaf(dsa1 * xd0, (float) d_int[0], acc[0]);
            acc[1] = fmaf(dsa1 * xd1, (float) d_int[1], acc[1]);
            acc[2] = fmaf(dsb1 * xd0, (float) d_int[2], acc[2]);
            acc[3] = fmaf(dsb1 * xd1, (float) d_int[3], acc[3]);
        }
    };

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t qha0 = dsv4_lds_u32_b2(pa + 128 + half * 32 + tl * 4);
        const uint32_t qha1 = dsv4_lds_u32_b2(pa + 128 + half * 32 + 16 + tl * 4);
        const uint32_t qhb0 = dsv4_lds_u32_b2(pb + 128 + half * 32 + tl * 4);
        const uint32_t qhb1 = dsv4_lds_u32_b2(pb + 128 + half * 32 + 16 + tl * 4);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int sb0 = half * 4 + q;
            const int sb1 = sb0 + 2;
            const float xd0_0 = (2 * tl     < nt) ? __low2float(__ldg(&lo_q8[(2 * tl)     * 8 + sb0].ds)) : 0.0f;
            const float xd1_0 = (2 * tl + 1 < nt) ? __low2float(__ldg(&lo_q8[(2 * tl + 1) * 8 + sb0].ds)) : 0.0f;
            const float xd0_1 = (2 * tl     < nt) ? __low2float(__ldg(&lo_q8[(2 * tl)     * 8 + sb1].ds)) : 0.0f;
            const float xd1_1 = (2 * tl + 1 < nt) ? __low2float(__ldg(&lo_q8[(2 * tl + 1) * 8 + sb1].ds)) : 0.0f;
            const uint32_t xb0_0 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(lo_q8[rg * 8 + sb0].qs) + tl)     : 0u;
            const uint32_t xb0_1 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(lo_q8[rg * 8 + sb0].qs) + 4 + tl) : 0u;
            const uint32_t xb1_0 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(lo_q8[rg * 8 + sb1].qs) + tl)     : 0u;
            const uint32_t xb1_1 = (rg < nt) ? (uint32_t) __ldg(reinterpret_cast<const int *>(lo_q8[rg * 8 + sb1].qs) + 4 + tl) : 0u;
            const uint32_t qla0 = dsv4_lds_u32_b2(pa + half * 64 + q * 32 + tl * 4);
            const uint32_t qla1 = dsv4_lds_u32_b2(pa + half * 64 + q * 32 + 16 + tl * 4);
            const uint32_t qlb0 = dsv4_lds_u32_b2(pb + half * 64 + q * 32 + tl * 4);
            const uint32_t qlb1 = dsv4_lds_u32_b2(pb + half * 64 + q * 32 + 16 + tl * 4);
            const int sh_lo = (q == 0) ? 4 : 2;
            run_sub(sb0,
                    (uint32_t) __vsub4((qla0 & 0x0F0F0F0Fu) | ((qha0 << sh_lo) & 0x30303030u), 0x20202020u),
                    (uint32_t) __vsub4((qlb0 & 0x0F0F0F0Fu) | ((qhb0 << sh_lo) & 0x30303030u), 0x20202020u),
                    (uint32_t) __vsub4((qla1 & 0x0F0F0F0Fu) | ((qha1 << sh_lo) & 0x30303030u), 0x20202020u),
                    (uint32_t) __vsub4((qlb1 & 0x0F0F0F0Fu) | ((qhb1 << sh_lo) & 0x30303030u), 0x20202020u),
                    xb0_0, xb0_1, xd0_0, xd1_0);
            const uint32_t ha_hi0 = ((q == 0) ? qha0 : (qha0 >> 2)) & 0x30303030u;
            const uint32_t hb_hi0 = ((q == 0) ? qhb0 : (qhb0 >> 2)) & 0x30303030u;
            const uint32_t ha_hi1 = ((q == 0) ? qha1 : (qha1 >> 2)) & 0x30303030u;
            const uint32_t hb_hi1 = ((q == 0) ? qhb1 : (qhb1 >> 2)) & 0x30303030u;
            run_sub(sb1,
                    (uint32_t) __vsub4(((qla0 >> 4) & 0x0F0F0F0Fu) | ha_hi0, 0x20202020u),
                    (uint32_t) __vsub4(((qlb0 >> 4) & 0x0F0F0F0Fu) | hb_hi0, 0x20202020u),
                    (uint32_t) __vsub4(((qla1 >> 4) & 0x0F0F0F0Fu) | ha_hi1, 0x20202020u),
                    (uint32_t) __vsub4(((qlb1 >> 4) & 0x0F0F0F0Fu) | hb_hi1, 0x20202020u),
                    xb1_0, xb1_1, xd0_1, xd1_1);
        }
    }

    __syncthreads();
    const int m0 = 2 * tl;
    const int m1 = 2 * tl + 1;
    const int64_t g_base = (int64_t) warp * n_embd + d0;
    const float g0 = __ldg(gamma + g_base + rg);
    const float g1 = __ldg(gamma + g_base + rg + 8);
    if (m0 < nt) {
        const float rsm0 = __ldg(rs + m0 * DSV4_HC + warp);
        const int64_t xb = (int64_t) m0 * hc_dim + g_base;
        sm.acc[warp][m0][rg]     = __fmul_rn(rsm0 * __ldg(x + xb + rg)     * g0, 1.0f / (1.0f + expf(-acc[0])));
        sm.acc[warp][m0][rg + 8] = __fmul_rn(rsm0 * __ldg(x + xb + rg + 8) * g1, 1.0f / (1.0f + expf(-acc[2])));
    }
    if (m1 < nt) {
        const float rsm1 = __ldg(rs + m1 * DSV4_HC + warp);
        const int64_t xb = (int64_t) m1 * hc_dim + g_base;
        sm.acc[warp][m1][rg]     = __fmul_rn(rsm1 * __ldg(x + xb + rg)     * g0, 1.0f / (1.0f + expf(-acc[1])));
        sm.acc[warp][m1][rg + 8] = __fmul_rn(rsm1 * __ldg(x + xb + rg + 8) * g1, 1.0f / (1.0f + expf(-acc[3])));
    }
    __syncthreads();

    const int pm = tid >> 4; // 0..7
    const int pr = tid & 15; // 0..15
    if (pm < nt) {
        const float sum = __fadd_rn(__fadd_rn(__fadd_rn(sm.acc[0][pm][pr], sm.acc[1][pm][pr]), sm.acc[2][pm][pr]), sm.acc[3][pm][pr]);
        mixed[(int64_t) pm * n_embd + d0 + pr] = scale * sum;
    }

    if (mixed_q8 != nullptr) {
        __syncthreads();
        const int tile32 = bx >> 1; // 2 CTAs x 16 cols = 32 cols = 1 block_q8_1
        if (tid == 0) {
            s_is_last = (dsv4_atom_add_acq_rel_gpu(&counter[tile32], 1u) == 1u) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const int n_blk_row = n_embd >> 5;
            const int r32 = tile32 << 5;
            for (int t = warp; t < nt; t += 4) {
                const float val   = __ldcg(mixed + (int64_t) t * n_embd + r32 + lane);
                const float amax  = warp_reduce_max(fabsf(val));
                const float dq    = amax / 127.0f;
                const float inv   = amax > 0.0f ? 127.0f / amax : 0.0f;
                block_q8_1 * qb   = mixed_q8 + (int64_t) t * n_blk_row + tile32;
                const int8_t q    = (int8_t) __float2int_rn(val * inv);
                const float sum_v = dq * warp_reduce_sum<32>(int(q));
                qb->qs[lane] = q;
                if (lane == 0) {
                    qb->ds = make_half2(__float2half(dq), __float2half(sum_v));
                }
            }
            __syncthreads();
            if (tid == 0) {
                counter[tile32] = 0u;
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, gamma, rs, lo_q8, w_up, mixed, mixed_q8, counter, n_embd, scale);
    NO_DEVICE_CODE;
#endif
}

template <int nt>
static void dsv4_hc_mix_launch_q8_0_q6_k_dp4a(
        ggml_backend_cuda_context & ctx,
        cudaStream_t stream, const float * x, const float * gamma, const block_q8_0 * w_down, const block_q8_0 * w_inject,
        const block_q6_K * w_up, block_q8_1 * xn_q8, float * lo, float * rs, float * mixed, float * inject,
        int n_embd, int r, int n_inject, int64_t sw_down, int64_t sw_inject, int64_t sw_up, float eps, float scale,
        const dsv4_hc_mix_post_args hp = {}) {
    const int n_rows = r + n_inject;
    const int norm_threads = (n_embd == 2048) ? 512 : 256;
    const ggml_cuda_kernel_launch_params p_norm(dim3(DSV4_HC * nt), dim3(norm_threads), 0, stream);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool down_v4_ok = (nt <= 8) && (n_embd == 2048) && (r == QK_K) &&
        (sw_down == (DSV4_HC * 2048) / QK8_0) &&
        (((uintptr_t) w_down & 15) == 0) &&
        (w_inject == nullptr || (sw_inject == (DSV4_HC * 2048) / QK8_0 && ((uintptr_t) w_inject & 15) == 0));

    static const bool hc_up_q8_en = [] {
        const char * e = std::getenv("GGML_CUDA_HC_UP_Q8");
        return e == nullptr || std::atoi(e) != 0;
    }();
    static const bool hc_mma_en = [] {
        const char * e = std::getenv("GGML_CUDA_HC_MMA");
        return e == nullptr || std::atoi(e) != 0;
    }();

    const bool use_up_mma = (nt >= 2) && hc_mma_en && ampere_mma_available(cc) && down_v4_ok &&
        (sw_up == 1) && ((n_embd % 32) == 0) && (((uintptr_t) w_up & 15) == 0);

    ggml_cuda_pool_alloc<block_q8_1> lo_q8;
    // Counters must not alias another context's in-flight kernels on the same device.
    ggml_cuda_pool_alloc<uint32_t> counters;
    if (use_up_mma) {
        lo_q8.alloc(ctx.pool(), (size_t) nt * (size_t) (r / QK8_1));
        const size_t count = (n_embd + r) / QK8_1;
        counters.alloc(ctx.pool(), count);
    }
    ggml_cuda_kernel_launch(dsv4_hc_mix_norm_q8_1_kernel<false>, p_norm,
            x, gamma, xn_q8, rs, n_embd, eps, hp, counters.get());

    if (down_v4_ok) {
        const ggml_cuda_kernel_launch_params p_down(dim3(n_rows), dim3(8 * WARP_SIZE), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0_dp4a_v4<nt>, p_down,
                xn_q8, w_down, w_inject, lo,
                use_up_mma ? lo_q8.get() : nullptr,
                use_up_mma ? counters.get() + n_embd / QK8_1 : nullptr,
                inject, r, sw_down, sw_inject, scale);
    } else {
        const ggml_cuda_kernel_launch_params p_down(dim3((n_rows + 1) / 2), dim3(4 * WARP_SIZE), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0_dp4a<nt>, p_down,
                xn_q8, w_down, w_inject, lo, inject, n_embd, r, n_rows, sw_down, sw_inject, scale);
    }

    if (use_up_mma) {
        block_q8_1 * mixed_q8 = nullptr;
        const size_t q8_bytes = (size_t) nt * (size_t) (n_embd / QK8_1) * sizeof(block_q8_1);
        if (hc_up_q8_en && (n_embd % MATRIX_ROW_PADDING) == 0 && ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
            mixed_q8 = reinterpret_cast<block_q8_1 *>(
                ggml_cuda_q8_cache_claim_raw(ctx, mixed, (size_t) nt * (size_t) n_embd * sizeof(float),
                    GGML_TYPE_Q8_0, q8_bytes, (int64_t) n_embd));
        }
        const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 16), dim3(4 * WARP_SIZE), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k_mma_16col<nt>, p_up,
                x, gamma, rs, lo_q8.get(), w_up, mixed, mixed_q8, mixed_q8 ? counters.get() : nullptr, n_embd, scale);
    } else if ((nt <= 8) && (r == QK_K) && (sw_up == 1) &&
            ((nt == 1 ? (n_embd % 4) : (n_embd % 8)) == 0) && (((uintptr_t) w_up & 7) == 0)) {
        if constexpr (nt == 1) {
            const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 4), dim3(WARP_SIZE, 4), 0, stream);
            ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k_dp4a_v4<1>, p_up,
                    x, gamma, rs, lo, w_up, mixed, n_embd, scale);
        } else {
            const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 8), dim3(WARP_SIZE, 8), 0, stream);
            ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k_dp4a_v4_mt<nt>, p_up,
                    x, gamma, rs, lo, w_up, mixed, n_embd, scale);
        }
    } else {
        const size_t smem_up = (size_t) nt * (r / QK8_1) * sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 4), dim3(WARP_SIZE, 4), smem_up, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k_dp4a<nt>, p_up,
                x, gamma, rs, lo, w_up, mixed, n_embd, r, sw_up, scale);
    }
}

// Fast dp4a T=1 path for Q5_K down + Q5_K up dsv4_hc_mix (e.g., Qwen4 MTP blk.40).
static __global__ void dsv4_hc_mix_down_q5_k_dp4a_t1(
        const block_q8_1 * __restrict__ xn_q8,
        const block_q5_K * __restrict__ w_down,
        const block_q5_K * __restrict__ w_inject,
        float * __restrict__ lo,
        float * __restrict__ inject,
        const int n_embd,
        const int r,
        const int n_rows,
        const int64_t sw_down,
        const int64_t sw_inject,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g0    = tid >> 4;       // 0..7 super-blocks per step (128 threads = 4 warps, 16 threads/block)
    const int iqs   = (tid & 15) * 2; // 0, 2, ..., 30
    const int row0  = blockIdx.x * 2;
    const int row1  = row0 + 1;
    const bool has1 = row1 < n_rows;
    const int n_blk = (DSV4_HC * n_embd) / QK_K;

    const block_q5_K * w0 = row0 < r ? (w_down + (int64_t) row0 * sw_down)
                                     : (w_inject + (int64_t) (row0 - r) * sw_inject);
    const block_q5_K * w1 = has1 ? (row1 < r ? (w_down + (int64_t) row1 * sw_down)
                                             : (w_inject + (int64_t) (row1 - r) * sw_inject))
                                 : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = g0; b < n_blk; b += 8) {
        const block_q8_1 * bq8 = xn_q8 + b * (QK_K / QK8_1);
        acc0 += vec_dot_q5_K_q8_1(w0, bq8, b, iqs);
        if (has1) {
            acc1 += vec_dot_q5_K_q8_1(w1, bq8, b, iqs);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (has1) {
        acc1 = warp_reduce_sum(acc1);
    }
    __shared__ float s_acc[4][2];
    if (lane == 0) {
        s_acc[warp][0] = acc0;
        if (has1) {
            s_acc[warp][1] = acc1;
        }
    }
    __syncthreads();

    if (tid < 2) {
        const int row = row0 + tid;
        if (row < n_rows) {
            const float sum = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
            if (row < r) {
                const float v = scale * sum;
                lo[row] = v / (1.0f + expf(-v));
            } else {
                inject[row - r] = sum;
            }
        }
    }
}

static __global__ void dsv4_hc_mix_up_q5_k_dp4a_t1(
        const float * __restrict__ x,
        const float * __restrict__ gamma,
        const float * __restrict__ rs,
        const float * __restrict__ lo,
        const block_q5_K * __restrict__ w_up,
        float * __restrict__ mixed,
        const int n_embd,
        const int r,
        const int64_t sw_up,
        const float scale) {
    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int lane     = threadIdx.x;
    const int warp     = threadIdx.y; // 0..3
    const int i        = blockIdx.x * 4 + warp;
    const int n_blk_r  = r / QK_K;
    const int n_blk_q8 = r / QK8_1;

    extern __shared__ block_q8_1 lo_q8[];
    for (int tb = warp; tb < n_blk_q8; tb += 4) {
        const float val     = lo[(int64_t) tb * QK8_1 + lane];
        const float amax    = warp_reduce_max(fabsf(val));
        const float sum_val = warp_reduce_sum(val);
        const float d       = amax / 127.0f;
        const float inv_d   = amax > 0.0f ? 127.0f / amax : 0.0f;
        lo_q8[tb].qs[lane]  = (int8_t) __float2int_rn(val * inv_d);
        if (lane == 0) {
            lo_q8[tb].ds = make_half2(__float2half(d), __float2half(sum_val));
        }
    }
    __syncthreads();

    // 16 threads per block_q5_K: lanes 0..15 process even streams, lanes 16..31 process odd streams.
    const int half_w = lane >> 4;
    const int iqs    = (lane & 15) * 2;
    float p_vals[DSV4_HC];
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int h  = pair * 2 + half_w;
        const int ih = i + h * n_embd;
        const block_q5_K * w = w_up + (int64_t) ih * sw_up;
        float g = 0.0f;
        for (int b = 0; b < n_blk_r; ++b) {
            g += vec_dot_q5_K_q8_1(w, lo_q8 + b * (QK_K / QK8_1), b, iqs);
        }
        g += __shfl_xor_sync(0xffffffff, g, 8, 16);
        g += __shfl_xor_sync(0xffffffff, g, 4, 16);
        g += __shfl_xor_sync(0xffffffff, g, 2, 16);
        g += __shfl_xor_sync(0xffffffff, g, 1, 16);
        float p_loc = 0.0f;
        if ((lane & 15) == 0) {
            const float xn = rs[h] * x[ih] * gamma[ih];
            p_loc = __fmul_rn(xn, 1.0f / (1.0f + expf(-g)));
        }
        const float p_hi = __shfl_sync(0xffffffff, p_loc, 16, 32);
        if (lane == 0) {
            p_vals[pair * 2 + 0] = p_loc;
            p_vals[pair * 2 + 1] = p_hi;
        }
    }

    if (lane == 0) {
        mixed[i] = scale * __fadd_rn(__fadd_rn(__fadd_rn(p_vals[0], p_vals[1]), p_vals[2]), p_vals[3]);
    }
}
#endif

bool ggml_cuda_dsv4_hc_mix_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * w_down = op->src[2];
    const int64_t n_embd = x->ne[0];
    const int64_t r      = w_down->ne[1];
    if (x->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32 ||
            x->ne[1] != DSV4_HC || x->ne[2] > DSV4_HC_MIX_MAX_TOKENS) {
        return false;
    }
    if (w_down->type == GGML_TYPE_BF16) {
        if (n_embd % 16 != 0 || r % 8 != 0) {
            return false;
        }
        if (x->ne[2] > 8 && (n_embd % 64 != 0 || r % 64 != 0 || r < 64 || r > 256)) {
            return false;
        }
        for (int i = 2; i <= 4; ++i) {
            const ggml_tensor * w = op->src[i];
            if (w && (w->type != GGML_TYPE_BF16 || w->nb[1] % 16 != 0)) {
                return false;
            }
        }
        return true;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    if (w_down->type == GGML_TYPE_F8_E4M3) {
        if (n_embd % 64 != 0 || r % 64 != 0 || r < 64 || r > 256) {
            return false;
        }
        for (int i = 2; i <= 4; ++i) {
            const ggml_tensor * w = op->src[i];
            if (w && (w->type != GGML_TYPE_F8_E4M3 || w->nb[1] % 16 != 0)) {
                return false;
            }
        }
        const ggml_tensor * s_down = op->src[5];
        const ggml_tensor * s_up   = op->src[6];
        const ggml_tensor * s_inj  = op->src[7];
        if (!s_down || s_down->type != GGML_TYPE_F32 || s_down->ne[0] != r || !ggml_is_contiguous(s_down) ||
                !s_up || s_up->type != GGML_TYPE_F32 || s_up->ne[0] != DSV4_HC * n_embd || !ggml_is_contiguous(s_up)) {
            return false;
        }
        if (op->src[4] && (!s_inj || s_inj->type != GGML_TYPE_F32 || s_inj->ne[0] != DSV4_HC || !ggml_is_contiguous(s_inj))) {
            return false;
        }
        return true;
    }
#endif
    if (w_down->type == GGML_TYPE_Q8_0) {
        if (x->ne[2] > 8) {
            return false;
        }
        // Bound rank so dsv4_hc_mix_up_q8_0 / q6_k dynamic SMEM (nt * r * 4B <= 32 KiB) stays within default SMEM limits.
        if (n_embd % 64 != 0 || r % QK8_0 != 0 || r > 1024) {
            return false;
        }
        const ggml_tensor * w_up     = op->src[3];
        const ggml_tensor * w_inject = op->src[4];
        if (w_down->nb[0] != sizeof(block_q8_0) || w_down->nb[1] % sizeof(block_q8_0) != 0) {
            return false;
        }
        if (w_inject && (w_inject->type != GGML_TYPE_Q8_0 || w_inject->nb[0] != sizeof(block_q8_0) || w_inject->nb[1] % sizeof(block_q8_0) != 0)) {
            return false;
        }
        if (w_up->type == GGML_TYPE_Q8_0) {
            return w_up->nb[0] == sizeof(block_q8_0) && w_up->nb[1] % sizeof(block_q8_0) == 0;
        }
        if (w_up->type == GGML_TYPE_Q6_K) {
            return (r % QK_K == 0) && w_up->nb[0] == sizeof(block_q6_K) && w_up->nb[1] % sizeof(block_q6_K) == 0;
        }
        return false;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (w_down->type == GGML_TYPE_Q5_K) {
        if (x->ne[2] != 1 || n_embd % 64 != 0 || r % QK_K != 0 || r > 1024 ||
                !ggml_is_contiguous(x) || !ggml_is_contiguous(op->src[1])) {
            return false;
        }
        for (int i = 2; i <= 4; ++i) {
            const ggml_tensor * w = op->src[i];
            if (w && (w->type != GGML_TYPE_Q5_K || w->nb[0] != sizeof(block_q5_K) || w->nb[1] % sizeof(block_q5_K) != 0 ||
                      ((uintptr_t) w->data & 3) != 0)) {
                return false;
            }
        }
        return true;
    }
#endif
    return false;
}

void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * hc_post) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * w_norm   = dst->src[1];
    const ggml_tensor * w_down   = dst->src[2];
    const ggml_tensor * w_up     = dst->src[3];
    const ggml_tensor * w_inject = dst->src[4];

    const int n_embd = x->ne[0];
    const int hc     = x->ne[1];
    const int nt     = x->ne[2];
    const int r      = w_down->ne[1];

    const float eps   = ggml_get_op_params_f32(dst, 0);
    const float scale = ggml_get_op_params_f32(dst, 1);

    cudaStream_t stream = ctx.stream();
    float * mixed  = (float *) dst->data;
    float * inject = mixed + (int64_t) n_embd*nt;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    dsv4_hc_mix_post_args hp = {};
    if (hc_post != nullptr) {
        hp.x            = (const float *) hc_post->src[0]->data;
        hp.res          = (const float *) hc_post->src[1]->data;
        hp.inj          = (const float *) hc_post->src[2]->data;
        hp.dst          = (float *) hc_post->data;
        hp.sp0          = (int64_t) (hc_post->src[2]->nb[0] / sizeof(float));
        hp.sp1          = (int64_t) (hc_post->src[2]->nb[1] / sizeof(float));
        hp.from_inject  = ggml_get_op_params_i32(hc_post, 0) != 0 ? 1 : 0;
        hp.inject_scale = ggml_get_op_params_f32(hc_post, 1);
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int hc_dim = hc * n_embd;
    const bool down_ks16 = (cc >= GGML_CUDA_CC_BLACKWELL && (hc_dim % (16 * 128)) == 0);
    const bool down_nw8  = !down_ks16 && (hc_dim % (8 * 256) == 0);
    const int  ks_count  = down_ks16 ? 16 : ((hc_dim % (8 * 256) == 0) ? 8 : 0);
    auto hc_ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
        const uintptr_t a_lo = (uintptr_t) a->data;
        const uintptr_t a_hi = a_lo + ggml_nbytes(a);
        const uintptr_t b_lo = (uintptr_t) b->data;
        const uintptr_t b_hi = b_lo + ggml_nbytes(b);
        return a_lo < b_hi && b_lo < a_hi;
    };
    auto hc_is_immutable = [](const ggml_tensor * t) -> bool {
        if (t == nullptr) {
            return false;
        }
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        return t->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
               t->op == GGML_OP_NONE;
    };
#if CUDART_VERSION >= 12080
    if (w_down->type == GGML_TYPE_F8_E4M3 && nt >= 1 && nt <= DSV4_HC_MIX_MAX_TOKENS && ampere_mma_available(cc) && hc == DSV4_HC && ks_count > 0 &&
            (n_embd % 64) == 0 && (r % 64) == 0 && r >= 64 && r <= 256 &&
            dst->src[5] != nullptr && dst->src[6] != nullptr && (!w_inject || dst->src[7] != nullptr) &&
            ggml_is_contiguous(x) && ggml_is_contiguous(w_norm) &&
            !hc_ranges_overlap(dst, x) && !hc_ranges_overlap(dst, w_norm) &&
            ((uintptr_t) x->data & 15) == 0 && ((uintptr_t) w_norm->data & 15) == 0 &&
            ((uintptr_t) w_down->data & 15) == 0 && ((uintptr_t) w_up->data & 15) == 0 &&
            (w_down->nb[1] & 15) == 0 && (w_up->nb[1] & 15) == 0 &&
            (!w_inject || (((uintptr_t) w_inject->data & 15) == 0 && (w_inject->nb[1] & 15) == 0))) {
        const int M = r + (w_inject ? hc : 0);
        const int64_t sw_down   = w_down->nb[1];
        const int64_t sw_inject = w_inject ? w_inject->nb[1] : 0;
        const int64_t sw_up     = w_up->nb[1];
        const int w_down_imm = (hc_is_immutable(w_down) &&
                                (!w_inject || hc_is_immutable(w_inject))) ? 1 : 0;
        const int w_up_imm   = hc_is_immutable(w_up) ? 1 : 0;
        const float * s_down = (const float *) dst->src[5]->data;
        const float * s_up   = (const float *) dst->src[6]->data;
        const float * s_inj  = w_inject ? (const float *) dst->src[7]->data : nullptr;

        if (nt == 1 && !blackwell_mma_available(cc) && cc < 890 &&
                (n_embd % 2048) == 0 && (r % 256) == 0 && (n_embd % 8) == 0) {
            const int t1_tiles = (M + DSV4_HC_FP8_T1_RPB - 1) / DSV4_HC_FP8_T1_RPB;
            unsigned int * t1_done = (t1_tiles <= 256)
                ? dsv4_hc_get_splitk_done_buf(ctx, stream) : nullptr;
            ggml_cuda_pool_alloc<float> t1_partials;
            ggml_cuda_pool_alloc<float> t1_ss;
            ggml_cuda_pool_alloc<float> t1_lo;
            ggml_cuda_pool_alloc<float> t1_rs;
            bool t1_ok = (t1_done != nullptr);
            if (t1_ok) {
                try {
                    t1_partials.alloc(ctx.pool(), (size_t) DSV4_HC_FP8_T1_KS * M);
                    t1_ss.alloc(ctx.pool(), (size_t) t1_tiles * DSV4_HC_FP8_T1_KS);
                    t1_lo.alloc(ctx.pool(), (size_t) r);
                    t1_rs.alloc(ctx.pool(), (size_t) DSV4_HC);
                } catch (const ggml_cuda_pool_alloc_failure &) {
                    t1_ok = false;
                }
            }
            if (t1_ok) {
                if (hc_post != nullptr) {
                    ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
                }
                const ggml_cuda_kernel_launch_params p_down(
                    dim3(t1_tiles, DSV4_HC_FP8_T1_KS), dim3(WARP_SIZE, 4), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_fp8_t1_m16_ks16_fused, p_down,
                    (const float *) x->data, (const float *) w_norm->data,
                    (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                    s_down, s_inj, t1_partials.get(), t1_ss.get(), t1_done,
                    t1_lo.get(), inject, t1_rs.get(),
                    n_embd, r, M, sw_down, sw_inject, eps, scale);
                if ((n_embd % 4) == 0) {
                    const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 4), dim3(WARP_SIZE, 4), 0, stream);
                    ggml_cuda_kernel_launch(dsv4_hc_mix_up_fp8_t1_512, p_up,
                        (const float *) x->data, (const float *) w_norm->data,
                        t1_rs.get(), t1_lo.get(), (const uint8_t *) w_up->data, s_up,
                        mixed, nullptr, n_embd, r, sw_up, scale);
                } else {
                    const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 8), dim3(WARP_SIZE, 4), 0, stream);
                    ggml_cuda_kernel_launch(dsv4_hc_mix_up_fp8_t1_fast, p_up,
                        (const float *) x->data, (const float *) w_norm->data,
                        t1_rs.get(), t1_lo.get(), (const uint8_t *) w_up->data, s_up,
                        mixed, nullptr, n_embd, r, sw_up, scale);
                }
                return;
            }
        }

        const bool amp_fp8_ks8 = !blackwell_mma_available(cc) && cc < 890 && ((hc_dim % (8 * 256)) == 0);
        const int  fp8_ks_count = amp_fp8_ks8 ? 8 : ks_count;
        const int  fp8_k_per_cta = hc_dim / fp8_ks_count;
        const int  m_tiles = (M + 15) / 16;
        const int  ng = (nt + 15) / 16;
        unsigned int * done_buf = (ng == 1 && !blackwell_mma_available(cc) && cc < 890 && m_tiles <= 256)
            ? dsv4_hc_get_splitk_done_buf(ctx, stream) : nullptr;

        auto * ar1_hc = ggml_cuda_ar1_fused_hc_get(ctx);
        const bool use_ar1_norm_f16 = (hc_post == nullptr && ctx.curr_stream_no == 0 &&
            ar1_hc->hc_mix == dst && !ar1_hc->is_bf16 &&
            ar1_hc->xn_16 != nullptr && ar1_hc->rs != nullptr);

        ggml_cuda_pool_alloc<__half> xn_f16;
        ggml_cuda_pool_alloc<float>  rs;
        ggml_cuda_pool_alloc<float>  partials;
        ggml_cuda_pool_alloc<__half> lo_f16;
        bool alloc_ok = true;
        try {
            if (!use_ar1_norm_f16) {
                xn_f16.alloc(ctx.pool(), (size_t) hc_dim * nt);
                rs.alloc(ctx.pool(), (size_t) hc * nt);
            }
            partials.alloc(ctx.pool(), (size_t) fp8_ks_count * M * (ng > 1 ? 16 * ng : nt));
            lo_f16.alloc(ctx.pool(), (size_t) r * nt);
        } catch (const ggml_cuda_pool_alloc_failure &) {
            alloc_ok = false;
        }
        if (alloc_ok) {
            const bool nt2 = (nt > 8);
            const __half * xn_f16_ptr = use_ar1_norm_f16 ? (const __half *) ar1_hc->xn_16 : xn_f16.get();
            if (use_ar1_norm_f16) {
                ar1_hc->hc_mix = nullptr;
            } else {
                const ggml_cuda_kernel_launch_params p_norm(dim3(hc * nt), dim3(256), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_norm_f16_kernel, p_norm,
                    (const float *) x->data, (const float *) w_norm->data, xn_f16.get(), rs.get(), n_embd, eps, hp);
            }

            const int down_nw = (fp8_k_per_cta >= 512 && !down_ks16 && !amp_fp8_ks8) ? 8 : 4;
            const ggml_cuda_kernel_launch_params p_down(dim3(m_tiles, fp8_ks_count, ng), dim3(32, down_nw), 0, stream);
            if (done_buf != nullptr && down_nw == 4) {
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<4, 2, true>), p_down,
                        (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                        xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                        done_buf, s_down, s_inj, lo_f16.get(), inject, fp8_ks_count, scale);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<4, 1, true>), p_down,
                        (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                        xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                        done_buf, s_down, s_inj, lo_f16.get(), inject, fp8_ks_count, scale);
                }
            } else {
                if (down_nw == 8) {
                    if (nt2) {
                        ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<8, 2, false>), p_down,
                            (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                            xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                            (unsigned int *) nullptr, (const float *) nullptr, (const float *) nullptr, (__half *) nullptr, (float *) nullptr, 1, 1.0f);
                    } else {
                        ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<8, 1, false>), p_down,
                            (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                            xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                            (unsigned int *) nullptr, (const float *) nullptr, (const float *) nullptr, (__half *) nullptr, (float *) nullptr, 1, 1.0f);
                    }
                } else {
                    if (nt2) {
                        ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<4, 2, false>), p_down,
                            (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                            xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                            (unsigned int *) nullptr, (const float *) nullptr, (const float *) nullptr, (__half *) nullptr, (float *) nullptr, 1, 1.0f);
                    } else {
                        ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_fp8_kernel<4, 1, false>), p_down,
                            (const uint8_t *) w_down->data, w_inject ? (const uint8_t *) w_inject->data : nullptr,
                            xn_f16_ptr, partials.get(), r, M, hc_dim, fp8_k_per_cta, nt, sw_down, sw_inject, w_down_imm,
                            (unsigned int *) nullptr, (const float *) nullptr, (const float *) nullptr, (__half *) nullptr, (float *) nullptr, 1, 1.0f);
                    }
                }

                const ggml_cuda_kernel_launch_params p_red(dim3((M * (ng > 1 ? 16 : nt) + 255) / 256, ng), dim3(256), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_reduce_fp8_kernel, p_red,
                    partials.get(), s_down, s_inj, lo_f16.get(), inject, r, M, nt, fp8_ks_count, scale);
            }

            const bool is_ampere_only_hc = !blackwell_mma_available(cc) && cc < 890;
            const int64_t mixed_elems = (int64_t) nt * n_embd;
            __half * mixed_f16 = (is_ampere_only_hc && ctx.curr_stream_no == 0 && nt >= 2 && nt <= 16)
                ? static_cast<__half *>(ggml_cuda_hc_mix_f16_acquire(ctx, mixed_elems, stream))
                : nullptr;
            if ((r % 128) == 0 && r >= 128 && (n_embd % 16) == 0) {
                const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 16, ng), dim3(32, DSV4_HC * 2), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_fp8_kernel<2, 16, 2>), p_up,
                        xn_f16_ptr, lo_f16.get(),
                        (const uint8_t *) w_up->data, s_up, mixed, mixed_f16, n_embd, r, nt, sw_up, scale, w_up_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_fp8_kernel<2, 16, 1>), p_up,
                        xn_f16_ptr, lo_f16.get(),
                        (const uint8_t *) w_up->data, s_up, mixed, mixed_f16, n_embd, r, nt, sw_up, scale, w_up_imm);
                }
            } else {
                const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 16, ng), dim3(32, DSV4_HC), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_fp8_kernel<1, 16, 2>), p_up,
                        xn_f16_ptr, lo_f16.get(),
                        (const uint8_t *) w_up->data, s_up, mixed, mixed_f16, n_embd, r, nt, sw_up, scale, w_up_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_fp8_kernel<1, 16, 1>), p_up,
                        xn_f16_ptr, lo_f16.get(),
                        (const uint8_t *) w_up->data, s_up, mixed, mixed_f16, n_embd, r, nt, sw_up, scale, w_up_imm);
                }
            }
            if (mixed_f16 != nullptr) {
                ggml_cuda_hc_mix_f16_publish(ctx, dst, ctx.curr_stream_no, mixed_f16, mixed_elems);
            }

            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#endif
    if (w_down->type == GGML_TYPE_BF16 && nt >= 2 && nt <= DSV4_HC_MIX_MAX_TOKENS && ampere_mma_available(cc) && hc == DSV4_HC && ks_count > 0 &&
            (n_embd % 64) == 0 && (r % 64) == 0 && r >= 64 && r <= 256 &&
            ggml_is_contiguous(x) && ggml_is_contiguous(w_norm) &&
            !hc_ranges_overlap(dst, x) && !hc_ranges_overlap(dst, w_norm) &&
            ((uintptr_t) x->data & 15) == 0 && ((uintptr_t) w_norm->data & 15) == 0 &&
            ((uintptr_t) w_down->data & 15) == 0 && ((uintptr_t) w_up->data & 15) == 0 &&
            (w_down->nb[1] & 15) == 0 && (w_up->nb[1] & 15) == 0 &&
            (!w_inject || (((uintptr_t) w_inject->data & 15) == 0 && (w_inject->nb[1] & 15) == 0))) {
        const int M = r + (w_inject ? hc : 0);
        const int K_per_cta = hc_dim / ks_count;
        const int ng = (nt + 15) / 16;
        const int64_t sw_down   = w_down->nb[1] / sizeof(nv_bfloat16);
        const int64_t sw_inject = w_inject ? (w_inject->nb[1] / sizeof(nv_bfloat16)) : 0;
        const int64_t sw_up     = w_up->nb[1] / sizeof(nv_bfloat16);
        const int w_down_imm = (hc_is_immutable(w_down) &&
                                (!w_inject || hc_is_immutable(w_inject))) ? 1 : 0;
        const int w_up_imm   = hc_is_immutable(w_up) ? 1 : 0;

        auto * ar1_hc = ggml_cuda_ar1_fused_hc_get(ctx);
        const bool use_ar1_norm_bf16 = (hc_post == nullptr && ctx.curr_stream_no == 0 &&
            ar1_hc->hc_mix == dst && ar1_hc->is_bf16 &&
            ar1_hc->xn_16 != nullptr && ar1_hc->rs != nullptr);

        ggml_cuda_pool_alloc<nv_bfloat16> xn_bf16;
        ggml_cuda_pool_alloc<float>       rs;
        ggml_cuda_pool_alloc<float>       partials;
        ggml_cuda_pool_alloc<nv_bfloat16> lo_bf16;
        bool alloc_ok = true;
        try {
            if (!use_ar1_norm_bf16) {
                xn_bf16.alloc(ctx.pool(), (size_t) hc_dim * nt);
                rs.alloc(ctx.pool(), (size_t) hc * nt);
            }
            partials.alloc(ctx.pool(), (size_t) ks_count * M * (ng > 1 ? 16 * ng : nt));
            lo_bf16.alloc(ctx.pool(), (size_t) r * nt);
        } catch (const ggml_cuda_pool_alloc_failure &) {
            alloc_ok = false;
        }
        if (alloc_ok) {
            const bool nt2 = (nt > 8);
            const nv_bfloat16 * xn_bf16_ptr = use_ar1_norm_bf16 ? (const nv_bfloat16 *) ar1_hc->xn_16 : xn_bf16.get();
            const float       * rs_ptr      = use_ar1_norm_bf16 ? ar1_hc->rs : rs.get();
            if (use_ar1_norm_bf16) {
                ar1_hc->hc_mix = nullptr;
            } else {
                const ggml_cuda_kernel_launch_params p_norm(dim3(hc * nt), dim3(256), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_norm_bf16_kernel, p_norm,
                    (const float *) x->data, (const float *) w_norm->data, xn_bf16.get(), rs.get(), n_embd, eps, hp);
            }

            if (down_nw8) {
                const ggml_cuda_kernel_launch_params p_down(dim3((M + 15) / 16, ks_count, ng), dim3(32, 8), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_bf16_kernel<8, 2>), p_down,
                        (const nv_bfloat16 *) w_down->data,
                        w_inject ? (const nv_bfloat16 *) w_inject->data : nullptr,
                        xn_bf16_ptr, partials.get(), r, M, hc_dim, K_per_cta, nt, sw_down, sw_inject, w_down_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_bf16_kernel<8, 1>), p_down,
                        (const nv_bfloat16 *) w_down->data,
                        w_inject ? (const nv_bfloat16 *) w_inject->data : nullptr,
                        xn_bf16_ptr, partials.get(), r, M, hc_dim, K_per_cta, nt, sw_down, sw_inject, w_down_imm);
                }
            } else {
                const ggml_cuda_kernel_launch_params p_down(dim3((M + 15) / 16, ks_count, ng), dim3(32, 4), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_bf16_kernel<4, 2>), p_down,
                        (const nv_bfloat16 *) w_down->data,
                        w_inject ? (const nv_bfloat16 *) w_inject->data : nullptr,
                        xn_bf16_ptr, partials.get(), r, M, hc_dim, K_per_cta, nt, sw_down, sw_inject, w_down_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_down_mma_bf16_kernel<4, 1>), p_down,
                        (const nv_bfloat16 *) w_down->data,
                        w_inject ? (const nv_bfloat16 *) w_inject->data : nullptr,
                        xn_bf16_ptr, partials.get(), r, M, hc_dim, K_per_cta, nt, sw_down, sw_inject, w_down_imm);
                }
            }

            const ggml_cuda_kernel_launch_params p_red(dim3((M * (ng > 1 ? 16 : nt) + 255) / 256, ng), dim3(256), 0, stream);
            ggml_cuda_kernel_launch(dsv4_hc_mix_down_reduce_bf16_kernel, p_red,
                partials.get(), lo_bf16.get(), inject, r, M, nt, ks_count, scale);

            if ((r % 64) == 0 && r >= 128) {
                const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 16, ng), dim3(32, DSV4_HC * 2), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_bf16_kernel<2, 16, 2>), p_up,
                        (const float *) x->data, (const float *) w_norm->data, rs_ptr, lo_bf16.get(),
                        (const nv_bfloat16 *) w_up->data, mixed, n_embd, r, nt, sw_up, scale, w_up_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_bf16_kernel<2, 16, 1>), p_up,
                        (const float *) x->data, (const float *) w_norm->data, rs_ptr, lo_bf16.get(),
                        (const nv_bfloat16 *) w_up->data, mixed, n_embd, r, nt, sw_up, scale, w_up_imm);
                }
            } else {
                const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 16, ng), dim3(32, DSV4_HC), 0, stream);
                if (nt2) {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_bf16_kernel<1, 16, 2>), p_up,
                        (const float *) x->data, (const float *) w_norm->data, rs_ptr, lo_bf16.get(),
                        (const nv_bfloat16 *) w_up->data, mixed, n_embd, r, nt, sw_up, scale, w_up_imm);
                } else {
                    ggml_cuda_kernel_launch((dsv4_hc_mix_up_mma_bf16_kernel<1, 16, 1>), p_up,
                        (const float *) x->data, (const float *) w_norm->data, rs_ptr, lo_bf16.get(),
                        (const nv_bfloat16 *) w_up->data, mixed, n_embd, r, nt, sw_up, scale, w_up_imm);
                }
            }

            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (w_down->type == GGML_TYPE_BF16 && nt == 1 && hc == DSV4_HC &&
            (n_embd % 16) == 0 && (r % 256) == 0 &&
            ggml_is_contiguous(x) && ggml_is_contiguous(w_norm) &&
            !hc_ranges_overlap(dst, x) && !hc_ranges_overlap(dst, w_norm) &&
            ((uintptr_t) x->data & 15) == 0 && ((uintptr_t) w_norm->data & 15) == 0 &&
            ((uintptr_t) w_down->data & 15) == 0 && ((uintptr_t) w_up->data & 15) == 0 &&
            (w_down->nb[1] & 15) == 0 && (w_up->nb[1] & 15) == 0 &&
            (!w_inject || (((uintptr_t) w_inject->data & 15) == 0 && (w_inject->nb[1] & 15) == 0))) {
        static const bool use_contig_up_env = [] {
            const char * e = std::getenv("GGML_CUDA_HC_MIX_T1_CONTIG");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const int n_rows = r + (w_inject ? hc : 0);
        const bool use_splitk_down = (cc >= GGML_CUDA_CC_BLACKWELL) &&
            (n_embd % (8 * WARP_SIZE * DSV4_HC_MIX_T1_KS)) == 0;
        const bool use_contig_up = use_contig_up_env && (n_embd % 4) == 0;
        ggml_cuda_pool_alloc<float> lo_t1;
        ggml_cuda_pool_alloc<float> rs_t1;
        ggml_cuda_pool_alloc<float> partials_t1;
        ggml_cuda_pool_alloc<float> ss_partials_t1;
        bool alloc_ok = true;
        try {
            lo_t1.alloc(ctx.pool(), (size_t) r);
            rs_t1.alloc(ctx.pool(), (size_t) hc);
            if (use_splitk_down) {
                partials_t1.alloc(ctx.pool(), (size_t) n_rows * hc * DSV4_HC_MIX_T1_KS);
                ss_partials_t1.alloc(ctx.pool(), (size_t) hc * DSV4_HC_MIX_T1_KS);
            }
        } catch (const ggml_cuda_pool_alloc_failure &) {
            alloc_ok = false;
        }
        if (alloc_ok) {
            if (hc_post != nullptr) {
                ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
            }
            const uint4 * wi = w_inject ? (const uint4 *) w_inject->data : nullptr;
            const int64_t swd = w_down->nb[1] / 16;
            const int64_t swi = w_inject ? w_inject->nb[1] / 16 : 0;
            const int64_t swu = w_up->nb[1] / 16;

            if (use_splitk_down) {
                const ggml_cuda_kernel_launch_params p_down(
                    dim3((n_rows + DSV4_HC_MIX_T1_RPB - 1) / DSV4_HC_MIX_T1_RPB, DSV4_HC_MIX_T1_KS),
                    dim3(WARP_SIZE, DSV4_HC), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_bf16_t1_splitk, p_down,
                    (const float *) x->data, (const float *) w_norm->data,
                    (const uint4 *) w_down->data, wi, partials_t1.get(), ss_partials_t1.get(),
                    n_embd, r, n_rows, swd, swi);

                const ggml_cuda_kernel_launch_params p_red(
                    dim3((n_rows + 31) / 32), dim3(32), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_reduce_bf16_t1, p_red,
                    (const float *) x->data, (const float *) w_norm->data,
                    (const uint4 *) w_down->data, wi, partials_t1.get(), ss_partials_t1.get(),
                    lo_t1.get(), inject, rs_t1.get(), n_embd, r, n_rows, swd, swi, eps, scale);
            } else {
                const ggml_cuda_kernel_launch_params p_down(
                    dim3(n_rows), dim3(DSV4_HC_MIX_DOWN_WARPS * WARP_SIZE), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_bf16<1>, p_down,
                    (const float *) x->data, (const float *) w_norm->data,
                    (const uint4 *) w_down->data, wi, lo_t1.get(), inject, rs_t1.get(),
                    n_embd, r, swd, swi, eps, scale);
            }

            if (use_contig_up) {
                const ggml_cuda_kernel_launch_params p_up(
                    dim3(n_embd / 4), dim3(WARP_SIZE, DSV4_HC), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_up_bf16_t1_contig, p_up,
                    (const float *) x->data, (const float *) w_norm->data, rs_t1.get(),
                    lo_t1.get(), (const uint4 *) w_up->data, mixed, n_embd, r, swu, scale);
            } else {
                const ggml_cuda_kernel_launch_params p_up(
                    dim3(n_embd / 2), dim3(WARP_SIZE, 2), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_up_bf16_t1_fast, p_up,
                    (const float *) x->data, (const float *) w_norm->data, rs_t1.get(),
                    lo_t1.get(), (const uint4 *) w_up->data, mixed, n_embd, r, swu, scale);
            }

            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
#else
    if (hc_post != nullptr) {
        ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
    }
#endif

    ggml_cuda_pool_alloc<float> lo(ctx.pool(), (size_t) r*nt);
    ggml_cuda_pool_alloc<float> rs(ctx.pool(), (size_t) hc*nt);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (w_down->type == GGML_TYPE_Q5_K) {
        GGML_ASSERT(nt == 1);
        const block_q5_K * wi = w_inject ? (const block_q5_K *) w_inject->data : nullptr;
        const int64_t swd = w_down->nb[1] / sizeof(block_q5_K);
        const int64_t swi = w_inject ? w_inject->nb[1] / sizeof(block_q5_K) : 0;
        const int64_t swu = w_up->nb[1] / sizeof(block_q5_K);
        const int n_rows  = r + (w_inject ? hc : 0);
        ggml_cuda_pool_alloc<block_q8_1> xn_q8(ctx.pool(), (size_t) (hc * n_embd / QK8_1));
        const ggml_cuda_kernel_launch_params p_norm(dim3(DSV4_HC), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_norm_q8_1_kernel<true>, p_norm,
                (const float *) x->data, (const float *) w_norm->data, xn_q8.get(), rs.get(), n_embd, eps, hp, (uint32_t *) nullptr);
        const ggml_cuda_kernel_launch_params p_down(dim3((n_rows + 1) / 2), dim3(4 * WARP_SIZE), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_down_q5_k_dp4a_t1, p_down,
                xn_q8.get(), (const block_q5_K *) w_down->data, wi, lo.get(), inject,
                n_embd, r, n_rows, swd, swi, scale);
        const size_t smem_up = (size_t) (r / QK8_1) * sizeof(block_q8_1);
        const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 4), dim3(WARP_SIZE, 4), smem_up, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_up_q5_k_dp4a_t1, p_up,
                (const float *) x->data, (const float *) w_norm->data, rs.get(),
                lo.get(), (const block_q5_K *) w_up->data, mixed, n_embd, r, swu, scale);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif

    if (w_down->type == GGML_TYPE_Q8_0) {
        const block_q8_0 * wi = w_inject ? (const block_q8_0 *) w_inject->data : nullptr;
        const int64_t swd = w_down->nb[1]/sizeof(block_q8_0);
        const int64_t swi = w_inject ? w_inject->nb[1]/sizeof(block_q8_0) : 0;
        if (w_up->type == GGML_TYPE_Q6_K) {
            const int64_t swu = w_up->nb[1]/sizeof(block_q6_K);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (nt >= 1 && nt <= 8 && (r % QK_K) == 0 && (n_embd % 64) == 0 &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(w_norm)) {
                ggml_cuda_pool_alloc<block_q8_1> xn_q8(ctx.pool(), (size_t) (hc * n_embd / QK8_1) * nt);
#define DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(N) case N: dsv4_hc_mix_launch_q8_0_q6_k_dp4a<N>(ctx, stream, \
                (const float *) x->data, (const float *) w_norm->data, \
                (const block_q8_0 *) w_down->data, wi, (const block_q6_K *) w_up->data, \
                xn_q8.get(), lo.get(), rs.get(), mixed, inject, n_embd, r, \
                w_inject ? hc : 0, swd, swi, swu, eps, scale, hp); break;
                switch (nt) {
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(1)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(2)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(3)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(4)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(5)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(6)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(7)
                    DSV4_HC_MIX_Q8_Q6K_DP4A_CASE(8)
                    default: GGML_ABORT("hc_mix: unsupported token count %d", nt);
                }
#undef DSV4_HC_MIX_Q8_Q6K_DP4A_CASE
                CUDA_CHECK(cudaGetLastError());
                return;
            }
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (hc_post != nullptr) {
                ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
            }
#endif
            if (nt == 1 && (r % QK_K) == 0 && (n_embd % 2) == 0) {
                const int n_rows = r + (w_inject ? hc : 0);
                const ggml_cuda_kernel_launch_params p_down(dim3(n_rows),
                        dim3(DSV4_HC_MIX_DOWN_WARPS*WARP_SIZE), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0<1>, p_down,
                        (const float *) x->data, (const float *) w_norm->data,
                        (const block_q8_0 *) w_down->data, wi, lo.get(), inject, rs.get(),
                        n_embd, r, swd, swi, eps, scale);
                const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 2), dim3(WARP_SIZE, 2), 0, stream);
                ggml_cuda_kernel_launch(dsv4_hc_mix_up_q6_k_t1_fast, p_up,
                        (const float *) x->data, (const float *) w_norm->data, rs.get(),
                        lo.get(), (const block_q6_K *) w_up->data, mixed, n_embd, r, swu, scale);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
#define DSV4_HC_MIX_Q8_Q6K_CASE(N) case N: dsv4_hc_mix_launch_q8_0_q6_k<N>(stream, (const float *) x->data, (const float *) w_norm->data, \
                (const block_q8_0 *) w_down->data, wi, (const block_q6_K *) w_up->data, lo.get(), rs.get(), mixed, inject, n_embd, r, \
                w_inject ? hc : 0, swd, swi, swu, eps, scale); break;
            switch (nt) {
                DSV4_HC_MIX_Q8_Q6K_CASE(1)
                DSV4_HC_MIX_Q8_Q6K_CASE(2)
                DSV4_HC_MIX_Q8_Q6K_CASE(3)
                DSV4_HC_MIX_Q8_Q6K_CASE(4)
                DSV4_HC_MIX_Q8_Q6K_CASE(5)
                DSV4_HC_MIX_Q8_Q6K_CASE(6)
                DSV4_HC_MIX_Q8_Q6K_CASE(7)
                DSV4_HC_MIX_Q8_Q6K_CASE(8)
                default: GGML_ABORT("hc_mix: unsupported token count %d", nt);
            }
#undef DSV4_HC_MIX_Q8_Q6K_CASE
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (hc_post != nullptr) {
            ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
        }
#endif
        const int64_t swu = w_up->nb[1]/sizeof(block_q8_0);
        if (nt == 1 && (r % 256) == 0 && (n_embd % 2) == 0) {
            const int n_rows = r + (w_inject ? hc : 0);
            const ggml_cuda_kernel_launch_params p_down(dim3(n_rows),
                    dim3(DSV4_HC_MIX_DOWN_WARPS*WARP_SIZE), 0, stream);
            ggml_cuda_kernel_launch(dsv4_hc_mix_down_q8_0<1>, p_down,
                    (const float *) x->data, (const float *) w_norm->data,
                    (const block_q8_0 *) w_down->data, wi, lo.get(), inject, rs.get(),
                    n_embd, r, swd, swi, eps, scale);
            const ggml_cuda_kernel_launch_params p_up(dim3(n_embd / 2), dim3(WARP_SIZE, 2), 0, stream);
            ggml_cuda_kernel_launch(dsv4_hc_mix_up_q8_0_t1_fast, p_up,
                    (const float *) x->data, (const float *) w_norm->data, rs.get(),
                    lo.get(), (const block_q8_0 *) w_up->data, mixed, n_embd, r, swu, scale);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
#define DSV4_HC_MIX_Q8_CASE(N) case N: dsv4_hc_mix_launch_q8_0<N>(stream, (const float *) x->data, (const float *) w_norm->data, \
            (const block_q8_0 *) w_down->data, wi, (const block_q8_0 *) w_up->data, lo.get(), rs.get(), mixed, inject, n_embd, r, \
            w_inject ? hc : 0, swd, swi, swu, eps, scale); break;
        switch (nt) {
            DSV4_HC_MIX_Q8_CASE(1)
            DSV4_HC_MIX_Q8_CASE(2)
            DSV4_HC_MIX_Q8_CASE(3)
            DSV4_HC_MIX_Q8_CASE(4)
            DSV4_HC_MIX_Q8_CASE(5)
            DSV4_HC_MIX_Q8_CASE(6)
            DSV4_HC_MIX_Q8_CASE(7)
            DSV4_HC_MIX_Q8_CASE(8)
            default: GGML_ABORT("hc_mix: unsupported token count %d", nt);
        }
#undef DSV4_HC_MIX_Q8_CASE
        CUDA_CHECK(cudaGetLastError());
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (hc_post != nullptr) {
        ggml_cuda_op_dsv4_hc_post(ctx, hc_post);
    }
#endif
    const uint4 * wi = w_inject ? (const uint4 *) w_inject->data : nullptr;
    const int64_t swi = w_inject ? w_inject->nb[1]/16 : 0;

    // The generic BF16 kernels handle up to eight tokens. The MMA fast path
    // can be unavailable on older devices or for small supported geometries.
    const float * chunk_x = (const float *) x->data;
#define DSV4_HC_MIX_LAUNCH(N) dsv4_hc_mix_launch<N>(stream, chunk_x, (const float *) w_norm->data, \
        (const uint4 *) w_down->data, wi, (const uint4 *) w_up->data, lo.get(), rs.get(), mixed, inject, n_embd, r, \
        w_inject ? hc : 0, w_down->nb[1]/16, swi, w_up->nb[1]/16, eps, scale)
    int remaining = nt;
    while (remaining > 8) {
        DSV4_HC_MIX_LAUNCH(8);
        chunk_x += 8 * hc * n_embd;
        mixed += 8 * n_embd;
        if (w_inject) inject += 8 * hc;
        remaining -= 8;
    }
#define DSV4_HC_MIX_CASE(N) case N: DSV4_HC_MIX_LAUNCH(N); break;
    switch (remaining) {
        DSV4_HC_MIX_CASE(1)
        DSV4_HC_MIX_CASE(2)
        DSV4_HC_MIX_CASE(3)
        DSV4_HC_MIX_CASE(4)
        DSV4_HC_MIX_CASE(5)
        DSV4_HC_MIX_CASE(6)
        DSV4_HC_MIX_CASE(7)
        DSV4_HC_MIX_CASE(8)
        default: GGML_ABORT("hc_mix: unsupported token count %d", nt);
    }
#undef DSV4_HC_MIX_CASE
#undef DSV4_HC_MIX_LAUNCH
    CUDA_CHECK(cudaGetLastError());
}

// Fused dilated depthwise 1D causal conv + transpose + SiLU for Qwen4 PLE prefill:
// padded layout: [L_in, C, B] F32 (time contiguous on dim 0), L_in = T + (K - 1) * dil
// weight layout: [K, 1, C] F32 or BF16
// output layout: [C, T, B] F32 (channel contiguous on dim 0)
template <typename WType, int K_static, bool round_bf16>
static __global__ void ple_conv1d_dw_silu_tiled_kernel(
        const float * __restrict__ padded, const WType * __restrict__ w, float * __restrict__ dst,
        const float * __restrict__ add0, const float * __restrict__ add1,
        const int64_t L_in, const int64_t C, const int64_t T,
        const int K_arg, const int dil) {
    // 32x32 shared-memory transpose tile: coalesced reads along time t, coalesced writes along channel c.
    __shared__ float tile[32][33];

    const int64_t c0 = (int64_t) blockIdx.x * 32;
    const int64_t t0 = (int64_t) blockIdx.y * 32;
    const int64_t b  = blockIdx.z;
    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7
    const int K  = K_static > 0 ? K_static : K_arg;

    const int64_t t = t0 + tx;
    if (t < T) {
#pragma unroll
        for (int dc = 0; dc < 32; dc += 8) {
            const int lc = ty + dc;
            const int64_t c = c0 + lc;
            if (c < C) {
                const float * x_row = padded + (b * C + c) * L_in + t;
                const WType * w_row = w + c * K;
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    float wv = std::is_same_v<WType, nv_bfloat16> ? __bfloat162float(w_row[k]) : float(w_row[k]);
                    float xv = x_row[k * dil];
                    if constexpr (round_bf16) {
#if !defined(GGML_USE_HIP)
                        if constexpr (!std::is_same_v<WType, nv_bfloat16>) {
                            wv = __bfloat162float(__float2bfloat16(wv));
                        }
                        xv = __bfloat162float(__float2bfloat16(xv));
#endif
                    }
                    acc += wv * xv;
                }
                tile[lc][tx] = acc / (1.0f + expf(-acc));
            }
        }
    }
    __syncthreads();

    const int64_t c_out = c0 + tx;
    if (c_out < C) {
#pragma unroll
        for (int dt = 0; dt < 32; dt += 8) {
            const int lt = ty + dt;
            const int64_t t_out = t0 + lt;
            if (t_out < T) {
                const int64_t idx = (b * T + t_out) * C + c_out;
                float out = tile[tx][lt];
                if (add0 != nullptr) { out += add0[idx]; }
                if (add1 != nullptr) { out += add1[idx]; }
                dst[idx] = out;
            }
        }
    }
}

template <typename WType, int K_static, bool round_bf16>
static __global__ void ple_conv1d_dw_silu_small_t_kernel(
        const float * __restrict__ padded, const WType * __restrict__ w, float * __restrict__ dst,
        const float * __restrict__ add0, const float * __restrict__ add1,
        const int64_t L_in, const int64_t C, const int64_t T,
        const int K_arg, const int dil) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = blockIdx.y;
    const int64_t b = blockIdx.z;
    if (c >= C || t >= T) {
        return;
    }
    const int K = K_static > 0 ? K_static : K_arg;
    const float * x_row = padded + (b * C + c) * L_in + t;
    const WType * w_row = w + c * K;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float wv = std::is_same_v<WType, nv_bfloat16> ? __bfloat162float(w_row[k]) : float(w_row[k]);
        float xv = x_row[k * dil];
        if constexpr (round_bf16) {
#if !defined(GGML_USE_HIP)
            if constexpr (!std::is_same_v<WType, nv_bfloat16>) {
                wv = __bfloat162float(__float2bfloat16(wv));
            }
            xv = __bfloat162float(__float2bfloat16(xv));
#endif
        }
        acc += wv * xv;
    }
    const int64_t idx = (b * T + t) * C + c;
    float out = acc / (1.0f + expf(-acc));
    if (add0 != nullptr) { out += add0[idx]; }
    if (add1 != nullptr) { out += add1[idx]; }
    dst[idx] = out;
}

bool ggml_cuda_op_ple_conv1d_dw_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * padded, const ggml_tensor * w, ggml_tensor * dst,
        int64_t C, int64_t T, int64_t B, int64_t K, int64_t dil,
        ggml_type compute_type,
        const ggml_tensor * add0,
        const ggml_tensor * add1) {
    if (!padded || !w || !dst || padded->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_BF16) ||
            (compute_type != GGML_TYPE_F32 && compute_type != GGML_TYPE_BF16) ||
            !ggml_is_contiguous(padded) || !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) ||
            C < 1 || T < 1 || B < 1 || K < 1 || K > 16 || dil < 1) {
        return false;
    }
    if (add0 && (add0->type != GGML_TYPE_F32 || !ggml_is_contiguous(add0) || ggml_nelements(add0) != C * T * B)) {
        return false;
    }
    if (add1 && (add1->type != GGML_TYPE_F32 || !ggml_is_contiguous(add1) || ggml_nelements(add1) != C * T * B)) {
        return false;
    }
#if defined(GGML_USE_HIP)
    if (compute_type == GGML_TYPE_BF16) {
        return false;
    }
#endif
    const int64_t L_in = padded->ne[0];
    if (L_in != T + (K - 1) * dil || ggml_nelements(padded) != L_in * C * B ||
            ggml_nelements(w) != K * C || ggml_nelements(dst) != C * T * B) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const float * padded_d = (const float *) padded->data;
    const float * add0_d   = add0 ? (const float *) add0->data : nullptr;
    const float * add1_d   = add1 ? (const float *) add1->data : nullptr;
    float * dst_final = (float *) dst->data;
    const bool round_bf16 = (compute_type == GGML_TYPE_BF16);

    // On meta/TP backends where gallocr does not receive per-rank alloc_deps, dst may alias
    // padded (which died right after IM2COL). Stage output into a pool buffer when overlapping.
    const uintptr_t p0 = (uintptr_t) padded_d;
    const uintptr_t p1 = p0 + (size_t) L_in * (size_t) C * (size_t) B * sizeof(float);
    const uintptr_t d0 = (uintptr_t) dst_final;
    const uintptr_t d1 = d0 + (size_t) C * (size_t) T * (size_t) B * sizeof(float);
    const bool overlaps_padded = (p0 < d1 && d0 < p1);
    ggml_cuda_pool_alloc<float> tmp_dst;
    float * dst_d = dst_final;
    if (overlaps_padded) {
        try {
            tmp_dst.alloc(ctx.pool(), (size_t) C * (size_t) T * (size_t) B);
        } catch (const ggml_cuda_pool_alloc_failure &) {
            return false;
        }
        dst_d = tmp_dst.get();
    }

    if (T < 32) {
        const int64_t gx = (C + 255) / 256;
        if (gx > 2147483647LL || T > 65535LL || B > 65535LL) {
            return false;
        }
        const dim3 grid((unsigned) gx, (unsigned) T, (unsigned) B);
        const dim3 block(256, 1, 1);
        auto launch_s = [&](auto w_tag, auto round_tag) {
            using WType = decltype(w_tag);
            constexpr bool R = decltype(round_tag)::value;
            if (K == 4) {
                ple_conv1d_dw_silu_small_t_kernel<WType, 4, R><<<grid, block, 0, stream>>>(
                    padded_d, (const WType *) w->data, dst_d, add0_d, add1_d, L_in, C, T, 4, (int) dil);
            } else {
                ple_conv1d_dw_silu_small_t_kernel<WType, 0, R><<<grid, block, 0, stream>>>(
                    padded_d, (const WType *) w->data, dst_d, add0_d, add1_d, L_in, C, T, (int) K, (int) dil);
            }
        };
        if (w->type == GGML_TYPE_BF16) {
            if (round_bf16) { launch_s(nv_bfloat16{}, std::true_type{}); }
            else            { launch_s(nv_bfloat16{}, std::false_type{}); }
        } else {
            if (round_bf16) { launch_s(float{}, std::true_type{}); }
            else            { launch_s(float{}, std::false_type{}); }
        }
        CUDA_CHECK(cudaGetLastError());
        if (overlaps_padded) {
            CUDA_CHECK(cudaMemcpyAsync(dst_final, dst_d, (size_t) C * (size_t) T * (size_t) B * sizeof(float),
                cudaMemcpyDeviceToDevice, stream));
        }
        return true;
    }

    const int64_t gx = (C + 31) / 32;
    const int64_t gy = (T + 31) / 32;
    const int64_t gz = B;
    if (gx > 2147483647LL || gy > 65535LL || gz > 65535LL) {
        return false;
    }

    const dim3 grid((unsigned) gx, (unsigned) gy, (unsigned) gz);
    const dim3 block(32, 8, 1);
    auto launch = [&](auto w_tag, auto round_tag) {
        using WType = decltype(w_tag);
        constexpr bool R = decltype(round_tag)::value;
        if (K == 4) {
            ple_conv1d_dw_silu_tiled_kernel<WType, 4, R><<<grid, block, 0, stream>>>(
                padded_d, (const WType *) w->data, dst_d, add0_d, add1_d, L_in, C, T, 4, (int) dil);
        } else {
            ple_conv1d_dw_silu_tiled_kernel<WType, 0, R><<<grid, block, 0, stream>>>(
                padded_d, (const WType *) w->data, dst_d, add0_d, add1_d, L_in, C, T, (int) K, (int) dil);
        }
    };
    if (w->type == GGML_TYPE_BF16) {
        if (round_bf16) {
            launch(nv_bfloat16{}, std::true_type{});
        } else {
            launch(nv_bfloat16{}, std::false_type{});
        }
    } else {
        if (round_bf16) {
            launch(float{}, std::true_type{});
        } else {
            launch(float{}, std::false_type{});
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (overlaps_padded) {
        CUDA_CHECK(cudaMemcpyAsync(dst_final, dst_d, (size_t) C * (size_t) T * (size_t) B * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }
    return true;
}

static __global__ __launch_bounds__(256, 2) void ple_gate_norm_kernel(
        const float * __restrict__ query,
        const float * __restrict__ key,
        const float * __restrict__ value,
        const float * __restrict__ w_key,
        const float * __restrict__ w_conv,
        float * __restrict__ dst_gated,
        float * __restrict__ dst_norm,
        const int n_embd,
        const int hc,
        const float eps_key,
        const float eps_conv,
        const float scale,
        const float clamp_min,
        const float clamp_max) {
    const int bid  = (int) blockIdx.x;
    const int tok  = bid / hc;
    const int s    = bid - tok * hc;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * q_row = query     + (size_t) bid * n_embd;
    const float * k_row = key       + (size_t) bid * n_embd;
    const float * v_row = value     + (size_t) tok * n_embd;
    const float * wk    = w_key     + (size_t) s   * n_embd;
    const float * wc    = w_conv    + (size_t) s   * n_embd;
    float *       dg    = dst_gated + (size_t) bid * n_embd;
    float *       dn    = dst_norm  + (size_t) bid * n_embd;

    float v_reg[8];
    float sum_k_sq = 0.0f;
    float sum_qk   = 0.0f;
    float sum_v_sq = 0.0f;

    if (n_embd <= 2048) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = j * 256 + tid;
            if (i < n_embd) {
                const float kv = k_row[i];
                const float qv = q_row[i];
                const float vv = v_row[i];
                v_reg[j] = vv;
                sum_k_sq = fmaf(kv, kv, sum_k_sq);
                sum_qk   = fmaf(qv * kv, wk[i], sum_qk);
                sum_v_sq = fmaf(vv, vv, sum_v_sq);
            }
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            const float kv = k_row[i];
            const float qv = q_row[i];
            const float vv = v_row[i];
            sum_k_sq = fmaf(kv, kv, sum_k_sq);
            sum_qk   = fmaf(qv * kv, wk[i], sum_qk);
            sum_v_sq = fmaf(vv, vv, sum_v_sq);
        }
    }

    sum_k_sq = warp_reduce_sum(sum_k_sq);
    sum_qk   = warp_reduce_sum(sum_qk);
    sum_v_sq = warp_reduce_sum(sum_v_sq);

    __shared__ float s_buf[3][8];
    __shared__ float s_out[2]; // [gate, inv_rms_g]
    if (lane == 0) {
        s_buf[0][warp] = sum_k_sq;
        s_buf[1][warp] = sum_qk;
        s_buf[2][warp] = sum_v_sq;
    }
    __syncthreads();

    if (warp == 0) {
        float sk = (lane < 8) ? s_buf[0][lane] : 0.0f;
        float sq = (lane < 8) ? s_buf[1][lane] : 0.0f;
        float sv = (lane < 8) ? s_buf[2][lane] : 0.0f;
        sk = warp_reduce_sum(sk);
        sq = warp_reduce_sum(sq);
        sv = warp_reduce_sum(sv);
        if (lane == 0) {
            const float inv_n     = 1.0f / (float) n_embd;
            const float inv_rms_k = rsqrtf(sk * inv_n + eps_key);
            const float s_val     = (sq * inv_rms_k) * scale;
            const float mag       = sqrtf(fminf(fmaxf(fabsf(s_val), clamp_min), clamp_max));
            const float sgn       = (s_val > 0.0f) ? 1.0f : ((s_val < 0.0f) ? -1.0f : 0.0f);
            const float gate      = 1.0f / (1.0f + expf(-(sgn * mag)));
            const float inv_rms_g = rsqrtf((gate * gate * sv) * inv_n + eps_conv);
            s_out[0] = gate;
            s_out[1] = inv_rms_g;
        }
    }
    __syncthreads();

    const float gate      = s_out[0];
    const float inv_rms_g = s_out[1];
    if (n_embd <= 2048) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = j * 256 + tid;
            if (i < n_embd) {
                const float gv = v_reg[j] * gate;
                dg[i] = gv;
                dn[i] = gv * inv_rms_g * wc[i];
            }
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            const float gv = v_row[i] * gate;
            dg[i] = gv;
            dn[i] = gv * inv_rms_g * wc[i];
        }
    }
}

bool ggml_cuda_op_ple_gate_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * query,
        const ggml_tensor * key,
        const ggml_tensor * value,
        const ggml_tensor * w_key,
        const ggml_tensor * w_conv,
        ggml_tensor * dst_gated,
        ggml_tensor * dst_norm,
        float eps_key,
        float eps_conv,
        float scale,
        float clamp_min,
        float clamp_max) {
    if (!query || !key || !value || !w_key || !w_conv || !dst_gated || !dst_norm) {
        return false;
    }
    if (query->type != GGML_TYPE_F32 || key->type != GGML_TYPE_F32 || value->type != GGML_TYPE_F32 ||
            w_key->type != GGML_TYPE_F32 || w_conv->type != GGML_TYPE_F32 ||
            dst_gated->type != GGML_TYPE_F32 || dst_norm->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(query) || !ggml_is_contiguous(key) || !ggml_is_contiguous(value) ||
            !ggml_is_contiguous(w_key) || !ggml_is_contiguous(w_conv) ||
            !ggml_is_contiguous(dst_gated) || !ggml_is_contiguous(dst_norm)) {
        return false;
    }
    const int64_t n_embd = query->ne[0];
    const int64_t hc     = query->ne[1];
    const int64_t nt     = query->ne[2];
    if (n_embd < 1 || hc < 1 || nt < 1 || query->ne[3] != 1 ||
            ggml_nelements(key) != n_embd * hc * nt ||
            ggml_nelements(value) != n_embd * nt ||
            ggml_nelements(w_key) != n_embd * hc ||
            ggml_nelements(w_conv) != n_embd * hc ||
            ggml_nelements(dst_gated) != n_embd * hc * nt ||
            ggml_nelements(dst_norm) != n_embd * hc * nt) {
        return false;
    }
    const int64_t n_blocks = hc * nt;
    if (n_blocks > 2147483647LL) {
        return false;
    }
    ple_gate_norm_kernel<<<(unsigned) n_blocks, 256, 0, ctx.stream()>>>(
        (const float *) query->data,
        (const float *) key->data,
        (const float *) value->data,
        (const float *) w_key->data,
        (const float *) w_conv->data,
        (float *) dst_gated->data,
        (float *) dst_norm->data,
        (int) n_embd, (int) hc,
        eps_key, eps_conv, scale, clamp_min, clamp_max);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace {

constexpr int NC_HC_BLOCK = 512;
constexpr int NC_HC_MAX_ITERS = 16; // supports n_embd <= 8192
constexpr int NC_HC_V4_BLOCK = 256;
constexpr int NC_HC_V4_MAX_ITERS = 8; // 256 * 8 * 4 = 8192

template <int BLOCK>
static __device__ __forceinline__ float nc_hc_block_reduce_sum(float val) {
    val = warp_reduce_sum(val);
    __shared__ float smem[BLOCK / WARP_SIZE];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < (BLOCK / WARP_SIZE)) ? smem[lane] : 0.0f;
        wv = warp_reduce_sum(wv);
        if (lane == 0) {
            smem[0] = wv;
        }
    }
    __syncthreads();
    return smem[0];
}

template <int BLOCK>
static __device__ __forceinline__ float2 nc_hc_block_reduce_sum2(float v0, float v1) {
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    __shared__ float2 smem[BLOCK / WARP_SIZE];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        smem[warp] = make_float2(v0, v1);
    }
    __syncthreads();
    if (warp == 0) {
        float2 wv = (lane < (BLOCK / WARP_SIZE)) ? smem[lane] : make_float2(0.0f, 0.0f);
        wv.x = warp_reduce_sum(wv.x);
        wv.y = warp_reduce_sum(wv.y);
        if (lane == 0) {
            smem[0] = wv;
        }
    }
    __syncthreads();
    return smem[0];
}

__global__ __launch_bounds__(NC_HC_BLOCK, 2) void nemochonk_hc3_read_rms_kernel(
        const float * __restrict__ w_read,
        const float * streams,
        const float * __restrict__ norm_w,
        float * dst,
        int n_embd,
        float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float w0 = w_read[0];
    const float w1 = w_read[1];
    const float w2 = w_read[2];

    const float * s_base = streams + (size_t) t * n_embd * 3;
    float * d_base = dst + (size_t) t * n_embd;

    float vals[NC_HC_MAX_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < NC_HC_MAX_ITERS; ++k) {
        const int c = tid + k * NC_HC_BLOCK;
        if (c < n_embd) {
            const float * sc = s_base + c * 3;
            const float v = fmaf(w0, sc[0], fmaf(w1, sc[1], w2 * sc[2]));
            vals[k] = v;
            sq = fmaf(v, v, sq);
        }
    }
    const float inv_rms = rsqrtf(nc_hc_block_reduce_sum<NC_HC_BLOCK>(sq) / (float) n_embd + eps);
#pragma unroll
    for (int k = 0; k < NC_HC_MAX_ITERS; ++k) {
        const int c = tid + k * NC_HC_BLOCK;
        if (c < n_embd) {
            d_base[c] = vals[k] * inv_rms * norm_w[c];
        }
    }
}

__global__ __launch_bounds__(NC_HC_V4_BLOCK, 4) void nemochonk_hc3_read_rms_vec4_kernel(
        const float * __restrict__ w_read,
        const float * streams,
        const float * __restrict__ norm_w,
        float * dst,
        int n_embd,
        float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec4 = n_embd >> 2;
    const float w0 = w_read[0];
    const float w1 = w_read[1];
    const float w2 = w_read[2];

    const float4 * s4 = reinterpret_cast<const float4 *>(streams + (size_t) t * n_embd * 3);
    const float4 * nw4 = reinterpret_cast<const float4 *>(norm_w);
    float4 * d4 = reinterpret_cast<float4 *>(dst + (size_t) t * n_embd);

    float4 vals[NC_HC_V4_MAX_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < NC_HC_V4_MAX_ITERS; ++k) {
        const int vi = tid + k * NC_HC_V4_BLOCK;
        if (vi < n_vec4) {
            const float4 a = s4[vi * 3 + 0];
            const float4 b = s4[vi * 3 + 1];
            const float4 c = s4[vi * 3 + 2];
            const float v0 = fmaf(w0, a.x, fmaf(w1, a.y, w2 * a.z));
            const float v1 = fmaf(w0, a.w, fmaf(w1, b.x, w2 * b.y));
            const float v2 = fmaf(w0, b.z, fmaf(w1, b.w, w2 * c.x));
            const float v3 = fmaf(w0, c.y, fmaf(w1, c.z, w2 * c.w));
            vals[k] = make_float4(v0, v1, v2, v3);
            sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
        }
    }
    const float inv_rms = rsqrtf(nc_hc_block_reduce_sum<NC_HC_V4_BLOCK>(sq) / (float) n_embd + eps);
#pragma unroll
    for (int k = 0; k < NC_HC_V4_MAX_ITERS; ++k) {
        const int vi = tid + k * NC_HC_V4_BLOCK;
        if (vi < n_vec4) {
            const float4 nw = nw4[vi];
            const float4 v  = vals[k];
            d4[vi] = make_float4(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
                                 v.z * inv_rms * nw.z, v.w * inv_rms * nw.w);
        }
    }
}

__global__ __launch_bounds__(256, 4) void nemochonk_hc3_write_only_kernel(
        const float * __restrict__ mix,
        const float * __restrict__ w_write,
        const float * streams_in,
        const float * __restrict__ update,
        float * streams_out,
        int total_cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= total_cols) {
        return;
    }
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0  = w_write[0], w1 = w_write[1], w2 = w_write[2];

    const float * si = streams_in + (size_t) col * 3;
    const float x0 = si[0];
    const float x1 = si[1];
    const float x2 = si[2];
    const float u  = update[col];

    const float y0 = fmaf(m00, x0, fmaf(m01, x1, fmaf(m02, x2, w0 * u)));
    const float y1 = fmaf(m10, x0, fmaf(m11, x1, fmaf(m12, x2, w1 * u)));
    const float y2 = fmaf(m20, x0, fmaf(m21, x1, fmaf(m22, x2, w2 * u)));

    float * so = streams_out + (size_t) col * 3;
    so[0] = y0;
    so[1] = y1;
    so[2] = y2;
}

__global__ __launch_bounds__(256, 4) void nemochonk_hc3_write_only_vec4_kernel(
        const float * __restrict__ mix,
        const float * __restrict__ w_write,
        const float * streams_in,
        const float * __restrict__ update,
        float * streams_out,
        int total_vec4) {
    const int vi = blockIdx.x * blockDim.x + threadIdx.x;
    if (vi >= total_vec4) {
        return;
    }
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0  = w_write[0], w1 = w_write[1], w2 = w_write[2];

    const float4 * si4 = reinterpret_cast<const float4 *>(streams_in) + (size_t) vi * 3;
    const float4 a = si4[0];
    const float4 b = si4[1];
    const float4 c = si4[2];
    const float4 u = reinterpret_cast<const float4 *>(update)[vi];

    const float y00 = fmaf(m00, a.x, fmaf(m01, a.y, fmaf(m02, a.z, w0 * u.x)));
    const float y10 = fmaf(m10, a.x, fmaf(m11, a.y, fmaf(m12, a.z, w1 * u.x)));
    const float y20 = fmaf(m20, a.x, fmaf(m21, a.y, fmaf(m22, a.z, w2 * u.x)));

    const float y01 = fmaf(m00, a.w, fmaf(m01, b.x, fmaf(m02, b.y, w0 * u.y)));
    const float y11 = fmaf(m10, a.w, fmaf(m11, b.x, fmaf(m12, b.y, w1 * u.y)));
    const float y21 = fmaf(m20, a.w, fmaf(m21, b.x, fmaf(m22, b.y, w2 * u.y)));

    const float y02 = fmaf(m00, b.z, fmaf(m01, b.w, fmaf(m02, c.x, w0 * u.z)));
    const float y12 = fmaf(m10, b.z, fmaf(m11, b.w, fmaf(m12, c.x, w1 * u.z)));
    const float y22 = fmaf(m20, b.z, fmaf(m21, b.w, fmaf(m22, c.x, w2 * u.z)));

    const float y03 = fmaf(m00, c.y, fmaf(m01, c.z, fmaf(m02, c.w, w0 * u.w)));
    const float y13 = fmaf(m10, c.y, fmaf(m11, c.z, fmaf(m12, c.w, w1 * u.w)));
    const float y23 = fmaf(m20, c.y, fmaf(m21, c.z, fmaf(m22, c.w, w2 * u.w)));

    float4 * so4 = reinterpret_cast<float4 *>(streams_out) + (size_t) vi * 3;
    so4[0] = make_float4(y00, y10, y20, y01);
    so4[1] = make_float4(y11, y21, y02, y12);
    so4[2] = make_float4(y22, y03, y13, y23);
}

template <bool WRITE_STREAMS>
__global__ __launch_bounds__(NC_HC_BLOCK, 2) void nemochonk_hc3_write_read_rms_kernel(
        const float * __restrict__ mix,
        const float * __restrict__ w_write,
        const float * streams_in,
        const float * update,
        float * streams_out,
        const float * __restrict__ r_w,
        const float * __restrict__ norm_w,
        float * read_dst,
        int n_embd,
        float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0  = w_write[0], w1 = w_write[1], w2 = w_write[2];
    const float r0  = r_w[0],     r1 = r_w[1],     r2 = r_w[2];

    const float * si_base = streams_in  + (size_t) t * n_embd * 3;
    float       * so_base = WRITE_STREAMS ? (streams_out + (size_t) t * n_embd * 3) : nullptr;
    const float * u_base  = update      + (size_t) t * n_embd;
    float       * d_base  = read_dst    + (size_t) t * n_embd;

    float vals[NC_HC_MAX_ITERS];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < NC_HC_MAX_ITERS; ++k) {
        const int c = tid + k * NC_HC_BLOCK;
        if (c < n_embd) {
            const float * si = si_base + c * 3;
            const float x0 = si[0];
            const float x1 = si[1];
            const float x2 = si[2];
            const float u  = u_base[c];

            const float y0 = fmaf(m00, x0, fmaf(m01, x1, fmaf(m02, x2, w0 * u)));
            const float y1 = fmaf(m10, x0, fmaf(m11, x1, fmaf(m12, x2, w1 * u)));
            const float y2 = fmaf(m20, x0, fmaf(m21, x1, fmaf(m22, x2, w2 * u)));

            if constexpr (WRITE_STREAMS) {
                float * so = so_base + c * 3;
                so[0] = y0;
                so[1] = y1;
                so[2] = y2;
            }

            const float v = fmaf(r0, y0, fmaf(r1, y1, r2 * y2));
            vals[k] = v;
            sq = fmaf(v, v, sq);
        }
    }
    const float inv_rms = rsqrtf(nc_hc_block_reduce_sum<NC_HC_BLOCK>(sq) / (float) n_embd + eps);
#pragma unroll
    for (int k = 0; k < NC_HC_MAX_ITERS; ++k) {
        const int c = tid + k * NC_HC_BLOCK;
        if (c < n_embd) {
            d_base[c] = vals[k] * inv_rms * norm_w[c];
        }
    }
}

template <bool WRITE_STREAMS, bool ADD_U2 = false, bool DUAL_READ = false, int MAX_ITERS = NC_HC_V4_MAX_ITERS, int BLOCK = NC_HC_V4_BLOCK>
__global__ __launch_bounds__(BLOCK, BLOCK <= 256 ? 2 : 1) void nemochonk_hc3_write_read_rms_vec4_kernel(
        const float * __restrict__ mix,
        const float * __restrict__ w_write,
        const float * streams_in,
        const float * update,
        const float * update2,
        float * streams_out,
        const float * __restrict__ r_w,
        const float * __restrict__ norm_w,
        float * read_dst,
        const float * __restrict__ r_w2,
        const float * __restrict__ norm_w2,
        float * read_dst2,
        int n_embd,
        float eps,
        float eps2) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_vec4 = n_embd >> 2;

    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0  = w_write[0], w1 = w_write[1], w2 = w_write[2];
    const float r0  = r_w[0],     r1 = r_w[1],     r2 = r_w[2];
    const float q0  = DUAL_READ ? r_w2[0] : 0.0f;
    const float q1  = DUAL_READ ? r_w2[1] : 0.0f;
    const float q2  = DUAL_READ ? r_w2[2] : 0.0f;

    const float4 * si4  = reinterpret_cast<const float4 *>(streams_in + (size_t) t * n_embd * 3);
    float4       * so4  = WRITE_STREAMS ? reinterpret_cast<float4 *>(streams_out + (size_t) t * n_embd * 3) : nullptr;
    const float4 * u4   = reinterpret_cast<const float4 *>(update + (size_t) t * n_embd);
    const float4 * u24  = ADD_U2 ? reinterpret_cast<const float4 *>(update2 + (size_t) t * n_embd) : nullptr;
    const float4 * nw4  = reinterpret_cast<const float4 *>(norm_w);
    float4       * d4   = reinterpret_cast<float4 *>(read_dst + (size_t) t * n_embd);
    const float4 * nw24 = DUAL_READ ? reinterpret_cast<const float4 *>(norm_w2) : nullptr;
    float4       * d24  = DUAL_READ ? reinterpret_cast<float4 *>(read_dst2 + (size_t) t * n_embd) : nullptr;

    float4 vals[MAX_ITERS];
    float4 vals2[DUAL_READ ? MAX_ITERS : 1];
    float sq = 0.0f;
    float sq2 = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int vi = tid + k * BLOCK;
        if (vi < n_vec4) {
            const float4 a = si4[vi * 3 + 0];
            const float4 b = si4[vi * 3 + 1];
            const float4 c = si4[vi * 3 + 2];
            float4 u = u4[vi];
            if constexpr (ADD_U2) {
                const float4 ub = u24[vi];
                u.x += ub.x; u.y += ub.y; u.z += ub.z; u.w += ub.w;
            }

            const float y00 = fmaf(m00, a.x, fmaf(m01, a.y, fmaf(m02, a.z, w0 * u.x)));
            const float y10 = fmaf(m10, a.x, fmaf(m11, a.y, fmaf(m12, a.z, w1 * u.x)));
            const float y20 = fmaf(m20, a.x, fmaf(m21, a.y, fmaf(m22, a.z, w2 * u.x)));

            const float y01 = fmaf(m00, a.w, fmaf(m01, b.x, fmaf(m02, b.y, w0 * u.y)));
            const float y11 = fmaf(m10, a.w, fmaf(m11, b.x, fmaf(m12, b.y, w1 * u.y)));
            const float y21 = fmaf(m20, a.w, fmaf(m21, b.x, fmaf(m22, b.y, w2 * u.y)));

            const float y02 = fmaf(m00, b.z, fmaf(m01, b.w, fmaf(m02, c.x, w0 * u.z)));
            const float y12 = fmaf(m10, b.z, fmaf(m11, b.w, fmaf(m12, c.x, w1 * u.z)));
            const float y22 = fmaf(m20, b.z, fmaf(m21, b.w, fmaf(m22, c.x, w2 * u.z)));

            const float y03 = fmaf(m00, c.y, fmaf(m01, c.z, fmaf(m02, c.w, w0 * u.w)));
            const float y13 = fmaf(m10, c.y, fmaf(m11, c.z, fmaf(m12, c.w, w1 * u.w)));
            const float y23 = fmaf(m20, c.y, fmaf(m21, c.z, fmaf(m22, c.w, w2 * u.w)));

            if constexpr (WRITE_STREAMS) {
                so4[vi * 3 + 0] = make_float4(y00, y10, y20, y01);
                so4[vi * 3 + 1] = make_float4(y11, y21, y02, y12);
                so4[vi * 3 + 2] = make_float4(y22, y03, y13, y23);
            }

            const float v0 = fmaf(r0, y00, fmaf(r1, y10, r2 * y20));
            const float v1 = fmaf(r0, y01, fmaf(r1, y11, r2 * y21));
            const float v2 = fmaf(r0, y02, fmaf(r1, y12, r2 * y22));
            const float v3 = fmaf(r0, y03, fmaf(r1, y13, r2 * y23));
            vals[k] = make_float4(v0, v1, v2, v3);
            sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));

            if constexpr (DUAL_READ) {
                const float p0 = fmaf(q0, y00, fmaf(q1, y10, q2 * y20));
                const float p1 = fmaf(q0, y01, fmaf(q1, y11, q2 * y21));
                const float p2 = fmaf(q0, y02, fmaf(q1, y12, q2 * y22));
                const float p3 = fmaf(q0, y03, fmaf(q1, y13, q2 * y23));
                vals2[k] = make_float4(p0, p1, p2, p3);
                sq2 = fmaf(p0, p0, fmaf(p1, p1, fmaf(p2, p2, fmaf(p3, p3, sq2))));
            }
        }
    }
    float inv_rms = 0.0f;
    float inv_rms2 = 0.0f;
    if constexpr (DUAL_READ) {
        const float2 sqs = nc_hc_block_reduce_sum2<BLOCK>(sq, sq2);
        inv_rms  = rsqrtf(sqs.x / (float) n_embd + eps);
        inv_rms2 = rsqrtf(sqs.y / (float) n_embd + eps2);
    } else {
        inv_rms = rsqrtf(nc_hc_block_reduce_sum<BLOCK>(sq) / (float) n_embd + eps);
    }
#pragma unroll
    for (int k = 0; k < MAX_ITERS; ++k) {
        const int vi = tid + k * BLOCK;
        if (vi < n_vec4) {
            const float4 nw = nw4[vi];
            const float4 v  = vals[k];
            d4[vi] = make_float4(v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
                                 v.z * inv_rms * nw.z, v.w * inv_rms * nw.w);
            if constexpr (DUAL_READ) {
                const float4 nw2 = nw24[vi];
                const float4 v2  = vals2[k];
                d24[vi] = make_float4(v2.x * inv_rms2 * nw2.x, v2.y * inv_rms2 * nw2.y,
                                      v2.z * inv_rms2 * nw2.z, v2.w * inv_rms2 * nw2.w);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void relu_clamp_sqr_f32_vec4_kernel(
        const float4 * __restrict__ src,
        float4 * __restrict__ dst,
        int n_vec4,
        float limit,
        float inv_limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec4) {
        return;
    }
    const float4 v = src[i];
    auto fn = [limit, inv_limit](float x) {
        if (x <= 0.0f) return 0.0f;
        const float y = limit * tanhf(x * inv_limit);
        return y * y;
    };
    dst[i] = make_float4(fn(v.x), fn(v.y), fn(v.z), fn(v.w));
}

static inline bool nc_hc_aligned16(const void * p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

} // namespace

bool ggml_cuda_op_nemochonk_hc_read_rms(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_read,
        const ggml_tensor * streams,
        const ggml_tensor * norm_w,
        ggml_tensor * dst,
        float eps) {
    if (!w_read || !streams || !norm_w || !dst ||
            w_read->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
            norm_w->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w_read) || !ggml_is_contiguous(streams) ||
            !ggml_is_contiguous(norm_w) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    if (streams->ne[0] != 3 || w_read->ne[0] != 3 || ggml_nelements(w_read) != 3 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            streams->ne[1] != n_embd * n_tokens || streams->ne[2] != 1 || streams->ne[3] != 1 ||
            ggml_nelements(norm_w) != n_embd ||
            n_embd < 1 || n_embd > NC_HC_BLOCK * NC_HC_MAX_ITERS || n_tokens < 1 || n_tokens > 65535) {
        return false;
    }
    if ((n_embd & 3) == 0 && n_embd <= NC_HC_V4_BLOCK * NC_HC_V4_MAX_ITERS * 4 &&
            nc_hc_aligned16(streams->data) && nc_hc_aligned16(norm_w->data) && nc_hc_aligned16(dst->data)) {
        nemochonk_hc3_read_rms_vec4_kernel<<<(unsigned) n_tokens, NC_HC_V4_BLOCK, 0, ctx.stream()>>>(
            (const float *) w_read->data,
            (const float *) streams->data,
            (const float *) norm_w->data,
            (float *) dst->data,
            (int) n_embd, eps);
    } else {
        nemochonk_hc3_read_rms_kernel<<<(unsigned) n_tokens, NC_HC_BLOCK, 0, ctx.stream()>>>(
            (const float *) w_read->data,
            (const float *) streams->data,
            (const float *) norm_w->data,
            (float *) dst->data,
            (int) n_embd, eps);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_nemochonk_hc_write(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix,
        const ggml_tensor * w_write,
        const ggml_tensor * streams_in,
        const ggml_tensor * update,
        ggml_tensor * streams_out,
        const ggml_tensor * r_w,
        const ggml_tensor * norm_w,
        ggml_tensor * read_dst,
        float eps,
        const ggml_tensor * update2,
        const ggml_tensor * r_w2,
        const ggml_tensor * norm_w2,
        ggml_tensor * read_dst2,
        float eps2) {
    if (!mix || !w_write || !streams_in || !update || (streams_out == nullptr && read_dst == nullptr) ||
            mix->type != GGML_TYPE_F32 || w_write->type != GGML_TYPE_F32 ||
            streams_in->type != GGML_TYPE_F32 || update->type != GGML_TYPE_F32 ||
            (update2 != nullptr && (update2->type != GGML_TYPE_F32 || !ggml_is_contiguous(update2))) ||
            (streams_out != nullptr && streams_out->type != GGML_TYPE_F32) ||
            !ggml_is_contiguous(mix) || !ggml_is_contiguous(w_write) ||
            !ggml_is_contiguous(streams_in) || !ggml_is_contiguous(update) ||
            (streams_out != nullptr && !ggml_is_contiguous(streams_out))) {
        return false;
    }
    const int64_t total_cols = streams_in->ne[1];
    if (mix->ne[0] != 3 || mix->ne[1] != 3 || ggml_nelements(mix) != 9 ||
            ggml_nelements(w_write) != 3 ||
            streams_in->ne[0] != 3 || streams_in->ne[2] != 1 || streams_in->ne[3] != 1 ||
            (streams_out != nullptr && (streams_out->ne[0] != 3 || streams_out->ne[1] != total_cols ||
                streams_out->ne[2] != 1 || streams_out->ne[3] != 1)) ||
            ggml_nelements(update) != total_cols ||
            (update2 != nullptr && ggml_nelements(update2) != total_cols) || total_cols < 1) {
        return false;
    }
    if (read_dst != nullptr) {
        if (!r_w || !norm_w ||
                r_w->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 || read_dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(r_w) || !ggml_is_contiguous(norm_w) || !ggml_is_contiguous(read_dst) ||
                ggml_nelements(r_w) != 3 || read_dst->ne[2] != 1 || read_dst->ne[3] != 1) {
            return false;
        }
        const int64_t n_embd   = read_dst->ne[0];
        const int64_t n_tokens = read_dst->ne[1];
        if (n_embd * n_tokens != total_cols || ggml_nelements(norm_w) != n_embd ||
                n_embd < 1 || n_embd > NC_HC_BLOCK * NC_HC_MAX_ITERS || n_tokens < 1 || n_tokens > 65535) {
            return false;
        }
        const bool has_r2 = (read_dst2 != nullptr);
        if (has_r2) {
            if (!r_w2 || !norm_w2 ||
                    r_w2->type != GGML_TYPE_F32 || norm_w2->type != GGML_TYPE_F32 || read_dst2->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(r_w2) || !ggml_is_contiguous(norm_w2) || !ggml_is_contiguous(read_dst2) ||
                    ggml_nelements(r_w2) != 3 || read_dst2->ne[0] != n_embd || read_dst2->ne[1] != n_tokens ||
                    read_dst2->ne[2] != 1 || read_dst2->ne[3] != 1 || ggml_nelements(norm_w2) != n_embd) {
                return false;
            }
        }
        const bool use_vec4 = (n_embd & 3) == 0 && n_embd <= NC_HC_V4_BLOCK * NC_HC_V4_MAX_ITERS * 4 &&
            nc_hc_aligned16(streams_in->data) && nc_hc_aligned16(update->data) &&
            (update2 == nullptr || nc_hc_aligned16(update2->data)) &&
            (streams_out == nullptr || nc_hc_aligned16(streams_out->data)) &&
            nc_hc_aligned16(norm_w->data) && nc_hc_aligned16(read_dst->data) &&
            (!has_r2 || (nc_hc_aligned16(norm_w2->data) && nc_hc_aligned16(read_dst2->data)));
        if (!use_vec4 && (update2 != nullptr || has_r2)) {
            return false;
        }
        const float * u2_p  = update2 ? (const float *) update2->data : nullptr;
        const float * rw2_p = has_r2 ? (const float *) r_w2->data : nullptr;
        const float * nw2_p = has_r2 ? (const float *) norm_w2->data : nullptr;
        float       * d2_p  = has_r2 ? (float *) read_dst2->data : nullptr;
        if (streams_out != nullptr) {
            if (use_vec4) {
                const bool small_d = (n_embd <= 4096);
                auto launch_wr = [&](auto add_tag, auto dual_tag) {
                    constexpr bool AU = decltype(add_tag)::value;
                    constexpr bool DR = decltype(dual_tag)::value;
                    if (small_d) {
                        nemochonk_hc3_write_read_rms_vec4_kernel<true, AU, DR, 4><<<(unsigned) n_tokens, NC_HC_V4_BLOCK, 0, ctx.stream()>>>(
                            (const float *) mix->data, (const float *) w_write->data,
                            (const float *) streams_in->data, (const float *) update->data, u2_p,
                            (float *) streams_out->data, (const float *) r_w->data,
                            (const float *) norm_w->data, (float *) read_dst->data,
                            rw2_p, nw2_p, d2_p, (int) n_embd, eps, eps2);
                    } else {
                        nemochonk_hc3_write_read_rms_vec4_kernel<true, AU, DR, NC_HC_V4_MAX_ITERS><<<(unsigned) n_tokens, NC_HC_V4_BLOCK, 0, ctx.stream()>>>(
                            (const float *) mix->data, (const float *) w_write->data,
                            (const float *) streams_in->data, (const float *) update->data, u2_p,
                            (float *) streams_out->data, (const float *) r_w->data,
                            (const float *) norm_w->data, (float *) read_dst->data,
                            rw2_p, nw2_p, d2_p, (int) n_embd, eps, eps2);
                    }
                };
                if (update2 != nullptr) {
                    if (has_r2) { launch_wr(std::true_type{}, std::true_type{}); }
                    else        { launch_wr(std::true_type{}, std::false_type{}); }
                } else {
                    if (has_r2) { launch_wr(std::false_type{}, std::true_type{}); }
                    else        { launch_wr(std::false_type{}, std::false_type{}); }
                }
            } else {
                nemochonk_hc3_write_read_rms_kernel<true><<<(unsigned) n_tokens, NC_HC_BLOCK, 0, ctx.stream()>>>(
                    (const float *) mix->data, (const float *) w_write->data,
                    (const float *) streams_in->data, (const float *) update->data,
                    (float *) streams_out->data, (const float *) r_w->data,
                    (const float *) norm_w->data, (float *) read_dst->data, (int) n_embd, eps);
            }
        } else {
            if (use_vec4 && !has_r2) {
                if (update2 != nullptr) {
                    nemochonk_hc3_write_read_rms_vec4_kernel<false, true, false><<<(unsigned) n_tokens, NC_HC_V4_BLOCK, 0, ctx.stream()>>>(
                        (const float *) mix->data, (const float *) w_write->data,
                        (const float *) streams_in->data, (const float *) update->data, u2_p,
                        nullptr, (const float *) r_w->data,
                        (const float *) norm_w->data, (float *) read_dst->data,
                        nullptr, nullptr, nullptr, (int) n_embd, eps, 0.0f);
                } else {
                    nemochonk_hc3_write_read_rms_vec4_kernel<false, false, false><<<(unsigned) n_tokens, NC_HC_V4_BLOCK, 0, ctx.stream()>>>(
                        (const float *) mix->data, (const float *) w_write->data,
                        (const float *) streams_in->data, (const float *) update->data, nullptr,
                        nullptr, (const float *) r_w->data,
                        (const float *) norm_w->data, (float *) read_dst->data,
                        nullptr, nullptr, nullptr, (int) n_embd, eps, 0.0f);
                }
            } else if (!has_r2 && update2 == nullptr) {
                nemochonk_hc3_write_read_rms_kernel<false><<<(unsigned) n_tokens, NC_HC_BLOCK, 0, ctx.stream()>>>(
                    (const float *) mix->data, (const float *) w_write->data,
                    (const float *) streams_in->data, (const float *) update->data,
                    nullptr, (const float *) r_w->data,
                    (const float *) norm_w->data, (float *) read_dst->data, (int) n_embd, eps);
            } else {
                return false;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (update2 != nullptr || read_dst2 != nullptr) {
        return false;
    }
    if ((total_cols & 3) == 0 &&
            nc_hc_aligned16(streams_in->data) && nc_hc_aligned16(update->data) && nc_hc_aligned16(streams_out->data)) {
        const int64_t total_vec4 = total_cols >> 2;
        const int64_t blocks = (total_vec4 + 255) / 256;
        if (blocks > 2147483647LL) {
            return false;
        }
        nemochonk_hc3_write_only_vec4_kernel<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(
            (const float *) mix->data, (const float *) w_write->data,
            (const float *) streams_in->data, (const float *) update->data,
            (float *) streams_out->data, (int) total_vec4);
    } else {
        const int64_t blocks = (total_cols + 255) / 256;
        if (blocks > 2147483647LL) {
            return false;
        }
        nemochonk_hc3_write_only_kernel<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(
            (const float *) mix->data, (const float *) w_write->data,
            (const float *) streams_in->data, (const float *) update->data,
            (float *) streams_out->data, (int) total_cols);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace {

static constexpr int NC_GDP_MAX_T = 8;
static constexpr int NC_GDP_MAX_K = 8;

struct nc_conv3_slots_arg {
    float * dst[NC_GDP_MAX_K];
    int     s_idx[NC_GDP_MAX_K];
    int     n_slots;
};

template <int T>
__global__ __launch_bounds__(256, 4) void nemochonk_gdp_conv3_silu_kernel(
        const float * __restrict__ q_raw,
        const float * __restrict__ k_raw,
        const float * __restrict__ v_raw,
        const float * state_in,
        const float * cache_base,
        const int32_t * __restrict__ cache_rows,
        int64_t cache_row_stride,
        const float * __restrict__ conv_w,
        nc_conv3_slots_arg slots,
        float * __restrict__ mixed_out,
        int c_q,
        int c_qk,
        int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const float * si = (cache_rows != nullptr)
        ? (cache_base + (int64_t) cache_rows[0] * cache_row_stride + (size_t) c * 3)
        : (state_in + (size_t) c * 3);

    float buf[3 + T];
    buf[0] = si[0];
    buf[1] = si[1];
    buf[2] = si[2];

    if (c < c_q) {
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            buf[3 + ti] = q_raw[(size_t) ti * c_q + c];
        }
    } else if (c < c_qk) {
        const int ck  = c - c_q;
        const int n_k = c_qk - c_q;
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            buf[3 + ti] = k_raw[(size_t) ti * n_k + ck];
        }
    } else {
        const int cv  = c - c_qk;
        const int n_v = channels - c_qk;
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            buf[3 + ti] = v_raw[(size_t) ti * n_v + cv];
        }
    }

    for (int m = 0; m < slots.n_slots; ++m) {
        float * so = slots.dst[m] + (size_t) c * 3;
        const int s = slots.s_idx[m];
        so[0] = buf[s + 0];
        so[1] = buf[s + 1];
        so[2] = buf[s + 2];
    }

    const float4 w = reinterpret_cast<const float4 *>(conv_w)[c];
#pragma unroll
    for (int ti = 0; ti < T; ++ti) {
        const float acc = fmaf(w.x, buf[ti + 0], fmaf(w.y, buf[ti + 1], fmaf(w.z, buf[ti + 2], w.w * buf[ti + 3])));
        mixed_out[(size_t) ti * channels + c] = acc / (1.0f + expf(-acc));
    }
}

template <int T>
__global__ __launch_bounds__(128, 8) void nemochonk_gdp_alpha_beta_bf16_kernel(
        const nv_bfloat16 * __restrict__ w_beta,
        const nv_bfloat16 * __restrict__ w_alpha,
        const float * __restrict__ x,
        const float * __restrict__ dt_b,
        const float * __restrict__ ssm_a,
        float * __restrict__ beta_out,
        float * __restrict__ g_out,
        int n_embd,
        int n_beta,
        int n_alpha,
        bool has_clamp,
        float clamp_min,
        float clamp_max) {
    const int bid = blockIdx.x;
    const bool is_alpha = (bid < n_alpha);
    const int row = is_alpha ? bid : (bid - n_alpha);
    const nv_bfloat16 * w_row = (is_alpha ? w_alpha : w_beta) + (size_t) row * n_embd;

    const int n_vec8 = n_embd >> 3;
    const int n_vec4 = n_embd >> 2;
    const uint4  * w8 = reinterpret_cast<const uint4 *>(w_row);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);

    float sum[T];
#pragma unroll
    for (int ti = 0; ti < T; ++ti) {
        sum[ti] = 0.0f;
    }

    for (int i = threadIdx.x; i < n_vec8; i += 128) {
        const uint4  wv = w8[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&wv.w));
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            const float4 xa = x4[(size_t) ti * n_vec4 + i * 2 + 0];
            const float4 xb = x4[(size_t) ti * n_vec4 + i * 2 + 1];
            float s = sum[ti];
            s = fmaf(f0.x, xa.x, s);
            s = fmaf(f0.y, xa.y, s);
            s = fmaf(f1.x, xa.z, s);
            s = fmaf(f1.y, xa.w, s);
            s = fmaf(f2.x, xb.x, s);
            s = fmaf(f2.y, xb.y, s);
            s = fmaf(f3.x, xb.z, s);
            s = fmaf(f3.y, xb.w, s);
            sum[ti] = s;
        }
    }

    __shared__ float smem[4 * T];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int ti = 0; ti < T; ++ti) {
        sum[ti] = warp_reduce_sum(sum[ti]);
        if (lane == 0) {
            smem[ti * 4 + warp] = sum[ti];
        }
    }
    __syncthreads();
    if (warp == 0) {
        const float dt_val = (is_alpha && lane == 0) ? dt_b[row]  : 0.0f;
        const float a_val  = (is_alpha && lane == 0) ? ssm_a[row] : 0.0f;
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            float tot = (lane < 4) ? smem[ti * 4 + lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) {
                if (is_alpha) {
                    float v = tot + dt_val;
                    v = (v > 20.0f) ? v : log1pf(expf(v));
                    v *= a_val;
                    if (has_clamp) {
                        v = fminf(clamp_max, fmaxf(clamp_min, v));
                    }
                    g_out[(size_t) ti * n_alpha + row] = v;
                } else {
                    beta_out[(size_t) ti * n_beta + row] = 1.0f / (1.0f + expf(-tot));
                }
            }
        }
    }
}

#if !defined(GGML_USE_HIP)
struct nc_gdp_rms_scratch {
    float        * head_sq  = nullptr;
    unsigned int * head_cnt = nullptr;
};

static nc_gdp_rms_scratch nc_gdp_get_scratch(int device, int stream_no, cudaStream_t stream) {
    static std::mutex mtx;
    static nc_gdp_rms_scratch table[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];
    std::lock_guard<std::mutex> lock(mtx);
    auto & e = table[device][stream_no];
    if (e.head_sq == nullptr) {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            return {};
        }
        ggml_cuda_set_device(device);
        void * p = nullptr;
        constexpr size_t n_sq  = 128 * NC_GDP_MAX_T;
        constexpr size_t n_cnt = 128;
        const size_t nbytes = n_sq * sizeof(float) + n_cnt * sizeof(unsigned int);
        CUDA_CHECK(cudaMalloc(&p, nbytes));
        CUDA_CHECK(cudaMemset(p, 0, nbytes));
        e.head_sq  = static_cast<float *>(p);
        e.head_cnt = reinterpret_cast<unsigned int *>(e.head_sq + n_sq);
    }
    return e;
}

template <int T>
__global__ __launch_bounds__(128, 4) void nemochonk_gdp_rect128x64_r3_kernel(
        const float * __restrict__ mixed,
        const float * __restrict__ g_in,
        const float * __restrict__ beta_in,
        const float * __restrict__ g_raw,
        const float * __restrict__ ssm_norm,
        const float * state_in,
        const float * cache_base,
        const int32_t * __restrict__ cache_rows,
        int64_t cache_row_stride,
        float * state_out_base,
        int64_t state_slot_stride,
        int n_written,
        float * __restrict__ dst,
        float * head_sq,
        unsigned int * head_cnt,
        int H,
        float eps_l2,
        float eps_rms) {
    // Grid: (H, 4), Block: (32, 4). Each warp owns 4 columns of v=64; 4 warps/CTA x 4 CTAs = 64 cols.
    const int h    = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col0 = blockIdx.y * 16 + warp * 4;

    const size_t head_col_offs = (size_t) h * (128 * 128) + (size_t) col0 * 128;
    const float * s_in_ptr = (cache_rows != nullptr)
        ? (cache_base + (int64_t) cache_rows[0] * cache_row_stride + head_col_offs)
        : (state_in + head_col_offs);

    // State layout is [128, 128, H]: col c has 128 contiguous floats at head_state + c * 128.
    // Columns [64..127] are permanently zero (v is zero-padded from 64 to 128), so only [0..63] are touched.
    float s[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[c][r] = s_in_ptr[c * 128 + r * 32 + lane];
        }
    }

    auto load_l2_norm = [&](const float * src, float (&vec)[4]) {
        float sq = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float val = src[r * 32 + lane];
            vec[r] = val;
            sq = fmaf(val, val, sq);
        }
        sq = warp_reduce_sum(sq);
        const float inv = rsqrtf(sq + eps_l2);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            vec[r] *= inv;
        }
    };

    const int hd        = H * 128;
    const int hv        = H * 64;
    const int mixed_tok = H * 704;
    const int beta_tok  = 3 * H;
    constexpr float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    float w_sq[T];
    for (int ti = 0; ti < T; ++ti) {
        const float * mixed_t = mixed + (size_t) ti * mixed_tok;
        const float * q_src   = mixed_t + (size_t) h * 128;
        const float * k0_src  = mixed_t + (size_t) hd + (size_t) h * 128;
        const float * v0_src  = mixed_t + (size_t) hd * 4 + (size_t) h * 64;
        const float * beta_t  = beta_in + (size_t) ti * beta_tok;

        float k_reg[4];
        const float decay0 = expf(g_in[(size_t) ti * H + h]);

        // Step 0: apply decay0 and Householder update 0
        {
            load_l2_norm(k0_src, k_reg);
            const float b0 = beta_t[h];
            float kv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] = fmaf(s[c][r], k_reg[r], kv[c]);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] += __shfl_xor_sync(0xffffffffu, kv[c], o);
                }
            }
            float delta[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                delta[c] = (v0_src[col0 + c] - decay0 * kv[c]) * b0;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[c][r] = fmaf(k_reg[r], delta[c], decay0 * s[c][r]);
                }
            }
        }

        // Step 1: Householder update 1 (decay = 1.0f)
        {
            load_l2_norm(k0_src + hd, k_reg);
            const float b1 = beta_t[H + h];
            const float * v1_src = v0_src + hv;
            float kv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] = fmaf(s[c][r], k_reg[r], kv[c]);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] += __shfl_xor_sync(0xffffffffu, kv[c], o);
                }
            }
            float delta[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                delta[c] = (v1_src[col0 + c] - kv[c]) * b1;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[c][r] = fmaf(k_reg[r], delta[c], s[c][r]);
                }
            }
        }

        // Step 2: Householder update 2 + query readout (scale = 1 / sqrt(128))
        float out[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        {
            load_l2_norm(k0_src + 2 * hd, k_reg);
            float q_reg[4];
            load_l2_norm(q_src, q_reg);
            const float b2 = beta_t[2 * H + h];
            const float * v2_src = v0_src + 2 * hv;
            float kv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] = fmaf(s[c][r], k_reg[r], kv[c]);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    kv[c] += __shfl_xor_sync(0xffffffffu, kv[c], o);
                }
            }
            float delta[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                delta[c] = (v2_src[col0 + c] - kv[c]) * b2;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s[c][r] = fmaf(k_reg[r], delta[c], s[c][r]);
                    out[c]  = fmaf(s[c][r], q_reg[r], out[c]);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    out[c] += __shfl_xor_sync(0xffffffffu, out[c], o);
                }
            }
        }

        // Write snapshot slot for this logical token boundary if within last n_written tokens
        const int target_slot = T - 1 - ti;
        if (target_slot < n_written) {
            float * s_out_ptr = state_out_base + (int64_t) target_slot * state_slot_stride + head_col_offs;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_out_ptr[c * 128 + r * 32 + lane] = s[c][r];
                }
            }
        }

        if (lane == 0) {
            float sq_t = 0.0f;
            const size_t tok_base = (size_t) ti * hv + (size_t) h * 64 + col0;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const size_t idx = tok_base + c;
                const float gv = g_raw[idx];
                const float og = (out[c] * scale) * (gv / (1.0f + expf(-gv)));
                dst[idx] = og;
                sq_t = fmaf(og, og, sq_t);
            }
            w_sq[ti] = sq_t;
        }
    }

    // Fused epilogue across all T tokens: out = rms_norm(out * scale * silu(g_raw)) * ssm_norm
    __shared__ float sh_sq[4 * T];
    __shared__ bool  sh_is_last;

    if (lane == 0) {
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            sh_sq[ti * 4 + warp] = w_sq[ti];
        }
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            const float cta_sq = sh_sq[ti * 4 + 0] + sh_sq[ti * 4 + 1] + sh_sq[ti * 4 + 2] + sh_sq[ti * 4 + 3];
            atomicAdd(head_sq + ti * H + h, cta_sq);
        }
        __threadfence();
        sh_is_last = (atomicInc(head_cnt + h, 3u) == 3u);
    }
    __syncthreads();

    if (sh_is_last && warp == 0) {
        const int h_base = h * 64;
        const int c0 = lane;
        const int c1 = lane + 32;
        const float sn0 = ssm_norm[h_base + c0];
        const float sn1 = ssm_norm[h_base + c1];
#pragma unroll
        for (int ti = 0; ti < T; ++ti) {
            const float tot_sq = __ldcg(head_sq + ti * H + h);
            if (lane == 0) {
                head_sq[ti * H + h] = 0.0f;
            }
            const float inv_rms = rsqrtf(tot_sq * (1.0f / 64.0f) + eps_rms);
            const size_t base = (size_t) ti * hv + (size_t) h_base;
            const float v0 = __ldcg(dst + base + c0);
            const float v1 = __ldcg(dst + base + c1);
            dst[base + c0] = v0 * inv_rms * sn0;
            dst[base + c1] = v1 * inv_rms * sn1;
        }
    }
}
#endif

} // namespace

bool ggml_cuda_op_nemochonk_gdp_conv3_silu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q_raw,
        const ggml_tensor * k_raw,
        const ggml_tensor * v_raw,
        const ggml_tensor * state_in,
        const ggml_tensor * conv_w,
        ggml_tensor * const * state_outs,
        const int * state_s_idx,
        int n_state_slots,
        ggml_tensor * mixed_out,
        const float * state_cache_base,
        const int32_t * state_cache_rows,
        int64_t state_cache_row_stride) {
    if (!q_raw || !k_raw || !v_raw || !state_in || !conv_w || !state_outs || !state_s_idx || !mixed_out ||
            n_state_slots < 1 || n_state_slots > NC_GDP_MAX_K ||
            q_raw->type != GGML_TYPE_F32 || k_raw->type != GGML_TYPE_F32 || v_raw->type != GGML_TYPE_F32 ||
            state_in->type != GGML_TYPE_F32 || conv_w->type != GGML_TYPE_F32 || mixed_out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(q_raw) || !ggml_is_contiguous(k_raw) || !ggml_is_contiguous(v_raw) ||
            !ggml_is_contiguous(state_in) || !ggml_is_contiguous(conv_w) || !ggml_is_contiguous(mixed_out) ||
            !nc_hc_aligned16(conv_w->data)) {
        return false;
    }
    const int64_t T = q_raw->ne[1];
    if (T < 1 || T > NC_GDP_MAX_T ||
            k_raw->ne[1] != T || v_raw->ne[1] != T ||
            q_raw->ne[2] != 1 || q_raw->ne[3] != 1 ||
            k_raw->ne[2] != 1 || k_raw->ne[3] != 1 ||
            v_raw->ne[2] != 1 || v_raw->ne[3] != 1) {
        return false;
    }
    const int64_t c_q = q_raw->ne[0];
    const int64_t c_k = k_raw->ne[0];
    const int64_t c_v = v_raw->ne[0];
    const int64_t channels = c_q + c_k + c_v;
    if (conv_w->ne[0] != 4 || conv_w->ne[1] != channels ||
            ggml_nelements(state_in) != 3 * channels ||
            mixed_out->ne[0] != channels || mixed_out->ne[1] != T ||
            ggml_nelements(mixed_out) != channels * T || channels < 1) {
        return false;
    }
    nc_conv3_slots_arg slots {};
    slots.n_slots = n_state_slots;
    for (int m = 0; m < n_state_slots; ++m) {
        if (!state_outs[m] || state_outs[m]->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(state_outs[m]) ||
                ggml_nelements(state_outs[m]) != 3 * channels ||
                state_s_idx[m] < 0 || state_s_idx[m] > (int) T) {
            return false;
        }
        slots.dst[m]   = (float *) state_outs[m]->data;
        slots.s_idx[m] = state_s_idx[m];
    }
    const int64_t blocks = (channels + 255) / 256;
    auto launch = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        nemochonk_gdp_conv3_silu_kernel<TT><<<(unsigned) blocks, 256, 0, ctx.stream()>>>(
            (const float *) q_raw->data,
            (const float *) k_raw->data,
            (const float *) v_raw->data,
            (const float *) state_in->data,
            state_cache_base, state_cache_rows, state_cache_row_stride,
            (const float *) conv_w->data,
            slots,
            (float *) mixed_out->data,
            (int) c_q, (int) (c_q + c_k), (int) channels);
    };
    switch ((int) T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_nemochonk_gdp_alpha_beta_bf16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_beta,
        const ggml_tensor * w_alpha,
        const ggml_tensor * x,
        const ggml_tensor * dt_b,
        const ggml_tensor * ssm_a,
        ggml_tensor * beta_out,
        ggml_tensor * g_out,
        bool has_clamp,
        float clamp_min,
        float clamp_max) {
    if (!w_beta || !w_alpha || !x || !dt_b || !ssm_a || !beta_out || !g_out ||
            w_beta->type != GGML_TYPE_BF16 || w_alpha->type != GGML_TYPE_BF16 ||
            x->type != GGML_TYPE_F32 || dt_b->type != GGML_TYPE_F32 || ssm_a->type != GGML_TYPE_F32 ||
            beta_out->type != GGML_TYPE_F32 || g_out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w_beta) || !ggml_is_contiguous(w_alpha) || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(dt_b) || !ggml_is_contiguous(ssm_a) ||
            !ggml_is_contiguous(beta_out) || !ggml_is_contiguous(g_out)) {
        return false;
    }
    const int64_t n_embd  = w_beta->ne[0];
    const int64_t n_beta  = w_beta->ne[1];
    const int64_t n_alpha = w_alpha->ne[1];
    const int64_t T       = x->ne[1];
    if (T < 1 || T > NC_GDP_MAX_T || x->ne[0] != n_embd || x->ne[2] != 1 || x->ne[3] != 1 ||
            w_alpha->ne[0] != n_embd || (n_embd & 7) != 0 ||
            ggml_nelements(dt_b) != n_alpha || ggml_nelements(ssm_a) != n_alpha ||
            beta_out->ne[0] != n_beta || beta_out->ne[1] != T || ggml_nelements(beta_out) != n_beta * T ||
            g_out->ne[0] != n_alpha || g_out->ne[1] != T || ggml_nelements(g_out) != n_alpha * T ||
            !nc_hc_aligned16(w_beta->data) || !nc_hc_aligned16(w_alpha->data) || !nc_hc_aligned16(x->data)) {
        return false;
    }
    auto launch = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        nemochonk_gdp_alpha_beta_bf16_kernel<TT><<<(unsigned) (n_alpha + n_beta), 128, 0, ctx.stream()>>>(
            (const nv_bfloat16 *) w_beta->data,
            (const nv_bfloat16 *) w_alpha->data,
            (const float *) x->data,
            (const float *) dt_b->data,
            (const float *) ssm_a->data,
            (float *) beta_out->data,
            (float *) g_out->data,
            (int) n_embd, (int) n_beta, (int) n_alpha,
            has_clamp, clamp_min, clamp_max);
    };
    switch ((int) T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_op_nemochonk_gdp_rect128x64_r3(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mixed,
        const ggml_tensor * g,
        const ggml_tensor * beta,
        const ggml_tensor * g_raw,
        const ggml_tensor * ssm_norm,
        const ggml_tensor * state_in,
        ggml_tensor * state_dst,
        ggml_tensor * dst,
        int H,
        int T,
        int n_written,
        float eps_l2,
        float eps_rms,
        const float * state_cache_base,
        const int32_t * state_cache_rows,
        int64_t state_cache_row_stride) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, mixed, g, beta, g_raw, ssm_norm, state_in, state_dst, dst, H, T, n_written, eps_l2, eps_rms,
                     state_cache_base, state_cache_rows, state_cache_row_stride);
    return false;
#else
    if (!mixed || !g || !beta || !g_raw || !ssm_norm || !state_in || !state_dst || !dst ||
            H < 1 || H > 128 || T < 1 || T > NC_GDP_MAX_T || n_written < 1 || n_written > T ||
            mixed->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 ||
            g_raw->type != GGML_TYPE_F32 || ssm_norm->type != GGML_TYPE_F32 ||
            state_in->type != GGML_TYPE_F32 || state_dst->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mixed) || !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) ||
            !ggml_is_contiguous(g_raw) || !ggml_is_contiguous(ssm_norm) ||
            !ggml_is_contiguous(state_in) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t state_elems = (int64_t) H * 128 * 128;
    const int64_t expected_mixed = (int64_t) H * (128 + 3 * (128 + 64)) * T;
    if (ggml_nelements(mixed) != expected_mixed ||
            ggml_nelements(g) != (int64_t) H * T || ggml_nelements(beta) != (int64_t) 3 * H * T ||
            ggml_nelements(g_raw) != (int64_t) H * 64 * T || ggml_nelements(ssm_norm) != (int64_t) H * 64 ||
            ggml_nelements(state_in) != state_elems ||
            ggml_nelements(dst) != (int64_t) H * 64 * T) {
        return false;
    }
    if (n_written == 1) {
        if (!ggml_is_contiguous(state_dst) || ggml_nelements(state_dst) != state_elems) {
            return false;
        }
    } else {
        if (state_dst->ne[0] != state_elems || state_dst->ne[1] != 1 || state_dst->ne[2] != n_written ||
                state_dst->ne[3] != 1 || state_dst->nb[0] != sizeof(float) ||
                state_dst->nb[2] % sizeof(float) != 0 ||
                state_dst->nb[2] < (size_t) state_elems * sizeof(float)) {
            return false;
        }
    }
    const int64_t state_slot_stride = (n_written > 1) ? (int64_t) (state_dst->nb[2] / sizeof(float)) : 0;
    const nc_gdp_rms_scratch sc = nc_gdp_get_scratch(ctx.device, ctx.curr_stream_no, ctx.stream());
    if (sc.head_sq == nullptr) {
        return false;
    }
    auto launch = [&](auto tag) {
        constexpr int TT = decltype(tag)::value;
        nemochonk_gdp_rect128x64_r3_kernel<TT><<<dim3((unsigned) H, 4), dim3(32, 4), 0, ctx.stream()>>>(
            (const float *) mixed->data,
            (const float *) g->data,
            (const float *) beta->data,
            (const float *) g_raw->data,
            (const float *) ssm_norm->data,
            (const float *) state_in->data,
            state_cache_base, state_cache_rows, state_cache_row_stride,
            (float *) state_dst->data,
            state_slot_stride,
            n_written,
            (float *) dst->data,
            sc.head_sq, sc.head_cnt,
            H, eps_l2, eps_rms);
    };
    switch (T) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

bool ggml_cuda_op_relu_clamp_sqr(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src,
        ggml_tensor * dst,
        float limit) {
    if (!src || !dst || limit <= 0.0f ||
            src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t ne = ggml_nelements(src);
    if (ne != ggml_nelements(dst) || ne < 4 || (ne & 3) != 0 ||
            !nc_hc_aligned16(src->data) || !nc_hc_aligned16(dst->data)) {
        return false;
    }
    const int64_t n_vec4 = ne >> 2;
    const int64_t blocks = (n_vec4 + 255) / 256;
    if (blocks > 2147483647LL) {
        return false;
    }
    relu_clamp_sqr_f32_vec4_kernel<<<(unsigned) blocks, 256, 0, ctx.stream()>>>(
        (const float4 *) src->data,
        (float4 *) dst->data,
        (int) n_vec4, limit, 1.0f / limit);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
