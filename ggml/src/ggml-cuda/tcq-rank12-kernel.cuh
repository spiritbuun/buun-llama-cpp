// Included in tcq_native and (HIP only) tcq_wave64. All CTA threads
// cooperate on one 128-channel block, including the inverse-norm reduction.
template <int bits, int nt, typename idx_t, typename block_t>
static __global__
#ifdef TCQ_WAVE64
__attribute__((target("wavefrontsize64")))
#endif
void __launch_bounds__(nt) encode(const float * __restrict__ src0,
                                  const idx_t * __restrict__ src1,
                                  block_t * __restrict__ dst,
                                  tcq_rank_rows rows,
                                  int64_t       first,
                                  uint32_t * __restrict__ scratch) {
    constexpr bool prefill  = nt == 128;
    constexpr int  width    = 12;
    constexpr int  states   = 1 << width;
    constexpr int  prefix   = width - bits;
    constexpr int  contexts = 1 << prefix;
    constexpr int  mask     = contexts - 1;
    constexpr int  fan      = 1 << bits;

#ifdef TCQ_WAVE64
    const int block = __builtin_amdgcn_workgroup_id_x();
    const int sid   = __builtin_amdgcn_workitem_id_x();
#else
    const int block = blockIdx.x;
    const int sid   = threadIdx.x;
#endif
    const int64_t group       = first + block;
    const int     innerq_is_k = rows.innerq_is_k;
    const int64_t i_base      = group * 128;
    uint32_t      tmp         = (uint32_t) i_base;
    uint2         div_mod;
    div_mod               = rank_divmod(tmp, rows.ne00_fd);
    const int64_t i00     = div_mod.y;
    tmp                   = div_mod.x;
    div_mod               = rank_divmod(tmp, rows.ne01_fd);
    const int64_t i01     = div_mod.y;
    tmp                   = div_mod.x;
    div_mod               = rank_divmod(tmp, rows.ne02_fd);
    const int64_t i02     = div_mod.y;
    const int64_t i03     = div_mod.x;
    const int64_t i12     = rank_divmod((uint32_t) i03, rows.ne12_fd).y;
    const int64_t i11     = rank_divmod((uint32_t) i02, rows.ne11_fd).y;
    const int64_t dst_row = *(src1 + i01 * rows.s10 + i11 * rows.s11 + i12 * rows.s12);
    if (dst_row < 0) {
        return;
    }
    const float * grp_src = src0 + i01 * rows.s01 + i02 * rows.s02 + i03 * rows.s03 + i00;
    block_t * dst_blk = (block_t *) ((char *) dst + dst_row * rows.s1 + i02 * rows.s2 + i03 * rows.s3) + (i00 / 128);

    extern __shared__ uint32_t bt_shared_words[];
    __shared__ float           x[128];
    __shared__ float           cost[nt];

    __shared__ int   warp_min_idx[16];
    __shared__ float warp_min_cost[16];
    __shared__ int   shared_initial_state;

    if (sid < 128) {
        x[sid] = grp_src[sid];
    }
    rank_sync();

    if (d_innerq_calibrate && sid < 128) {
        atomicAdd(&d_innerq_channel_sq[sid], x[sid] * x[sid]);
        // Non-negative FP32 values have the same ordering as unsigned integers.
        atomicMax((unsigned int *) &d_innerq_channel_max[sid], rank_as_uint(rank_abs(x[sid])));
        if (sid == 0) {
            atomicAdd(&d_innerq_count, 1);
        }
    }

    if (sid < 128) {
        // Keep this inline for the HIP wave64 target (default helpers use wave32).
        if (rows.tap.mean)  x[sid] -= rows.tap.mean[i00 + sid];
        if (rows.tap.scale) x[sid] *= rows.tap.scale[i00 + sid];
        x[sid] *= d_innerq_channel_scale[sid];
    }
    rank_sync();

    cost[sid] = (sid < 128) ? x[sid] * x[sid] : 0.0f;
    rank_sync();

    for (int stride = 64; stride >= 32; stride >>= 1) {
        if (sid < stride) {
            cost[sid] += cost[sid + stride];
        }
        rank_sync();
    }
    if (sid < 32) {
        float v = cost[sid];
        v += rank_down32(v, 16);
        v += rank_down32(v, 8);
        v += rank_down32(v, 4);
        v += rank_down32(v, 2);
        v += rank_down32(v, 1);
        if (sid == 0) {
            cost[0] = v;
        }
    }
    rank_sync();
    float grp_norm = rank_sqrt(cost[0]);
    float inv_norm = grp_norm > 1e-10f ? rank_div(1.0f, grp_norm) : 0.0f;

    if (sid < 128) {
        x[sid] *= inv_norm;
    }
    rank_sync();

    if (sid < 128) {
        float     v    = x[sid] * d_turbo_wht_signs1[sid];
        const int lane = sid & 31;
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float other = rank_xor32(v, h);
            v                 = (lane & h) ? (other - v) : (v + other);
        }
        x[sid] = v;
    }
    rank_sync();
    if (sid < 64) {
        const int j = ((sid >> 5) << 6) + (sid & 31);
        float     a = x[j], b = x[j + 32];
        x[j]      = a + b;
        x[j + 32] = a - b;
    }
    rank_sync();
    if (sid < 64) {
        float a = x[sid], b = x[sid + 64];
        x[sid]      = a + b;
        x[sid + 64] = a - b;
    }
    rank_sync();
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    if (sid < 128) {
        x[sid] *= inv_sqrt_128 * d_turbo_wht_signs2[sid];
    }
    rank_sync();

    if (sid == 0) {
        rank_extract(x);
    }
    if (sid == 0) {
        cost[0] = grp_norm;
    }
    rank_sync();

    float saved_norm = cost[0];

    const float * cb_enc  = innerq_is_k ? d_tcq_rank_k : d_tcq_rank_v;
    uint8_t *     outputs = (uint8_t *) x;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    uint32_t * hist = prefill ? scratch + block * tcq_history_words<bits, prefill>() : bt_shared_words;
#else
    uint32_t * hist = bt_shared_words;
    (void) scratch;
#endif
    if (d_tcq_dump_max > 0 && group < d_tcq_dump_max && sid < 128) {
        d_tcq_dump_x_buf[group * 128 + sid] = x[sid];
    }

    if constexpr (bits == 2 && prefill) {
        // F9: merge pairs of full-frontier keys, tracking the survivor's
        // extra bit in the sign of its nonnegative cost (including -0).
        // This changes search only: packets still use the full 12-bit LUT.
        __shared__ float   cost_pages[2][512];
        __shared__ uint8_t first_low[512];
        uint32_t           packed[4] = {};
        float              labels9[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int key  = sid + nt * j;
            int       best = 0;
            float     z    = 0;
#pragma unroll
            for (int p = 0; p < 8; p++) {
                float v = labels9[j][p] = cb_enc[key * 8 + p], d = x[0] - v;
                float e = d * d;
                if (!p || e < z) {
                    best = p;
                    z    = e;
                }
            }
            first_low[key]                      = best;
            cost_pages[0][rank_cost_index(key)] = (best & 4) ? -z : z;
        }
        rank_sync();

        for (int plane = 0; plane < 8; plane++) {
#pragma unroll
            for (int step = 0; step < 16; step++) {
                const int t = 16 * plane + step;
                if (t == 0) {
                    continue;
                }
                const int base = (sid & 127) * 4;
                float     z[4][4];
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const float prev = cost_pages[1 - (t & 1)][rank_cost_index(base + p)];
                    const bool  bit  = rank_as_uint(prev) >> 31;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float label = bit ? labels9[j][2 * p + 1] : labels9[j][2 * p];
                        const float d     = x[t] - label;
                        z[j][p]           = rank_fma(d, d, rank_abs(prev));
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int   key   = sid + nt * j;
                    const bool  first = z[j][1] < z[j][0], second = z[j][3] < z[j][2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                    const float lo = fminf(z[j][0], z[j][1]), hi = fminf(z[j][2], z[j][3]);
#else
                    const float lo = first ? z[j][1] : z[j][0], hi = second ? z[j][3] : z[j][2];
#endif
                    const bool  upper                       = hi < lo;
                    const int   choice                      = upper ? 2 + int(second) : int(first);
                    cost_pages[t & 1][rank_cost_index(key)] = upper ? -hi : lo;
                    packed[j] |= uint32_t(choice) << (2 * (t & 15));
                    if ((t & 15) == 15) {
                        hist[(t >> 4) * 512 + key] = packed[j];
                        packed[j]                  = 0;
                    }
                }
                rank_sync();
            }
        }
        // First-minimum numerical KEY is the specified approximate tie rule.
        int   key = sid;
        float v   = rank_abs(cost_pages[1][rank_cost_index(key)]);
#pragma unroll
        for (int j = 1; j < 512 / nt; j++) {
            int   k     = sid + nt * j;
            float other = rank_abs(cost_pages[1][rank_cost_index(k)]);
            if (other < v) {
                key = k;
                v   = other;
            }
        }
#pragma unroll
        for (int k = 16; k; k >>= 1) {
            float z = rank_xor32(v, k);
            int   i = rank_xor32(key, k);
            if (z < v || (z == v && i < key)) {
                v   = z;
                key = i;
            }
        }
        if (!(sid & 31)) {
            warp_min_cost[sid / 32] = v;
            warp_min_idx[sid / 32]  = key;
        }
        rank_sync();
        if (!sid) {
            int   i = warp_min_idx[0];
            float z = warp_min_cost[0];
            for (int w = 1; w < nt / 32; ++w) {
                if (warp_min_cost[w] < z || (warp_min_cost[w] == z && warp_min_idx[w] < i)) {
                    i = warp_min_idx[w];
                    z = warp_min_cost[w];
                }
            }
            shared_initial_state = i;
        }
        rank_sync();
        if (sid == 0) {
            int k = shared_initial_state;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#pragma unroll 16
#endif
            for (int t = 127; t > 0; t--) {
                outputs[t]    = uint8_t(k >> 7);
                uint32_t word = hist[(t >> 4) * 512 + k];
                k             = ((k & 127) << 2) | int((word >> (2 * (t & 15))) & 3u);
            }
            outputs[0]           = uint8_t(k >> 7);
            shared_initial_state = (((k * 8 + first_low[k]) & 1023) << 2);
        }
        rank_sync();

    } else {
        // Carry only the minimum for each common suffix. All costs start
        // equal. XOR high bits into the bank index for strided reads.
        constexpr int owned_preds = contexts / nt;
        constexpr int per_word    = 32 / bits;
        static_assert(nt * fan >= contexts && contexts % nt == 0);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        constexpr bool double_buffer = bits == 2;
#else
        // Alternate cost pages to remove the read/write barrier and unroll
        // a whole word of decisions so the packed offsets are constants.
        constexpr bool double_buffer = true;
#endif
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        constexpr bool wide = bits == 3 && prefill && __CUDA_ARCH__ >= 800;
#else
        constexpr bool wide = false;
#endif
        __shared__ __align__(16) float pages[double_buffer ? 2 : 1][contexts];
        float *          min_cost = pages[0];
        float            labels[owned_preds][fan];
        uint32_t         packed_bt[owned_preds] = {};
#pragma unroll
        for (int j = 0; j < owned_preds; ++j) {
            const int pred = sid + j * nt;
            min_cost[rank_cost_index<wide>(pred)] = 0.0f;
#pragma unroll
            for (int p = 0; p < fan; ++p) {
                labels[j][p] = cb_enc[(pred << bits) | p];
            }
        }
        rank_sync();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#pragma unroll per_word
#endif
        for (int t = 1; t < 128; ++t) {
            float       next_min[owned_preds];
            int         best_p[owned_preds] = {};
            const float xt                  = x[t - 1];
            if constexpr (wide) {
                // The four keys owned by this thread share eight costs. Aligned
                // four-wide loads keep the bank permutation outside each quad.
                alignas(16) float in[8];
#pragma unroll
                for (int p = 0; p < 8; p += 4) {
                    memcpy(in + p, min_cost + rank_cost_index<wide>(((sid << 3) | p) & mask), 4 * sizeof(float));
                }
#pragma unroll
                for (int j = 0; j < owned_preds; ++j) {
                    float z[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const float d = xt - labels[j][p];
                        z[p] = in[p] + d * d;
                    }
                    // Resolve ties to the first predecessor, as in the scalar scan.
                    const float a = fminf(z[0], z[1]), b = fminf(z[2], z[3]);
                    const float c = fminf(z[4], z[5]), d = fminf(z[6], z[7]);
                    const float lo = fminf(a, b), hi = fminf(c, d);
                    const bool upper = hi < lo;
                    const float best = fminf(lo, hi);
                    const bool second = (upper ? c : a) > best;
                    const float even = upper ? (second ? z[6] : z[4]) : (second ? z[2] : z[0]);
                    next_min[j] = best;
                    best_p[j] = 4 * upper + 2 * second + (even > best);
                }
            } else {
#pragma unroll
                for (int p = 0; p < fan; ++p) {
                    const float incoming = min_cost[rank_cost_index(((sid << bits) | p) & mask)];
#pragma unroll
                    for (int j = 0; j < owned_preds; ++j) {
                        float dist    = xt - labels[j][p];
                        dist          = dist * dist;
                        const float c = incoming + dist;
                        if (p == 0 || c < next_min[j]) {
                            next_min[j] = c;
                            best_p[j]   = p;
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < owned_preds; ++j) {
                packed_bt[j] |= uint32_t(best_p[j]) << (bits * (t % per_word));
                if ((t % per_word) == per_word - 1 || t == 127) {
                    hist[(t / per_word) * contexts + sid + j * nt] = packed_bt[j];
                    packed_bt[j]                                   = 0;
                }
            }
            if constexpr (double_buffer) {
                min_cost = pages[t & 1];
            } else {
                rank_sync();
            }
#pragma unroll
            for (int j = 0; j < owned_preds; ++j) {
                min_cost[rank_cost_index<wide>(sid + j * nt)] = next_min[j];
            }
            rank_sync();
        }
        // Keep the reduction order independent of CTA size.
        constexpr int reduce_nt = bits == 3 ? 128 : 256;
        if (sid < reduce_nt) {
            float my_cost = 3.4028234663852886e38f;
            int   my_idx  = 0;
            if constexpr (wide) {
                // All 32 final labels in a lane use the same four costs.
                // Separate the minimum from its index so the label reads
                // can overlap. Walk backwards to keep the first equal cost.
                float costs[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    costs[i] = min_cost[rank_cost_index<wide>(sid + i * reduce_nt)];
                }
                float z[32];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float d = x[127] - cb_enc[sid + j * reduce_nt];
                    z[j] = costs[j & 3] + d * d;
                    my_cost = fminf(my_cost, z[j]);
                }
                int win = 31;
#pragma unroll
                for (int j = 30; j >= 0; --j) {
                    win = z[j] == my_cost ? j : win;
                }
                my_idx = sid + reduce_nt * win;
            } else {
                for (int s = sid; s < states; s += reduce_nt) {
                    float dist = x[127] - cb_enc[s];
                    dist       = dist * dist;
                    float c    = min_cost[rank_cost_index<wide>(s & mask)] + dist;
                    if (c < my_cost) {
                        my_cost = c;
                        my_idx  = s;
                    }
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other_cost = rank_xor32(my_cost, offset);
                int   other_idx  = rank_xor32(my_idx, offset);
                if (other_cost < my_cost) {
                    my_cost = other_cost;
                    my_idx  = other_idx;
                }
            }
            if (sid % 32 == 0) {
                warp_min_cost[sid / 32] = my_cost;
                warp_min_idx[sid / 32]  = my_idx;
            }
        }
        rank_sync();
        if (sid < 32) {
            constexpr int NWARPS   = reduce_nt / 32;
            float         best     = (sid < NWARPS) ? warp_min_cost[sid] : 3.4028234663852886e38f;
            int           best_idx = (sid < NWARPS) ? warp_min_idx[sid] : 0;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other_cost = rank_down32(best, offset);
                int   other_idx  = rank_down32(best_idx, offset);
                if (other_cost < best) {
                    best     = other_cost;
                    best_idx = other_idx;
                }
            }
            if (sid == 0) {
                shared_initial_state = best_idx;
            }
        }
        rank_sync();

        if (sid == 0) {
            int state = shared_initial_state;
            for (int t = 127; t >= 0; --t) {
                outputs[t]          = (uint8_t) (state >> prefix);
                const uint32_t word = hist[(t / per_word) * contexts + (state & mask)];
                const int      p    = (word >> (bits * (t % per_word))) & (fan - 1);
                state               = ((state & mask) << bits) | p;
            }
            shared_initial_state = state;
        }
        rank_sync();
    }

    if (d_tcq_dump_max > 0 && group < d_tcq_dump_max && sid < 128) {
        d_tcq_dump_out_buf[group * 128 + sid] = outputs[sid];
    }

    float my_recon_sq = 0.0f;
    if (sid < 128) {
        constexpr int history   = (width + bits - 1) / bits;
        const int     begin     = sid >= history - 1 ? sid - history + 1 : 0;
        int           cur_state = begin == 0 ? shared_initial_state : 0;
        for (int j = begin; j <= sid; ++j) {
            cur_state = (cur_state >> bits) | (int(outputs[j]) << prefix);
        }
        float c     = cb_enc[cur_state];
        my_recon_sq = c * c;
    }
    cost[sid] = my_recon_sq;
    rank_sync();

    for (int stride = 64; stride >= 32; stride >>= 1) {
        if (sid < stride) {
            cost[sid] += cost[sid + stride];
        }
        rank_sync();
    }
    if (sid < 32) {
        float v = cost[sid];
        v += rank_down32(v, 16);
        v += rank_down32(v, 8);
        v += rank_down32(v, 4);
        v += rank_down32(v, 2);
        v += rank_down32(v, 1);
        if (sid == 0) {
            cost[0] = v;
        }
    }
    rank_sync();
    float recon_norm     = rank_sqrt(cost[0]);
    float corrected_norm = (recon_norm > 1e-10f) ? rank_div(saved_norm, recon_norm) : saved_norm;
    corrected_norm *= innerq_is_k ? d_tcq_norm_alpha : d_tcq_norm_alpha_v;

    if (sid < (128 * bits + prefix + 7) / 8) {
        const int init_bits = (shared_initial_state >> bits) & mask;
        uint8_t   packed    = 0;
#pragma unroll
        for (int bit = 0; bit < 8; bit++) {
            const int pos = sid * 8 + bit;
            int       v   = 0;
            if (pos < prefix) {
                v = (init_bits >> pos) & 1;
            } else {
                const int sym_bit_pos = pos - prefix;
                const int sym_idx     = sym_bit_pos / bits;
                if (sym_idx < 128) {
                    v = (outputs[sym_idx] >> (sym_bit_pos % bits)) & 1;
                }
            }
            packed |= (uint8_t) (v << bit);
        }
        dst_blk->qs[sid] = packed;
    }
    if (sid == 0) {
#ifdef TCQ_WAVE64
        const _Float16 h = static_cast<_Float16>(corrected_norm);
        __builtin_memcpy(&dst_blk->norm, &h, sizeof(h));
#else
        dst_blk->norm = __float2half(corrected_norm);
#endif
    }
}
