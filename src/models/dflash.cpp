#include "models.h"
#include "dflash-selector-family.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

#include <atomic>
#include <cstdlib>

// GPU top-K/argmax draft sampling tail (opt-in via llama_set_dflash_argmax): computes
// K ids + log-probs per draft position in-graph so the draft loop skips the full-vocab
// logits transfer + CPU scan. Mirrors the fork drafter's tail (dflash_draft.cpp).
static void build_dflash_draft_argmax(llm_graph_context & g) {
    if (!g.cparams.dflash_argmax || !g.res->t_logits || g.res->t_logits_argmax) {
        return;
    }

    const float sample_temp = g.cparams.dflash_sample_temp;
    static std::atomic<uint64_t> gumbel_counter{1};
    const uint64_t seed = (sample_temp > 0.0f) ? gumbel_counter.fetch_add(1) : 0;

    const int topk = g.cparams.dflash_topk;
    ggml_tensor * t = topk > 1
        ? ggml_topk_ext  (g.ctx0, g.res->t_logits, topk, sample_temp, seed)
        : ggml_argmax_ext(g.ctx0, g.res->t_logits,       sample_temp, seed);

    g.res->t_logits_argmax = t;
    ggml_build_forward_expand(g.gf, t);
}

class llm_graph_input_dflash_uniforms final : public llm_graph_input_i {
public:
    llm_graph_input_dflash_uniforms(
            const llama_cross * cross,
            int64_t n_steps,
            int64_t n_blocks,
            int64_t block_size) :
        cross(cross), n_steps(n_steps), n_blocks(n_blocks), block_size(block_size),
        values((size_t) n_steps * n_blocks, 0.5f) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch && ubatch->seq_id &&
                ubatch->n_tokens >= (uint32_t) (n_blocks * block_size));
        for (int64_t block = 0; block < n_blocks; ++block) {
            const int64_t token = block * block_size;
            GGML_ASSERT(ubatch->n_seq_id[token] > 0);
            const llama_seq_id seq_id = ubatch->seq_id[token][0];
            const auto it = cross->dflash_proposal_uniforms.find(seq_id);
            if (it == cross->dflash_proposal_uniforms.end() ||
                    it->second.size() < (size_t) n_steps) {
                // Context warmup has no request-owned speculative state yet.
                std::fill_n(values.begin() + block * n_steps, n_steps, 0.5f);
                continue;
            }
            std::copy_n(it->second.begin(), n_steps,
                    values.begin() + block * n_steps);
        }
        ggml_backend_tensor_set(uniforms, values.data(), 0,
                values.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.cross == cross &&
            params.ubatch.n_tokens == (uint32_t) (n_blocks * block_size + params.cparams.dflash_oneg_n_inject);
    }

    ggml_tensor * uniforms = nullptr;

private:
    const llama_cross * cross;
    int64_t n_steps;
    int64_t n_blocks;
    int64_t block_size;
    std::vector<float> values;
};

// Graph-reusable per-block sequence-ID index input for DSpark persistent f_rnn
// gather (IS_I64=false -> i32 for ggml_get_rows) or scatter (IS_I64=true -> i64 for ggml_set_rows).
template <bool IS_I64>
class llm_graph_input_dspark_seq_ids final : public llm_graph_input_i {
public:
    llm_graph_input_dspark_seq_ids(int64_t n_blocks, int64_t tok_off, int64_t tok_stride, int64_t max_seq) :
        n_blocks(n_blocks), tok_off(tok_off), tok_stride(tok_stride), max_seq(max_seq) {}

    void set_input(const llama_ubatch * ubatch) override {
        using idx_t = typename std::conditional<IS_I64, int64_t, int32_t>::type;
        std::vector<idx_t> vals((size_t) n_blocks, 0);
        if (ubatch && ubatch->seq_id && ubatch->n_seq_id) {
            for (int64_t b = 0; b < n_blocks; ++b) {
                const int64_t tok = tok_off + b * tok_stride;
                if (tok >= 0 && tok < (int64_t) ubatch->n_tokens && ubatch->n_seq_id[tok] > 0) {
                    const llama_seq_id s = ubatch->seq_id[tok][0];
                    GGML_ASSERT(s >= 0 && s < max_seq);
                    vals[(size_t) b] = (idx_t) s;
                }
            }
        }
        ggml_backend_tensor_set(seq_ids, vals.data(), 0, vals.size() * sizeof(idx_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens >= (uint32_t) (tok_off + std::max<int64_t>(0, n_blocks - 1) * tok_stride + 1);
    }

    ggml_tensor * seq_ids = nullptr;

private:
    int64_t n_blocks;
    int64_t tok_off;
    int64_t tok_stride;
    int64_t max_seq;
};

// DFlash2 predicts every block position in parallel. The selector does the same
// for its expensive work: it materializes the complete [successor, predecessor]
// score lattice for every draft position before walking the selected edges.
// Only that tiny index walk is sequential, matching the reference implementation.
// Row zero of each returned block is a dummy (the consumer skips the anchor row).
static bool llm_build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * inp_tokens,
        ggml_tensor * hidden,
        ggml_tensor * logits,
        bool          logits_skip_row0,
        ggml_tensor * draft_vocab) {
    if (!g.cparams.dflash_argmax || !model.dflash2_selector_hidden) {
        return false;
    }
    const int64_t block_size = g.cparams.dflash_block_size > 0
        ? g.cparams.dflash_block_size : g.hparams.dflash_block_size;
    const int64_t n_tokens = logits_skip_row0 ? (logits->ne[1] + 1) : logits->ne[1];
    const int64_t n_blocks = n_tokens / block_size;
    const int64_t n_steps  = block_size - 1;
    const int64_t rank     = g.hparams.dflash2_selector_rank;
    const int64_t top_k    = g.hparams.dflash2_selector_top_k;
    GGML_ASSERT(block_size > 2);
    // Context initialization also probes one-token and other generic graph
    // shapes. Those are not DFlash2 cycles, so keep the ordinary sampler tail
    // for them; real DFlash2 decode batches are whole anchor+mask blocks.
    if (n_tokens % block_size != 0) {
        return false;
    }
    if (logits_skip_row0 && n_blocks != 1) {
        return false;
    }
    GGML_ASSERT(top_k >= 1 && top_k <= 64);

    // Row zero is the committed anchor. The trained selector consumes decoder
    // rows 1..block_size-1 and predicts those draft tokens in parallel.
    ggml_tensor * hidden_steps = ggml_view_3d(g.ctx0, hidden,
            hidden->ne[0], n_steps, n_blocks,
            hidden->nb[1], (size_t) block_size * hidden->nb[1], hidden->nb[1]);
    if (!ggml_is_contiguous(hidden_steps)) {
        hidden_steps = ggml_cont(g.ctx0, hidden_steps);
    }
    ggml_tensor * projected = g.build_lora_mm(model.dflash2_selector_hidden, hidden_steps,
            model.dflash2_selector_hidden_s);
    GGML_ASSERT(projected->ne[0] == rank);

    ggml_tensor * logits_steps = nullptr;
    if (logits_skip_row0) {
        logits_steps = ggml_reshape_3d(g.ctx0, logits, logits->ne[0], n_steps, 1);
    } else {
        logits_steps = ggml_view_3d(g.ctx0, logits,
                logits->ne[0], n_steps, n_blocks,
                logits->nb[1], (size_t) block_size * logits->nb[1], logits->nb[1]);
        if (!ggml_is_contiguous(logits_steps)) {
            logits_steps = ggml_cont(g.ctx0, logits_steps);
        }
    }
    // Stochastic DFlash2 assigns proposal probabilities to candidate positions, so it
    // requires a stable candidate set and order.  Greedy selection is a point mass:
    // candidate ordering is immaterial and target verification remains authoritative,
    // so avoid the stable CUDA repair's extra vocabulary scan on that hot path.
    ggml_tensor * candidates_local = ggml_top_k_ext(g.ctx0, logits_steps, top_k,
            g.cparams.dflash_sample_temp > 0.0f); // [K, steps, blocks]

    const bool greedy_single_block = (n_blocks == 1 && logits_skip_row0 && g.cparams.dflash_sample_temp <= 0.0f);
    if (greedy_single_block) {
        ggml_build_forward_expand(g.gf, projected);
        ggml_build_forward_expand(g.gf, candidates_local);
    }

    // Gather candidate unary logits in one operation by viewing each vocabulary
    // column as a scalar row (indexed in draft-head space before vocab remapping).
    ggml_tensor * scalar_logits = logits_skip_row0
        ? ggml_reshape_4d(g.ctx0, logits, 1, logits->ne[0], n_steps, 1)
        : ggml_view_4d(g.ctx0, logits,
                1, logits->ne[0], n_steps, n_blocks,
                logits->nb[0], logits->nb[1], (size_t) block_size * logits->nb[1], logits->nb[1]);
    ggml_tensor * unary = ggml_get_rows(g.ctx0, scalar_logits, candidates_local);
    if (greedy_single_block) {
        ggml_build_forward_expand(g.gf, unary);
    }

    ggml_tensor * candidates = candidates_local;
    if (draft_vocab != nullptr) {
        ggml_tensor * vocab_rows = ggml_reshape_2d(g.ctx0, draft_vocab, 1, draft_vocab->ne[0]);
        ggml_tensor * flat_local = ggml_reshape_1d(g.ctx0, candidates_local, top_k * n_steps * n_blocks);
        ggml_tensor * flat_mapped = ggml_get_rows(g.ctx0, vocab_rows, flat_local);
        candidates = ggml_reshape_3d(g.ctx0, flat_mapped, top_k, n_steps, n_blocks);
    }

    // Step zero has one anchor predecessor per block. Score it separately so we
    // do not materialize a repeated I32 anchor tensor (CUDA's generic REPEAT
    // does not support I32). The remaining steps use every candidate from the
    // preceding step as their predecessor lattice.
    ggml_tensor * anchors = ggml_view_2d(g.ctx0, inp_tokens, 1, n_blocks,
            (size_t) block_size * inp_tokens->nb[0], 0);
    anchors = ggml_cont(g.ctx0, anchors);
    ggml_tensor * anchor_ids_flat = ggml_reshape_1d(g.ctx0, anchors, n_blocks);
    ggml_tensor * prior_ids = ggml_view_3d(g.ctx0, candidates, top_k, n_steps - 1, n_blocks,
            candidates->nb[1], candidates->nb[2], 0);
    prior_ids = ggml_cont(g.ctx0, prior_ids);

    ggml_tensor * candidate_ids_flat = ggml_reshape_1d(g.ctx0, candidates,
            top_k * n_steps * n_blocks);
    ggml_tensor * prior_ids_flat = ggml_reshape_1d(g.ctx0, prior_ids,
            top_k * (n_steps - 1) * n_blocks);

    ggml_tensor * successors = ggml_get_rows(g.ctx0,
            model.dflash2_selector_succ, candidate_ids_flat);
    successors = ggml_reshape_4d(g.ctx0, successors, rank, top_k, n_steps, n_blocks);
    ggml_tensor * hidden_rank = ggml_reshape_4d(g.ctx0, projected, rank, 1, n_steps, n_blocks);

    ggml_tensor * anchor_pred = ggml_get_rows(g.ctx0,
            model.dflash2_selector_pred, anchor_ids_flat);
    anchor_pred = ggml_reshape_4d(g.ctx0, anchor_pred, rank, 1, 1, n_blocks);
    ggml_tensor * successors_first = ggml_view_4d(g.ctx0, successors,
            rank, top_k, 1, n_blocks,
            successors->nb[1], successors->nb[2], successors->nb[3], 0);
    ggml_tensor * hidden_first = ggml_view_4d(g.ctx0, hidden_rank,
            rank, 1, 1, n_blocks,
            hidden_rank->nb[1], hidden_rank->nb[2], hidden_rank->nb[3], 0);
    ggml_tensor * scores_first = ggml_mul_mat(g.ctx0, successors_first,
            ggml_mul(g.ctx0, anchor_pred, hidden_first)); // [successor K, 1, 1, block]

    ggml_tensor * predecessors_rest = ggml_get_rows(g.ctx0,
            model.dflash2_selector_pred, prior_ids_flat);
    predecessors_rest = ggml_reshape_4d(g.ctx0, predecessors_rest,
            rank, top_k, n_steps - 1, n_blocks);
    ggml_tensor * successors_rest = ggml_view_4d(g.ctx0, successors,
            rank, top_k, n_steps - 1, n_blocks,
            successors->nb[1], successors->nb[2], successors->nb[3], successors->nb[2]);
    ggml_tensor * hidden_rest = ggml_view_4d(g.ctx0, hidden_rank,
            rank, 1, n_steps - 1, n_blocks,
            hidden_rank->nb[1], hidden_rank->nb[2], hidden_rank->nb[3], hidden_rank->nb[2]);
    ggml_tensor * scores_rest = ggml_mul_mat(g.ctx0, successors_rest,
            ggml_mul(g.ctx0, predecessors_rest, hidden_rest)); // [successor K, predecessor K, step-1, block]

    // unary was gathered above from scalar_logits using candidates_local.
    unary = ggml_reshape_4d(g.ctx0, unary, top_k, 1, n_steps, n_blocks);
    ggml_tensor * unary_first = ggml_view_4d(g.ctx0, unary,
            top_k, 1, 1, n_blocks,
            unary->nb[1], unary->nb[2], unary->nb[3], 0);
    ggml_tensor * unary_rest = ggml_view_4d(g.ctx0, unary,
            top_k, 1, n_steps - 1, n_blocks,
            unary->nb[1], unary->nb[2], unary->nb[3], unary->nb[2]);
    scores_first = ggml_add(g.ctx0, scores_first, unary_first);
    scores_rest  = ggml_add(g.ctx0, scores_rest,  unary_rest);

    ggml_tensor * proposal_uniforms = nullptr;
    if (g.cparams.dflash_sample_temp > 0.0f) {
        auto inp = std::make_unique<llm_graph_input_dflash_uniforms>(
                g.cross, n_steps, n_blocks, block_size);
        inp->uniforms = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32,
                n_steps, n_blocks);
        ggml_set_input(inp->uniforms);
        proposal_uniforms = inp->uniforms;
        g.res->add_input(std::move(inp));
    }
    ggml_tensor * all_paths = nullptr;
    ggml_tensor * all_q_rows = nullptr;
    for (int64_t block = 0; block < n_blocks; ++block) {
        ggml_tensor * path = nullptr;
        if (logits_skip_row0) {
            path = ggml_view_1d(g.ctx0, anchor_ids_flat, 1, (size_t) block * anchor_ids_flat->nb[0]);
        } else {
            const size_t block_logits_off = (size_t) block * block_size * logits->nb[1];
            ggml_tensor * row0_logits = ggml_view_1d(g.ctx0, logits, logits->ne[0], block_logits_off);
            path = ggml_argmax(g.ctx0, row0_logits);
        }
        ggml_tensor * block_q_rows = nullptr;
        ggml_tensor * previous = nullptr; // step zero uses predecessor slot zero (all K are the anchor)

        for (int64_t step = 0; step < n_steps; ++step) {
            ggml_tensor * selected_scores;
            if (step == 0) {
                selected_scores = ggml_view_1d(g.ctx0, scores_first, top_k,
                        (size_t) block * scores_first->nb[3]);
            } else {
                const size_t score_off = (size_t) (step - 1) * scores_rest->nb[2] +
                        (size_t) block * scores_rest->nb[3];
                ggml_tensor * score_matrix = ggml_view_2d(g.ctx0, scores_rest,
                        top_k, top_k, scores_rest->nb[1], score_off);
                selected_scores = ggml_get_rows(g.ctx0, score_matrix, previous);
            }
            selected_scores = ggml_reshape_2d(g.ctx0, selected_scores, top_k, 1);

            ggml_tensor * q_row = nullptr;
            if (g.cparams.dflash_sample_temp > 0.0f) {
                q_row = ggml_soft_max_ext(g.ctx0, selected_scores,
                        nullptr, 1.0f / g.cparams.dflash_sample_temp, 0.0f);
                block_q_rows = block_q_rows
                    ? ggml_concat(g.ctx0, block_q_rows, q_row, 1)
                    : q_row;
            } else if (greedy_single_block) {
                // Collect raw conditional top-K scores across steps and normalize
                // with a single [top_k, n_steps] softmax after the loop for the
                // DFlash2 Dinkelbach length selector.
                block_q_rows = block_q_rows
                    ? ggml_concat(g.ctx0, block_q_rows, selected_scores, 1)
                    : selected_scores;
            }

            ggml_tensor * best;
            if (g.cparams.dflash_sample_temp > 0.0f) {
                GGML_ASSERT(proposal_uniforms);
                const size_t uniform_off =
                    ((size_t) block * n_steps + step) * proposal_uniforms->nb[0];
                ggml_tensor * uniform = ggml_view_1d(g.ctx0,
                        proposal_uniforms, 1, uniform_off);
                ggml_tensor * cdf = ggml_cumsum(g.ctx0, q_row);
                ggml_tensor * above = ggml_step(g.ctx0,
                        ggml_sub(g.ctx0, cdf, uniform));
                ggml_tensor * n_above = ggml_sum(g.ctx0, above);
                ggml_tensor * index = ggml_scale_bias(g.ctx0,
                        n_above, -1.0f, (float) top_k);
                index = ggml_clamp(g.ctx0, index, 0.0f, (float) top_k - 1.0f);
                best = ggml_cast(g.ctx0, index, GGML_TYPE_I32);
            } else {
                best = ggml_argmax(g.ctx0, selected_scores);
            }
            previous = best;

            ggml_tensor * ids = ggml_view_1d(g.ctx0, candidates, top_k,
                    (size_t) step * candidates->nb[1] + (size_t) block * candidates->nb[2]);
            ggml_tensor * id_rows = ggml_reshape_2d(g.ctx0, ids, 1, top_k);
            ggml_tensor * selected = ggml_get_rows(g.ctx0, id_rows, best);
            path = ggml_concat(g.ctx0, path, ggml_reshape_1d(g.ctx0, selected, 1), 0);
        }
        all_paths = all_paths ? ggml_concat(g.ctx0, all_paths, path, 0) : path;
        if (block_q_rows) {
            if (greedy_single_block) {
                block_q_rows = ggml_soft_max(g.ctx0, block_q_rows);
            }
            block_q_rows = ggml_reshape_3d(g.ctx0, block_q_rows, top_k, n_steps, 1);
            all_q_rows = all_q_rows
                ? ggml_concat(g.ctx0, all_q_rows, block_q_rows, 2)
                : block_q_rows;
        }
    }

    g.res->t_logits_argmax = all_paths;
    if (all_q_rows) {
        g.res->t_dflash_candidate_ids = candidates;
        g.res->t_dflash_q_rows = all_q_rows;
        ggml_build_forward_expand(g.gf, candidates);
        ggml_build_forward_expand(g.gf, all_q_rows);
    }
    ggml_build_forward_expand(g.gf, all_paths);
    return true;
}

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {

    // DFlash/DSpark drafters default to non-causal block attention unless the
    // checkpoint explicitly declares attention.causal = true (e.g. causal DFlash2).
    hparams.causal_attn = false;
    ml.get_key(LLM_KV_ATTENTION_CAUSAL, hparams.causal_attn, false);

    ml.get_key(LLM_KV_EMBEDDING_SCALE, hparams.f_embedding_scale, false);
    ml.get_key(LLM_KV_ATTENTION_SCALE, hparams.f_attention_scale, false);
    // Missing tensors alone must not change old drafts' target-sharing contract.
    ml.get_key("dflash.attention.k_eq_v", hparams.dflash_shared_kv, false);
    ml.get_key("dflash.tie_word_embeddings", hparams.dflash_tied_output, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_value_scale, false);

    hparams.llm_ffn_op = LLM_FFN_SILU;
    std::string hidden_act;
    if (ml.get_key(LLM_KV_HIDDEN_ACT, hidden_act, false)) {
        if (hidden_act == "gelu" || hidden_act == "gelu_pytorch_tanh") {
            hparams.llm_ffn_op = LLM_FFN_GELU;
        } else if (hidden_act != "silu") {
            throw std::runtime_error("unsupported DFlash hidden activation: " + hidden_act);
        }
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // drafts for M-RoPE targets carry degenerate sections [n_rot/2, 0, 0, 0]
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    uint32_t selector_conv_kernel_size = 0;
    uint32_t selector_conv_group_size  = 0;
    uint32_t selector_rank             = 0;
    uint32_t selector_top_k            = 0;

    bool has_selector_metadata = false;
    has_selector_metadata |= ml.get_key(LLM_KV_DFLASH2_CONV_KERNEL_SIZE, selector_conv_kernel_size, false);
    has_selector_metadata |= ml.get_key(LLM_KV_DFLASH2_CONV_GROUP_SIZE,  selector_conv_group_size,  false);
    has_selector_metadata |= ml.get_key(LLM_KV_DFLASH2_SELECTOR_RANK,     selector_rank,             false);
    has_selector_metadata |= ml.get_key(LLM_KV_DFLASH2_SELECTOR_TOP_K,    selector_top_k,            false);

    switch (llm_dflash_selector_family_from_loader(has_selector_metadata, hparams.n_layer(), ml)) {
        case llm_dflash_selector_family::none:
            break;
        case llm_dflash_selector_family::fork_dflash2:
        case llm_dflash_selector_family::upstream_compat:
            if (selector_rank == 0) {
                throw std::runtime_error("DFlash2 selector tensors require selector_rank metadata");
            }
            hparams.dflash2_conv_kernel_size = selector_conv_kernel_size;
            hparams.dflash2_conv_group_size  = selector_conv_group_size;
            hparams.dflash2_selector_rank    = selector_rank;
            hparams.dflash2_selector_top_k   = selector_top_k;
            break;
        case llm_dflash_selector_family::mixed:
            throw std::runtime_error(
                    "DFlash model mixes mutually exclusive fork DFlash2 and upstream selector tensor schemas");
        case llm_dflash_selector_family::unidentified:
            throw std::runtime_error("DFlash selector metadata has no recognized selector tensor schema");
    }

    // DFlash block size: default 16, overridable via GGUF. Must be set here (not as a
    // struct default) so only genuine DFlash drafters report block_size > 0.
    // Upstream conversions write the bare %s.block_size key (e.g. "dflash.block_size" —
    // DSpark sidecars carry 5 there); the fork-prefixed %s.dflash.block_size flavor is
    // kept as a fallback. Missing both keys keeps the historic default of 16.
    hparams.dflash_block_size = 16;
    if (!ml.get_key(LLM_KV_BLOCK_SIZE, hparams.dflash_block_size, false)) {
        ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE, hparams.dflash_block_size, false);
    }
    if (!ml.get_key(LLM_KV_DFLASH_MASK_TOKEN_ID, hparams.dflash_mask_token_id, false)) {
        ml.get_key(LLM_KV_TOKENIZER_MASK_ID, hparams.dflash_mask_token_id, false);
    }

    // DFlash2 extends the DFlash backbone with a learned two-sided grouped
    // convolution around attention/MLP and a rank-factorized path selector.
    // A zero selector rank distinguishes ordinary DFlash/DSpark sidecars.
    if (hparams.dflash2_selector_rank > 0) {
        if (hparams.dflash2_conv_kernel_size != 2 ||
            hparams.dflash2_conv_group_size == 0 ||
            hparams.n_embd % hparams.dflash2_conv_group_size != 0 ||
            hparams.dflash2_selector_top_k == 0) {
            throw std::runtime_error("unsupported DFlash2 convolution/selector geometry");
        }
        if (const char * value = std::getenv("GGML_DFLASH2_BLOCK_SIZE_OVERRIDE")) {
            const int override = std::atoi(value);
            if (override < 3 || override > 64) {
                throw std::runtime_error("GGML_DFLASH2_BLOCK_SIZE_OVERRIDE must be between 3 and 64");
            }
            LLAMA_LOG_WARN("%s: overriding DFlash2 block size %u -> %d\n",
                    __func__, hparams.dflash_block_size, override);
            hparams.dflash_block_size = override;
        } else if (hparams.dflash_block_size == 8) {
            // The released Qwen3.8 sidecar advertises eight positions, but
            // anchor + 12 nearly doubled code throughput and also won on prose
            // in the RTX 3090 sweep. Preserve metadata for other trained widths;
            // GGML_DFLASH2_BLOCK_SIZE_OVERRIDE=8 restores this one.
            LLAMA_LOG_INFO("%s: using tuned DFlash2 block size 13 (metadata: 8)\n", __func__);
            hparams.dflash_block_size = 13;
        }
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DFlash model requires 'target_layers' in GGUF metadata");
    }

    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * hparams.n_embd;

    if (target_layer_ids.size() > std::size(hparams.dflash_target_layer_ids)) {
        throw std::runtime_error("DFlash supports at most 8 target layers");
    }
    hparams.dflash_n_target_layers   = (uint32_t) target_layer_ids.size();
    hparams.dflash_n_target_features = hparams.n_embd_inp_enc_impl;
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
        hparams.dflash_target_layer_ids[i] = (uint32_t) target_layer_ids[i];
    }

    std::string layers;
    const char * sep = "";
    for (const auto id : target_layer_ids) {
        layers += sep;
        layers += std::to_string(id);
        sep = ", ";
    }
    LLAMA_LOG_INFO("%s: DFlash extract_layers = [%s]\n", __func__, layers.c_str());

    // DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false);
    if (hparams.dsv4_hc_mult > 0) {
        ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    hparams.n_ff_exp_arr, hparams.n_layer_all);
        ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
        ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
        ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
        if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
            hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
        }
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
        ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

        GGML_ASSERT(hparams.dsv4_o_group_count > 0); // avoid div by zero

        if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
        }
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] != 0) {
                throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
            }
        }

        GGML_ASSERT(hparams.n_swa > 0);
        if (hparams.dsv4_hc_single_pass) {
            // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the block via the mask row of the
            // first query, so that row's SWA window must reach window_size positions before the anchor
            hparams.n_swa += 1;
        }
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // optional interleaved sliding-window attention with per-layer pattern array.
    // DFlash has a single rope, so the SWA rope == main rope.
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    const auto selector_family = llm_dflash_selector_family_from_loader(
            hparams.dflash2_selector_rank > 0, hparams.n_layer(), *ml);
    const auto selector_schema = llm_dflash_selector_tensor_schema_for_family(selector_family);
    if (hparams.dflash2_selector_rank > 0 && !selector_schema.valid) {
        throw std::runtime_error("DFlash2 tensor schema changed between metadata and tensor loading");
    }

    tok_embd        = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,       "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // reduced draft vocab (optional): d2t maps draft rows to target token ids
    int64_t n_vocab_draft = n_vocab;
    const struct ggml_tensor * d2t_meta = ml->get_tensor_meta("d2t");
    if (d2t_meta) {
        n_vocab_draft = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_draft }, 0);
        LLAMA_LOG_INFO("%s: DFlash using d2t mapping (draft_vocab_size = %lld)\n", __func__, (long long) n_vocab_draft);
    }

    // DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
    ggml_type markov_type = GGML_TYPE_COUNT;
    std::array<int64_t, GGML_MAX_DIMS> markov_ne{};
    const bool has_markov    = ml->get_tensor_info("markov_w1.weight", markov_type, markov_ne);
    const bool has_rnn_state = ml->has_tensor("dspark.rnn_proj_state.weight");
    const bool fork_mix      = ml->has_tensor("dspark.fuse_weight");
    const bool upstream_mix  = ml->has_tensor("blk.0.ctx_mix.weight");
    const bool has_dflare    = fork_mix || upstream_mix;
    if (upstream_mix && (fork_mix || has_rnn_state || !has_markov || d2t_meta ||
            !ml->has_tensor("joint_proj.weight") || hparams.dflash_block_size < 2)) {
        throw std::runtime_error("unsupported or inconsistent Inkling DSpark context-mix schema");
    }
    if (upstream_mix) {
        const auto anchor = gguf_kv.find("dflash.sample_from_anchor");
        const auto ctx    = gguf_kv.find("dflash.has_markov_context");
        if (anchor == gguf_kv.end() || anchor->second != "false" ||
                (ctx != gguf_kv.end() && ctx->second != "true") || ml->has_tensor("conf_proj.weight")) {
            throw std::runtime_error("Inkling DSpark joint projection requires a bonus anchor with Markov context and no confidence head");
        }
    }
    if (has_markov) {
        const int64_t dspark_markov_rank = markov_ne[0];

        dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
        if (has_rnn_state) {
            dspark_rnn_proj_state = create_tensor(tn(LLM_TENSOR_DSPARK_RNN_PROJ_STATE, "weight"), { 2 * dspark_markov_rank, 3 * dspark_markov_rank }, 0);
            dspark_rnn_proj_ctx   = create_tensor(tn(LLM_TENSOR_DSPARK_RNN_PROJ_CTX,   "weight"), { 2 * n_embd,             3 * dspark_markov_rank }, 0);
            dspark_rnn_proj_b     = create_tensor(tn(LLM_TENSOR_DSPARK_RNN_PROJ_B,     "bias"),   { 3 * dspark_markov_rank }, 0);
            dspark_hidden_out     = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,     "weight"), { dspark_markov_rank, n_embd }, 0);
            dspark_hidden_out_b   = create_tensor(tn(LLM_TENSOR_DSPARK_HIDDEN_OUT,     "bias"),   { n_embd }, 0);
            dspark_markov_dflare_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_DFLARE_NORM, "weight"), { n_embd }, TENSOR_NOT_REQUIRED);
            LLAMA_LOG_INFO("%s: DFlash with Inkling-2 DSpark recurrent Markov head (rank = %lld)\n",
                    __func__, (long long) dspark_markov_rank);
        } else if (upstream_mix) {
            dspark_joint_proj = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"),
                    { 2*n_embd + 2*dspark_markov_rank, 3*dspark_markov_rank }, 0);
            dspark_rnn_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"), { 3*dspark_markov_rank }, 0);
            dspark_markov_w2 = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab }, 0);
            dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "bias"), { n_vocab }, TENSOR_NOT_REQUIRED);
            dspark_markov_ctx_mix = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX, "weight"),
                    { hparams.dflash_n_target_layers }, 0);
            dspark_markov_dflare_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd }, 0);
        } else {
            dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
            dspark_markov_w2_s = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);

            dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
            dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

            LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
        }
    }

    if (upstream_mix) {
        dspark_mask_embed = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"),
                { n_embd, int64_t(hparams.dflash_block_size) - 1 }, 0);
        tok_norm = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), { n_embd }, TENSOR_NOT_REQUIRED);
    } else if (fork_mix) {
        const int64_t n_taps = hparams.dflash_n_target_layers;
        dspark_fuse_weight = create_tensor(tn(LLM_TENSOR_DSPARK_FUSE_WEIGHT), { n_taps, n_layer + 1 }, 0);
        dspark_mask_embed  = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBED),  { n_embd }, 0);
    }

    if (hparams.dflash2_selector_rank > 0) {
        const int64_t rank = hparams.dflash2_selector_rank;
        const char * codebook_suffix = selector_schema.selector_codebooks_have_weight_suffix ? "weight" : nullptr;
        dflash2_selector_hidden = create_tensor(tn(selector_schema.selector_hidden, "weight"), { n_embd, rank }, 0);
        dflash2_selector_pred   = create_tensor(tn(selector_schema.selector_pred, codebook_suffix), { rank, n_vocab }, 0);
        dflash2_selector_succ   = create_tensor(tn(selector_schema.selector_succ, codebook_suffix), { rank, n_vocab }, 0);
        const char * wire_schema = selector_family == llm_dflash_selector_family::upstream_compat
                ? "upstream-compatible" : "fork";
        LLAMA_LOG_INFO("%s: DFlash2 selector (rank = %lld, top-k = %u, wire schema = %s, graph = optimized fork)\n",
                __func__, (long long) rank, hparams.dflash2_selector_top_k, wire_schema);
    }

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, has_dflare ? TENSOR_NOT_REQUIRED : 0);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd },             has_dflare ? TENSOR_NOT_REQUIRED : 0); // encoder hidden_norm (after fc)
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,     "weight"), { n_embd }, 0); // decoder final norm

    // optional: reduced-vocab drafts ship their own lm head, full-vocab drafts can share the target's via ctx_other
    // a draft with its own embeddings + head references no target tensors and can run on devices the target does not use (e.g. -devd with a tensor-split target)
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), { n_embd, n_vocab_draft }, TENSOR_NOT_REQUIRED);
    if (output == nullptr && hparams.dflash_tied_output) {
        if (!tok_embd || n_vocab_draft != n_vocab) {
            throw std::runtime_error("tied DFlash output requires full-vocabulary draft embeddings");
        }
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab_draft }, TENSOR_DUPLICATED);
    }

    if (hparams.dsv4_hc_mult > 0) {
        const int64_t q_lora_rank     = hparams.n_lora_q;
        const int64_t n_ff_exp        = hparams.n_ff_exp();
        const int64_t n_expert_shared = hparams.n_expert_shared;
        const int64_t n_embd_head     = hparams.n_embd_head_k();
        const int64_t o_groups        = hparams.dsv4_o_group_count;
        const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
        const int64_t hc_mult         = hparams.dsv4_hc_mult;
        const int64_t hc_dim          = hc_mult * n_embd;
        const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

        // single-pass mHC: collapse with the last FFN pre-mix, no hc_head
        if (!hparams.dsv4_hc_single_pass) {
            hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
            hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
            hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);
        }

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
            layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
            layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
            layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
            layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        }
        return;
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa },
                hparams.dflash_shared_kv ? TENSOR_NOT_REQUIRED : 0);
        if (hparams.dflash_shared_kv && layer.wv) {
            throw std::runtime_error("DFlash k_eq_v metadata conflicts with a separate V projection");
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        if (has_dflare) {
            if (upstream_mix) {
                layer.dspark_ctx_mix = create_tensor(tn(LLM_TENSOR_DSPARK_CTX_MIX, "weight", i),
                        { hparams.dflash_n_target_layers }, 0);
            }
            layer.dflare_norm     = create_tensor(tn(upstream_mix ? LLM_TENSOR_DSPARK_CTX_NORM : LLM_TENSOR_DSPARK_DFLARE_NORM, "weight", i), { n_embd }, 0);
            layer.wk_ctx          = create_tensor(tn(LLM_TENSOR_ATTN_K_CTX,         "weight", i), { n_embd, n_embd_k_gqa }, 0);
            layer.wv_ctx          = create_tensor(tn(LLM_TENSOR_ATTN_V_CTX,         "weight", i), { n_embd, n_embd_v_gqa }, 0);
            layer.attn_k_norm_ctx = create_tensor(tn(upstream_mix ? LLM_TENSOR_DSPARK_ATTN_K_CTX_NORM : LLM_TENSOR_ATTN_K_NORM_CTX, "weight", i), { n_embd_head_k }, 0);
        }

        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.out_scale      = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), { 1 }, TENSOR_NOT_REQUIRED);
        layer.rope_freqs     = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_embd_head_k/2 }, TENSOR_NOT_REQUIRED | (i > 0 ? TENSOR_DUPLICATED : 0));

        // optional per-head attention sinks (e.g. Nemotron DSpark)
        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), { n_head }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if (hparams.dflash2_selector_rank > 0) {
            const int64_t n_groups = n_embd / hparams.dflash2_conv_group_size;
            const int64_t n_coeff  = 2 * hparams.dflash2_conv_kernel_size * n_groups;
            layer.dflash2_attn_conv_base = create_tensor(tn(selector_schema.attn_conv_base, nullptr, i),
                    { n_embd, (int64_t) hparams.dflash2_conv_kernel_size, 2 }, 0);
            layer.dflash2_attn_conv_proj = create_tensor(tn(selector_schema.attn_conv_proj, "weight", i),
                    { n_embd, n_coeff }, 0);
            layer.dflash2_ffn_conv_base = create_tensor(tn(selector_schema.ffn_conv_base, nullptr, i),
                    { n_embd, (int64_t) hparams.dflash2_conv_kernel_size, 2 }, 0);
            layer.dflash2_ffn_conv_proj = create_tensor(tn(selector_schema.ffn_conv_proj, "weight", i),
                    { n_embd, n_coeff }, 0);
        }
    }
}

template <>
ggml_tensor * llama_model_dflash::graph<true>::build_inp_embd_enc() const {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    auto inp_target = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// DFlash Encoder: processes target model features through feature fusion layer
template <>
llama_model_dflash::graph<true>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inp_embd_enc();

    cur = build_lora_mm(model.fc, cur, model.fc_s, model.fc_in_s);
    cb(cur, "fc_out", -1);

    cur = build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    cb(cur, "enc_norm_out", -1);

    ggml_set_output(cur);
    res->t_h_nextn = cur;

    ggml_build_forward_expand(gf, cur);
}

// rows / tokens past the single-graph fused cycle's injection prefix [0, n_inj)
static ggml_tensor * dflash_noise_rows(ggml_context * ctx, ggml_tensor * t, int64_t n_inj) {
    return n_inj > 0 ? ggml_view_2d(ctx, t, t->ne[0], t->ne[1] - n_inj, t->nb[1], (size_t) n_inj * t->nb[1]) : t;
}

static ggml_tensor * dflash_noise_tokens(ggml_context * ctx, ggml_tensor * t, int64_t n_inj) {
    return n_inj > 0 ? ggml_view_1d(ctx, t, t->ne[0] - n_inj, (size_t) n_inj * t->nb[0]) : t;
}

// Injection-graph feature input, three flavors:
//   * staged (fused + inject_stage bound): gather rows on-device from the target's
//     capture stage via a per-decode row-index input — no host feature upload at all
//   * fused: raw concatenated target features from the batch (H2D), fc + enc-norm here
//   * unfused: pre-encoded g rows from the batch (H2D)
// staged-rows gather + encoder (fc + enc-norm): shared by the standalone staged inject
// graph and the fused-cycle inject rows so the two paths' math cannot drift
static ggml_tensor * build_dflash_raw_staged_gather(llm_graph_context & g, ggml_tensor * stage, int64_t n_rows) {
    auto inp = std::make_unique<llm_graph_input_dflash_stage_rows>(g.cparams);
    inp->rows = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, n_rows);
    ggml_set_input(inp->rows);
    ggml_tensor * cur = ggml_get_rows(g.ctx0, stage, inp->rows);
    g.res->add_input(std::move(inp));
    g.cb(cur, "inp_g_embeddings", -1);
    return cur;
}

static ggml_tensor * build_dflare_mix(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * raw_taps,
        int64_t row_idx,
        ggml_tensor * dflare_norm_w,
        int il) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t n_embd = g.hparams.n_embd;
    const int64_t n_taps = g.hparams.dflash_n_target_layers;
    const int64_t n_rows = raw_taps->ne[1];
    GGML_ASSERT(raw_taps->ne[0] == n_embd * n_taps);
    ggml_tensor * alpha_row;
    if (model.dspark_fuse_weight) {
        GGML_ASSERT(row_idx >= 0 && row_idx < model.dspark_fuse_weight->ne[1]);
        alpha_row = ggml_view_1d(ctx0, model.dspark_fuse_weight, n_taps, row_idx * model.dspark_fuse_weight->nb[1]);
    } else {
        alpha_row = il < 0 ? model.dspark_markov_ctx_mix : model.layers.at(il).dspark_ctx_mix;
    }
    ggml_tensor * taps_3d = ggml_reshape_3d(ctx0, raw_taps, n_embd, n_taps, n_rows);
    ggml_tensor * weighted = ggml_mul(ctx0, taps_3d, ggml_reshape_3d(ctx0, alpha_row, 1, n_taps, 1));

    ggml_tensor * tap0 = ggml_view_2d(ctx0, weighted, n_embd, n_rows, weighted->nb[2], 0);
    ggml_tensor * mixed = n_taps == 1 ? ggml_cont(ctx0, tap0) : tap0;
    for (int64_t k = 1; k < n_taps; ++k) {
        ggml_tensor * tap_k = ggml_view_2d(ctx0, weighted, n_embd, n_rows,
                weighted->nb[2], (size_t) k * weighted->nb[1]);
        mixed = ggml_add(ctx0, mixed, tap_k);
    }
    return g.build_norm(mixed, dflare_norm_w, nullptr, LLM_NORM_RMS, il);
}

static ggml_tensor * build_dflash_raw_inject_input(llm_graph_context & g) {
    const auto & cparams = g.cparams;
    if (cparams.dflash_fused_inject && cparams.dflash_inject_stage) {
        return build_dflash_raw_staged_gather(g, cparams.dflash_inject_stage, g.n_tokens);
    }
    const int64_t n_embd_in = g.hparams.n_embd_inp_enc();
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_in);
    inp->embd = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd_in, g.n_tokens);
    ggml_set_input(inp->embd);
    ggml_tensor * cur = inp->embd;
    g.res->add_input(std::move(inp));
    g.cb(cur, "inp_g_embeddings", -1);
    return cur;
}

static ggml_tensor * build_dflash_staged_enc(llm_graph_context & g, const llama_model & model,
        ggml_tensor * stage, int64_t n_rows) {
    ggml_tensor * cur = build_dflash_raw_staged_gather(g, stage, n_rows);

    cur = g.build_lora_mm(model.fc, cur, model.fc_s, model.fc_in_s);
    g.cb(cur, "fc_out", -1);

    cur = g.build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    g.cb(cur, "enc_norm_out", -1);

    return cur;
}

static ggml_tensor * build_dflash_inject_input(llm_graph_context & g, const llama_model & model, int64_t n_embd) {
    const auto & cparams = g.cparams;
    const bool fused = cparams.dflash_fused_inject;

    if (fused && cparams.dflash_inject_stage) {
        return build_dflash_staged_enc(g, model, cparams.dflash_inject_stage, g.n_tokens);
    }

    const int64_t n_embd_in = fused ? g.hparams.n_embd_inp_enc() : n_embd;
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_in);
    inp->embd = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd_in, g.n_tokens);
    ggml_set_input(inp->embd);
    ggml_tensor * cur = inp->embd;
    g.res->add_input(std::move(inp));
    g.cb(cur, "inp_g_embeddings", -1);

    if (fused) {
        cur = g.build_lora_mm(model.fc, cur, model.fc_s, model.fc_in_s);
        g.cb(cur, "fc_out", -1);

        cur = g.build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
        g.cb(cur, "enc_norm_out", -1);
    }

    return cur;
}

// Apply one side of DFlash2's learned two-tap grouped convolution. The token
// graph is one independent anchor+mask block; injection uses a separate embd
// graph and therefore never enters here. Keeping that invariant explicit also
// prevents the previous-token tap from crossing request/block boundaries.
static ggml_tensor * build_dflash2_grouped_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * projected,
        ggml_tensor * base,
        int side) {
    const auto & hp = g.hparams;
    const int64_t n_embd     = hp.n_embd;
    const int64_t group_size = hp.dflash2_conv_group_size;
    const int64_t n_groups   = n_embd / group_size;
    const int64_t taps       = hp.dflash2_conv_kernel_size;
    const int64_t n_tokens   = hidden->ne[1];
    const int64_t block_size = g.cparams.dflash_block_size > 0
        ? g.cparams.dflash_block_size : hp.dflash_block_size;

    GGML_ASSERT(side == 0 || side == 1);
    GGML_ASSERT(taps == 2);
    GGML_ASSERT(hidden->ne[0] == n_embd);
    GGML_ASSERT(projected->ne[0] == 2 * taps * n_groups);

    const char * fused_env = std::getenv("GGML_DFLASH2_FUSED_CONV");
    if (!fused_env || std::atoi(fused_env) != 0) {
        if (!ggml_is_contiguous(hidden)) {
            hidden = ggml_cont(g.ctx0, hidden);
        }
        if (!ggml_is_contiguous(projected)) {
            projected = ggml_cont(g.ctx0, projected);
        }
        return ggml_dflash2_conv(g.ctx0, hidden, projected, base,
                side, group_size, block_size);
    }

    ggml_tensor * blocks = ggml_reshape_3d(g.ctx0, hidden, group_size, n_groups, n_tokens);

    const size_t delta_side_off = (size_t) side * taps * n_groups * projected->nb[0];
    ggml_tensor * delta = ggml_view_4d(g.ctx0, projected, 1, n_groups, taps, n_tokens,
            projected->nb[0], n_groups * projected->nb[0], projected->nb[1], delta_side_off);
    delta = ggml_repeat_4d(g.ctx0, delta, group_size, n_groups, taps, n_tokens);

    ggml_tensor * base_side = ggml_view_4d(g.ctx0, base,
            group_size, n_groups, taps, 1,
            group_size * base->nb[0], base->nb[1], base->nb[2], (size_t) side * base->nb[2]);
    base_side = ggml_cast(g.ctx0, base_side, projected->type);

    ggml_tensor * coeff = ggml_add(g.ctx0, delta, base_side);
    ggml_tensor * c0 = ggml_view_3d(g.ctx0, coeff, group_size, n_groups, n_tokens,
            coeff->nb[1], coeff->nb[3], 0);
    ggml_tensor * c1 = ggml_view_3d(g.ctx0, coeff, group_size, n_groups, n_tokens,
            coeff->nb[1], coeff->nb[3], coeff->nb[2]);

    // Shift once, then mask every block anchor. This keeps graph size constant
    // when reservation covers a large ubatch (the prototype emitted one concat
    // chain per reserved block and could exhaust the graph-node budget).
    GGML_ASSERT(block_size > 1);
    ggml_tensor * first = ggml_view_3d(g.ctx0, blocks, group_size, n_groups, 1,
            blocks->nb[1], blocks->nb[2], 0);
    ggml_tensor * shifted = ggml_scale(g.ctx0, first, 0.0f);
    ggml_tensor * prior = ggml_view_3d(g.ctx0, blocks, group_size, n_groups, n_tokens - 1,
            blocks->nb[1], blocks->nb[2], 0);
    shifted = ggml_concat(g.ctx0, shifted, prior, 2);

    if (n_tokens != block_size) {
        ggml_tensor * position_mask = ggml_arange(g.ctx0, 0.0f, (float) block_size, 1.0f);
        position_mask = ggml_clamp(g.ctx0, position_mask, 0.0f, 1.0f);
        position_mask = ggml_reshape_3d(g.ctx0, position_mask, 1, 1, block_size);
        // Reservation probes are not required to be complete DFlash2 blocks. Tile
        // the anchor mask through the next whole block and slice it back so those
        // generic shapes still reserve a valid graph without changing runtime math.
        const int64_t mask_tokens = ((n_tokens + block_size - 1) / block_size) * block_size;
        position_mask = ggml_repeat_4d(g.ctx0, position_mask, 1, 1, mask_tokens, 1);
        position_mask = ggml_view_3d(g.ctx0, position_mask, 1, 1, n_tokens,
                position_mask->nb[1], position_mask->nb[2], 0);
        shifted = ggml_mul(g.ctx0, shifted, position_mask);
    }

    ggml_tensor * out = ggml_add(g.ctx0,
            ggml_mul(g.ctx0, c0, blocks),
            ggml_mul(g.ctx0, c1, shifted));
    return ggml_reshape_2d(g.ctx0, out, n_embd, n_tokens);
}

static ggml_tensor * llm_build_dflash2_conv_prepare(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * base,
        ggml_tensor * projection,
        ggml_tensor * projection_s,
        ggml_tensor ** coefficients) {
    *coefficients = g.build_lora_mm(projection, hidden, projection_s);
    return build_dflash2_grouped_conv(g, hidden, *coefficients, base, 0);
}

static ggml_tensor * llm_build_dflash2_conv_finish(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * coefficients,
        ggml_tensor * base) {
    return build_dflash2_grouped_conv(g, hidden, coefficients, base, 1);
}

// DSpark Markov head geometry: the n_tok noise rows of the ubatch as n_blocks equal blocks of block_drafts
// rows (anchor + drafted positions); false when a block outgrows the trained block_size (no head)
static bool dspark_blocks(const llm_graph_context & g, const llama_model & model, int64_t n_tok,
        int64_t & n_blocks, int64_t & block_drafts) {
    n_blocks = g.ubatch.n_seqs_unq;
    if (g.cparams.dflash_oneg_n_inject > 0) {
        n_blocks -= 1; // fused cycles carry a scratch padding seq that has no noise rows
    }
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    block_drafts = n_tok / n_blocks;
    return block_drafts <= (int64_t) model.hparams.dflash_block_size;
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position.
// t_logits / conf_inp may hold only the first n_pos rows of every block (the rows the draft loop reads);
// the result is zero-padded back to full blocks.
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens,
        ggml_tensor * conf_inp) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    ggml_tensor * base = res->t_logits; // [n_vocab, n_blocks*n_pos]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = tokens->ne[0];

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg     = sample_from_anchor ? 0 : 1;

    int64_t n_blocks, block_drafts;
    if (!dspark_blocks(g, model, n_tok, n_blocks, block_drafts)) {
        return;
    }
    if (n_blocks > 1 && g.ubatch.seq_id && g.ubatch.n_seq_id) {
        const int64_t tok_off = g.cparams.dflash_oneg_stage ? g.cparams.dflash_oneg_n_inject : 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int64_t base_t = tok_off + b * block_drafts;
            GGML_ASSERT(base_t + block_drafts <= g.ubatch.n_tokens && g.ubatch.n_seq_id[base_t] > 0);
            const llama_seq_id s0 = g.ubatch.seq_id[base_t][0];
            for (int64_t k = 1; k < block_drafts; ++k) {
                GGML_ASSERT(g.ubatch.n_seq_id[base_t + k] > 0 && g.ubatch.seq_id[base_t + k][0] == s0 &&
                            "DSpark markov head requires equal-width contiguous sequence blocks");
            }
        }
    }
    const int64_t n_pos = base->ne[1] / n_blocks;
    GGML_ASSERT(n_pos <= block_drafts && base->ne[1] == n_pos * n_blocks);

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) n_pos * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
        if (has_conf) {
            cat_conf = ggml_sigmoid(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0)));
        }
    }

    // TODO: the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = i_draft_beg; i < n_pos; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev);                          // [R, n_blocks]
        ggml_tensor * bias    = g.build_lora_mm(w2, w1_prev, model.dspark_markov_w2_s); // [n_vocab_draft, n_blocks]
        if (model.d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) n_pos * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), w1_prev, 0);
            ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (i + 1 < n_pos) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    // cat is position-major; restore ubatch block-major order, unread positions zero
    const auto to_blocks = [&](ggml_tensor * t) {
        t = n_blocks > 1
            ? ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, t, t->ne[0], n_blocks, n_pos), 0, 2, 1, 3))
            : ggml_reshape_3d(ctx0, t, t->ne[0], n_pos, 1); // [w, n_pos, n_blocks]
        if (n_pos < block_drafts) {
            t = ggml_pad(ctx0, t, 0, block_drafts - n_pos, 0, 0);
        }
        return ggml_reshape_2d(ctx0, t, t->ne[0], n_tok);
    };
    ggml_tensor * out = to_blocks(cat);

    if (has_conf) {
        ggml_tensor * conf = to_blocks(cat_conf);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

// Inkling-2 DSpark recurrent (`rnn_hidden`) Markov head:
//   ctx[i]    = rnn_proj_ctx @ [hidden[i]; f_rnn] + rnn_proj_b   (computed once for all draft steps)
//   raw       = rnn_proj_state @ [state; markov_w1[prev]] + ctx[i]
//   gate      = sigmoid(raw[0:R]), cand = tanh(raw[R:2R]), latent = tanh(raw[2R:3R])
//   state     = gate * state + (1 - gate) * cand
//   bias      = fold_w @ latent + fold_b   (or lm_head @ (hidden_out @ latent + hidden_out_b))
//   logits[i] = softcap(base[i] + bias, cap)
//   prev      = argmax(logits[i])
static void build_dspark_rnn_markov_head(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * f_rnn,
        ggml_tensor * output,
        ggml_tensor * output_s,
        ggml_tensor * output_in_s) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * base = res->t_logits; // [n_vocab_real, n_tok]
    ggml_tensor * hidden = res->t_embd; // [n_embd, n_tok]
    GGML_ASSERT(w1 && (model.dspark_joint_proj || (model.dspark_rnn_proj_state && model.dspark_rnn_proj_ctx)) && model.dspark_rnn_proj_b);

    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = hidden->ne[1];
    const int64_t n_embd  = hidden->ne[0];
    const int64_t rank    = w1->ne[0];

    const auto it = model.gguf_kv.find("dflash.block_size");
    const int64_t block_size = it != model.gguf_kv.end()
        ? std::stoi(it->second)
        : (int64_t) g.hparams.dflash_block_size;
    GGML_ASSERT(block_size > 1);

    int64_t n_blocks = g.ubatch.n_seqs_unq;
    if (g.cparams.dflash_oneg_n_inject > 0) {
        n_blocks -= 1; // fused cycles carry a scratch padding seq with no noise rows
    }
    if (n_blocks <= 0 || n_tok % n_blocks != 0) {
        return;
    }

    const int64_t block_drafts = n_tok / n_blocks;
    // Inkling-2 DSpark uses bonus-anchor layout (sample_from_anchor = false):
    // slot 0 is the anchor token, slots 1..block_drafts-1 are the n_steps draft predictions.
    if (block_drafts <= 1 || block_drafts > block_size) {
        return;
    }
    // Verify equal-width contiguous sequence blocks in ubatch (ragged multi-seq batches must be grouped by caller).
    if (n_blocks > 1 && g.ubatch.seq_id && g.ubatch.n_seq_id) {
        const int64_t tok_off = g.cparams.dflash_oneg_stage ? g.cparams.dflash_oneg_n_inject : 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int64_t base_t = tok_off + b * block_drafts;
            if (base_t + block_drafts > g.ubatch.n_tokens || g.ubatch.n_seq_id[base_t] <= 0) {
                return;
            }
            const llama_seq_id s0 = g.ubatch.seq_id[base_t][0];
            for (int64_t k = 1; k < block_drafts; ++k) {
                if (g.ubatch.n_seq_id[base_t + k] <= 0 || g.ubatch.seq_id[base_t + k][0] != s0) {
                    GGML_ASSERT(false && "DSpark RNN markov head requires equal-width contiguous sequence blocks");
                }
            }
        }
    }
    const int64_t n_steps = block_drafts - 1;

    // Resolve per-block f_rnn [n_embd, n_blocks] gathered by each block's actual seq_id (graph-reusable)
    if (f_rnn == nullptr) {
        if (g.cparams.dspark_f_rnn != nullptr && g.cparams.dspark_f_rnn->ne[1] > 0) {
            const int64_t tok_off = g.cparams.dflash_oneg_stage ? g.cparams.dflash_oneg_n_inject : 0;
            auto inp_seq = std::make_unique<llm_graph_input_dspark_seq_ids<false>>(
                    n_blocks, tok_off, block_drafts, g.cparams.dspark_f_rnn->ne[1]);
            inp_seq->seq_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_blocks);
            ggml_set_input(inp_seq->seq_ids);
            f_rnn = ggml_get_rows(ctx0, g.cparams.dspark_f_rnn, inp_seq->seq_ids);
            g.res->add_input(std::move(inp_seq));
        } else {
            f_rnn = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_blocks), 0.0f);
        }
    } else if (f_rnn->ne[1] != n_blocks) {
        f_rnn = ggml_repeat_4d(ctx0, f_rnn, n_embd, n_blocks, 1, 1);
    }

    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride  = (size_t) block_drafts * base->nb[1];

    // Anchor token (slot 0 of each block) initializes `prev`
    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    // Precompute rnn_proj_ctx @ [hidden[1..block_drafts-1]; f_rnn] + rnn_proj_b for all steps at once
    ggml_tensor * hidden_steps = ggml_view_3d(ctx0, hidden,
            n_embd, n_steps, n_blocks,
            hidden->nb[1], (size_t) block_drafts * hidden->nb[1], hidden->nb[1]);
    if (!ggml_is_contiguous(hidden_steps)) {
        hidden_steps = ggml_cont(ctx0, hidden_steps);
    }
    ggml_tensor * f_rnn_rep = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, f_rnn, n_embd, 1, n_blocks),
            n_embd, n_steps, n_blocks, 1);
    ggml_tensor * ctx_inp = ggml_reshape_2d(ctx0,
            ggml_concat(ctx0, hidden_steps, f_rnn_rep, 0),
            2 * n_embd, n_steps * n_blocks);
    ggml_tensor * rnn_ctx = model.dspark_joint_proj ? ctx_inp : ggml_add(ctx0,
            ggml_mul_mat(ctx0, model.dspark_rnn_proj_ctx, ctx_inp), model.dspark_rnn_proj_b);
    rnn_ctx = ggml_reshape_3d(ctx0, rnn_ctx, rnn_ctx->ne[0], n_steps, n_blocks);

    // Fast ids-only GPU argmax path for greedy single-block DSpark: avoids materializing
    // [n_vocab, block_drafts] concatenated logits (6.4 MB) and the redundant 8-row argmax_ext kernel.
    const bool ids_only = (n_blocks == 1 && g.cparams.dflash_argmax &&
            g.cparams.dflash_topk <= 1 && g.cparams.dflash_sample_temp <= 0.0f);

    // Slot 0 (anchor): pass base logits through untouched (unread by consumer)
    ggml_tensor * cat    = ids_only ? nullptr : ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
    ggml_tensor * id_cat = ids_only ? prev    : nullptr;

    ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
    ggml_build_forward_expand(g.gf, rnn_ctx);
    ggml_build_forward_expand(g.gf, state);
    const float cap = g.hparams.f_final_logit_softcapping;

    for (int64_t s = 0; s < n_steps; ++s) {
        const int64_t i = s + 1;

        ggml_tensor * w1_prev  = ggml_get_rows(ctx0, w1, prev);              // [rank, n_blocks]
        ggml_tensor * step_inp = ggml_concat(ctx0, state, w1_prev, 0);       // [2*rank, n_blocks]
        ggml_tensor * ctx_s    = ggml_view_2d(ctx0, rnn_ctx, rnn_ctx->ne[0], n_blocks,
                rnn_ctx->nb[2], (size_t) s * rnn_ctx->nb[1]);
        ggml_tensor * raw;
        if (model.dspark_joint_proj) {
            // Upstream stores [state, previous token, hidden, context] in one quantized matrix.
            ggml_tensor * joint = ggml_concat(ctx0, step_inp, ctx_s, 0);
            raw = ggml_add(ctx0, ggml_mul_mat(ctx0, model.dspark_joint_proj, joint), model.dspark_rnn_proj_b);
        } else {
            raw = ggml_add(ctx0, ggml_mul_mat(ctx0, model.dspark_rnn_proj_state, step_inp), ctx_s);
        }

        ggml_tensor * raw_gate = ggml_cont(ctx0, ggml_view_2d(ctx0, raw, rank, n_blocks, raw->nb[1], (size_t) 0 * rank * raw->nb[0]));
        ggml_tensor * raw_cand = ggml_cont(ctx0, ggml_view_2d(ctx0, raw, rank, n_blocks, raw->nb[1], (size_t) 1 * rank * raw->nb[0]));
        ggml_tensor * raw_out  = ggml_cont(ctx0, ggml_view_2d(ctx0, raw, rank, n_blocks, raw->nb[1], (size_t) 2 * rank * raw->nb[0]));

        ggml_tensor * gate       = ggml_sigmoid(ctx0, raw_gate);
        ggml_tensor * cand       = ggml_tanh   (ctx0, raw_cand);
        ggml_tensor * latent     = ggml_tanh   (ctx0, raw_out);
        ggml_tensor * one_m_gate = ggml_scale_bias(ctx0, gate, -1.0f, 1.0f);
        state = ggml_add(ctx0, ggml_mul(ctx0, gate, state), ggml_mul(ctx0, one_m_gate, cand));
        // Expand state & latent together in deterministic order so backends can fuse the 13-op RNN step into 1 kernel.
        ggml_build_forward_expand(g.gf, latent);
        ggml_build_forward_expand(g.gf, state);

        ggml_tensor * bias;
        if (model.dspark_joint_proj) {
            bias = ggml_mul_mat(ctx0, model.dspark_markov_w2, latent);
            if (model.dspark_markov_w2_b) {
                bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
            }
        } else if (model.dspark_fold_w != nullptr) {
            bias = ggml_mul_mat(ctx0, model.dspark_fold_w, latent); // [n_vocab, n_blocks]
            if (model.dspark_fold_b != nullptr) {
                bias = ggml_add(ctx0, bias, model.dspark_fold_b);
            }
        } else {
            ggml_tensor * h_out = ggml_mul_mat(ctx0, model.dspark_hidden_out, latent);
            if (model.dspark_hidden_out_b != nullptr) {
                h_out = ggml_add(ctx0, h_out, model.dspark_hidden_out_b);
            }
            bias = g.build_lora_mm(output, h_out, output_s, output_in_s);
            if (n_vocab < bias->ne[0]) {
                bias = ggml_cont(ctx0, ggml_view_2d(ctx0, bias, n_vocab, n_blocks, bias->nb[1], 0));
            }
        }

        const int64_t base_col = (ids_only && base->ne[1] == n_steps) ? s : i;
        ggml_tensor * base_i = (n_blocks == 1)
            ? ggml_view_1d(ctx0, base, n_vocab, (size_t) base_col * base->nb[1])
            : ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, (size_t) i * base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        // cap * tanh(x / cap) is strictly monotone for cap > 0, so greedy argmax is invariant.
        if (cap != 0.0f && !(ids_only && cap > 0.0f)) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f / cap)), cap);
        }

        if (ids_only) {
            prev = ggml_argmax(ctx0, col);
            ggml_build_forward_expand(g.gf, prev);
            id_cat = ggml_concat(ctx0, id_cat, prev, 0);
        } else {
            cat = ggml_concat(ctx0, cat, col, 1);

            if (s + 1 < n_steps) {
                prev = ggml_argmax(ctx0, col);
            }
        }
    }

    if (ids_only) {
        res->t_logits_argmax = id_cat;
        ggml_build_forward_expand(g.gf, id_cat);
        return;
    }

    ggml_tensor * out = cat;
    if (n_blocks > 1) {
        out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
        out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
        out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

// DFlash decoder, dual-mode by batch type:
// DFlash decoder, dual-mode by batch type:
//   * embd batch  -> fused target features: project + inject K/V into the cache.
//   * token batch -> noise-block diffusion: attend over [committed, MASK...] to generate draft tokens
template <>
llama_model_dflash::graph<false>::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp_pos  = build_inp_pos();

    // optional iSWA: pick the matching attention input
    const bool use_iswa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;

    llm_graph_input_attn_kv      * inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f/sqrtf(float(n_embd_head));

    // drafts for M-RoPE targets use degenerate sections (temporal dim only)
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto build_rope = [&](ggml_tensor * cur, ggml_tensor * pos, int il) {
        return rope_type == GGML_ROPE_TYPE_MROPE
            ? ggml_rope_multi(ctx0, cur, pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow)
            : ggml_rope_ext(ctx0, cur, pos, model.layers[il].rope_freqs,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
    };

    const bool has_dflare = llama_model_dspark_has_dflare(&model);

    // KV cache injection
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd) {
        ggml_tensor * inp_g   = has_dflare ? nullptr : build_dflash_inject_input(*this, model, n_embd);
        ggml_tensor * inp_raw = has_dflare ? build_dflash_raw_inject_input(*this) : nullptr;
        ggml_tensor * last_ctx = inp_g;

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * ctx_in = has_dflare
                ? build_dflare_mix(*this, model, inp_raw, il, layer.dflare_norm, il)
                : inp_g;
            last_ctx = ctx_in;
            ggml_tensor * wk_use = (has_dflare && layer.wk_ctx) ? layer.wk_ctx : layer.wk;
            ggml_tensor * wv_use = (has_dflare && layer.wv_ctx) ? layer.wv_ctx : layer.wv;
            ggml_tensor * kn_use = (has_dflare && layer.attn_k_norm_ctx) ? layer.attn_k_norm_ctx : layer.attn_k_norm;

            ggml_tensor * Kcur = build_lora_mm(wk_use, ctx_in, has_dflare ? nullptr : layer.wk_s, has_dflare ? nullptr : layer.wk_in_s);
            const bool shared_kv = hparams.dflash_shared_kv && !has_dflare;
            ggml_tensor * Vcur = shared_kv ? Kcur : build_lora_mm(wv_use, ctx_in, has_dflare ? nullptr : layer.wv_s, has_dflare ? nullptr : layer.wv_in_s);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, kn_use, NULL, LLM_NORM_RMS, il);
            if (shared_kv) {
                Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            }
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_injected", il);
            cb(Vcur, "Vcur_injected", il);

            if (use_iswa) {
                // route each layer's K/V to its sub-cache: SWA layers -> sliding cache, full -> dense
                const bool    is_swa = hparams.is_swa(il);
                const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
                // rotate K/V into the cache's rotated space
                ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa : inp_attn_iswa->self_k_rot;
                ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa : inp_attn_iswa->self_v_rot;
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
            } else {
                // rotate K/V into the cache's rotated space
                if (inp_attn->self_k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot);
                }
                if (inp_attn->self_v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot);
                }
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
            }
        }

        if (has_dflare && model.dspark_markov_dflare_norm != nullptr && cparams.dspark_f_rnn != nullptr) {
            ggml_tensor * last_raw = ggml_view_2d(ctx0, inp_raw, inp_raw->ne[0], 1,
                    inp_raw->nb[1], (size_t) (n_tokens - 1) * inp_raw->nb[1]);
            ggml_tensor * f_rnn_new = build_dflare_mix(*this, model, last_raw, n_layer, model.dspark_markov_dflare_norm, -1);
            auto inp_seq = std::make_unique<llm_graph_input_dspark_seq_ids<true>>(
                    1, n_tokens - 1, 1, cparams.dspark_f_rnn->ne[1]);
            inp_seq->seq_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, 1);
            ggml_set_input(inp_seq->seq_ids);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, cparams.dspark_f_rnn, f_rnn_new, inp_seq->seq_ids));
            res->add_input(std::move(inp_seq));
        }

        ggml_tensor * out_emb = last_ctx;
        res->t_embd = out_emb;

        ggml_build_forward_expand(gf, out_emb);
        return;
    }

    // tok_embd from the target model — llama_model_share_tensors fills model.tok_embd
    // with a drafter-schedulable pointer/copy; the raw ctx_other fallback references the
    // target tensor directly and aborts at sched split when it lives on a device this
    // context cannot schedule (e.g. -sm layer target + pinned drafter)
    auto * tok_embd = model.tok_embd;
    auto * tok_norm = model.tok_norm;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
        if (tok_norm == nullptr) {
            tok_norm = model_other->tok_norm;
        }
    }

    // single-graph fused cycle: rows [0, n_inj) are staged KV injections gathered from
    // the carry tensor (their token ids are placeholders, their attention output is
    // discarded), rows [n_inj, n_tokens) are the noise block. The constant n_inj keeps
    // one token-graph topology across generation cycles.
    const int64_t n_inj = cparams.dflash_oneg_stage ? cparams.dflash_oneg_n_inject : 0;
    GGML_ASSERT(n_inj < n_tokens);
    const int64_t n_noise = n_tokens - n_inj;

    ggml_tensor * inp_g     = nullptr;
    ggml_tensor * inp_raw   = nullptr;
    ggml_tensor * f_rnn_cur = nullptr;
    if (n_inj > 0) {
        if (has_dflare) {
            inp_raw = build_dflash_raw_staged_gather(*this, cparams.dflash_oneg_stage, n_inj);
            if (model.dspark_markov_dflare_norm != nullptr) {
                ggml_tensor * last_raw = ggml_view_2d(ctx0, inp_raw, inp_raw->ne[0], 1,
                        inp_raw->nb[1], (size_t) (n_inj - 1) * inp_raw->nb[1]);
                f_rnn_cur = build_dflare_mix(*this, model, last_raw, n_layer, model.dspark_markov_dflare_norm, -1);
                if (cparams.dspark_f_rnn != nullptr) {
                    auto inp_seq = std::make_unique<llm_graph_input_dspark_seq_ids<true>>(
                            1, n_inj, 1, cparams.dspark_f_rnn->ne[1]);
                    inp_seq->seq_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, 1);
                    ggml_set_input(inp_seq->seq_ids);
                    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, cparams.dspark_f_rnn, f_rnn_cur, inp_seq->seq_ids));
                    res->add_input(std::move(inp_seq));
                }
            }
        } else {
            inp_g = build_dflash_staged_enc(*this, model, cparams.dflash_oneg_stage, n_inj);
        }
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    ggml_tensor * inp_tokens = inp->tokens;

    // The injection prefix only writes K/V from inp_g/inp_raw. It has no live hidden
    // stream: keep residuals/projections on the noise rows throughout the graph.
    ggml_tensor * noise_tokens = dflash_noise_tokens(ctx0, inp->tokens, n_inj);
    ggml_tensor * inpL = nullptr;
    if (model.dspark_mask_embed != nullptr) {
        int64_t n_blocks_emb = ubatch.n_seqs_unq - (n_inj > 0 ? 1 : 0);
        if (n_blocks_emb <= 0) {
            n_blocks_emb = 1;
        }
        const int64_t blk_sz = n_noise / n_blocks_emb;
        if (blk_sz >= 2 && blk_sz <= (int64_t) hparams.dflash_block_size && n_noise == n_blocks_emb * blk_sz) {
            ggml_tensor * anchor_toks = ggml_cont_1d(ctx0,
                    ggml_view_2d(ctx0, noise_tokens, 1, n_blocks_emb, (size_t) blk_sz * noise_tokens->nb[0], 0),
                    n_blocks_emb);
            ggml_tensor * anchor_emb = build_get_rows_embd(tok_embd, anchor_toks);
            if (tok_norm != nullptr) {
                anchor_emb = build_norm(anchor_emb, tok_norm, nullptr, LLM_NORM_RMS, -1);
            }
            ggml_tensor * anchor_3d = ggml_reshape_3d(ctx0, anchor_emb, n_embd, 1, n_blocks_emb);
            ggml_tensor * mask = model.dspark_mask_embed;
            if (model.dspark_joint_proj) {
                mask = ggml_view_2d(ctx0, mask, n_embd, blk_sz - 1, mask->nb[1], 0);
                mask = ggml_cast(ctx0, mask, GGML_TYPE_F32);
            }
            ggml_tensor * masks_3d  = ggml_repeat_4d(ctx0, mask,
                    n_embd, blk_sz - 1, n_blocks_emb, 1);
            inpL = ggml_reshape_2d(ctx0, ggml_concat(ctx0, anchor_3d, masks_3d, 1), n_embd, n_noise);
        } else {
            inpL = build_get_rows_embd(tok_embd, noise_tokens);
            if (tok_norm != nullptr) {
                inpL = build_norm(inpL, tok_norm, nullptr, LLM_NORM_RMS, -1);
            }
        }
    } else {
        inpL = build_get_rows_embd(tok_embd, noise_tokens);
        if (tok_norm != nullptr) {
            inpL = build_norm(inpL, tok_norm, nullptr, LLM_NORM_RMS, -1);
        }
    }
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_coeff = nullptr;
        ggml_tensor * attn_inp = noise_norm;
        if (layer.dflash2_attn_conv_base) {
            attn_inp = llm_build_dflash2_conv_prepare(*this, noise_norm,
                    layer.dflash2_attn_conv_base, layer.dflash2_attn_conv_proj,
                    layer.dflash2_attn_conv_proj_s, &attn_coeff);
            cb(attn_inp, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, attn_inp, layer.wq_s, layer.wq_in_s);
        ggml_tensor * Kcur;
        ggml_tensor * Vcur;
        const bool shared_kv = hparams.dflash_shared_kv && !has_dflare;
        if (has_dflare && inp_raw != nullptr) {
            // Emit attn_inp projections (Q, K_blk, V_blk) consecutively and ctx_il projections (K_ctx, V_ctx)
            // consecutively so backends fuse them into 2 packed multi-GEMMs instead of 5 separate launches.
            ggml_tensor * K_blk_raw = build_lora_mm(layer.wk, attn_inp);
            ggml_tensor * V_blk_raw = build_lora_mm(layer.wv, attn_inp);
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, K_blk_raw);
            ggml_build_forward_expand(gf, V_blk_raw);

            ggml_tensor * ctx_il = build_dflare_mix(*this, model, inp_raw, il, layer.dflare_norm, il);
            ggml_tensor * K_ctx_raw = build_lora_mm(layer.wk_ctx, ctx_il);
            ggml_tensor * V_ctx_raw = build_lora_mm(layer.wv_ctx, ctx_il);
            ggml_build_forward_expand(gf, K_ctx_raw);
            ggml_build_forward_expand(gf, V_ctx_raw);

            if (n_inj > 0) {
                Qcur = ggml_pad_ext(ctx0, Qcur, 0, 0, n_inj, 0, 0, 0, 0, 0);
            }
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
            Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);

            ggml_tensor * K_ctx = ggml_reshape_3d(ctx0, K_ctx_raw, n_embd_head, n_head_kv, n_inj);
            K_ctx = build_norm(K_ctx, layer.attn_k_norm_ctx, NULL, LLM_NORM_RMS, il);
            ggml_tensor * V_ctx = ggml_reshape_3d(ctx0, V_ctx_raw, n_embd_head, n_head_kv, n_inj);

            ggml_tensor * K_blk = ggml_reshape_3d(ctx0, K_blk_raw, n_embd_head, n_head_kv, n_noise);
            K_blk = build_norm(K_blk, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            ggml_tensor * V_blk = ggml_reshape_3d(ctx0, V_blk_raw, n_embd_head, n_head_kv, n_noise);

            Kcur = ggml_concat(ctx0, K_ctx, K_blk, 2);
            Vcur = ggml_concat(ctx0, V_ctx, V_blk, 2);
        } else {
            // Emit attn_inp projections (Q, K_blk, V_blk) consecutively and inp_g projections (K_inj, V_inj)
            // consecutively so backends fuse them into packed multi-GEMMs instead of separate launches.
            ggml_tensor * K_blk_raw = build_lora_mm(layer.wk, attn_inp, layer.wk_s, layer.wk_in_s);
            ggml_tensor * V_blk_raw = shared_kv ? K_blk_raw : build_lora_mm(layer.wv, attn_inp, layer.wv_s, layer.wv_in_s);
            ggml_build_forward_expand(gf, Qcur);
            ggml_build_forward_expand(gf, K_blk_raw);
            if (!shared_kv) {
                ggml_build_forward_expand(gf, V_blk_raw);
            }

            if (inp_g) {
                // K/V rows [0, n_inj) come from the encoder output (injection), the rest
                // from the noise tokens — per-row math matches both standalone graphs
                ggml_tensor * K_inj_raw = build_lora_mm(layer.wk, inp_g, layer.wk_s, layer.wk_in_s);
                ggml_tensor * V_inj_raw = shared_kv ? K_inj_raw : build_lora_mm(layer.wv, inp_g, layer.wv_s, layer.wv_in_s);
                ggml_build_forward_expand(gf, K_inj_raw);
                if (!shared_kv) {
                    ggml_build_forward_expand(gf, V_inj_raw);
                }
                Kcur = ggml_concat(ctx0, K_inj_raw, K_blk_raw, 1);
                Vcur = shared_kv ? Kcur : ggml_concat(ctx0, V_inj_raw, V_blk_raw, 1);
            } else {
                Kcur = K_blk_raw;
                Vcur = V_blk_raw;
            }

            if (n_inj > 0) {
                // Retain the existing query/mask/cache topology. Placeholder queries
                // are discarded below; only the tail's projection is computed.
                Qcur = ggml_pad_ext(ctx0, Qcur, 0, 0, n_inj, 0, 0, 0, 0, 0);
            }
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
            Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            if (shared_kv) {
                Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            }
        }

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // cache-aware, non-causal attention
        const bool project_separately = n_inj > 0 || layer.wo_in_s != nullptr;
        ggml_tensor * cur = use_iswa
            ? build_attn(inp_attn_iswa, project_separately ? nullptr : layer.wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
            : build_attn(inp_attn,      project_separately ? nullptr : layer.wo, NULL, layer.wo_s, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);
        cur = dflash_noise_rows(ctx0, cur, n_inj);
        if (project_separately) {
            cur = build_lora_mm(layer.wo, cur, layer.wo_s, layer.wo_in_s);
        }

        if (hparams.f_attn_value_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_attn_value_scale);
            cb(cur, "attn_out_scaled", il);
        }

        if (attn_coeff) {
            cur = llm_build_dflash2_conv_finish(*this, cur,
                    attn_coeff, layer.dflash2_attn_conv_base);
            cb(cur, "attn_conv_out", il);
        }

        if (layer.attn_post_norm) {
            cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_coeff = nullptr;
        if (layer.dflash2_ffn_conv_base) {
            cur = llm_build_dflash2_conv_prepare(*this, cur,
                    layer.dflash2_ffn_conv_base, layer.dflash2_ffn_conv_proj,
                    layer.dflash2_ffn_conv_proj_s, &ffn_coeff);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, layer.ffn_up_s,
                layer.ffn_gate, NULL, layer.ffn_gate_s,
                layer.ffn_down, NULL, layer.ffn_down_s,
                NULL,
                hparams.llm_ffn_op, LLM_FFN_PAR, il,
                layer.ffn_up_in_s, layer.ffn_gate_in_s, layer.ffn_down_in_s);
        cb(cur, "ffn_out", il);

        if (ffn_coeff) {
            cur = llm_build_dflash2_conv_finish(*this, cur,
                    ffn_coeff, layer.dflash2_ffn_conv_base);
            cb(cur, "ffn_conv_out", il);
        }

        if (layer.ffn_post_norm) {
            cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_post_norm", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        if (layer.out_scale) {
            cur = ggml_mul(ctx0, cur, layer.out_scale);
        }
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;

    // lm_head from the target model — see the tok_embd note above (share_tensors
    // provides a drafter-schedulable model.output; the fallback is not device-safe)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    auto * output_in_s = model.output_in_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DFlash decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
        output_in_s = model_other->output_in_s;
    }

    // For greedy single-block Inkling-2 DSpark RNN head, slot 0 (anchor) base logits are never read:
    // skip computing row 0 in lm_head (7 rows instead of 8), slice padded BF16 output directly to avoid
    // a 6.4 MB D2D cont copy, and use GGML_PREC_F32 so Blackwell streaming BF16 mmvf runs at full GDDR7 BW.
    const int64_t n_blocks_est = ubatch.n_seqs_unq - (cparams.dflash_oneg_n_inject > 0 ? 1 : 0);
    const int64_t df2_blk_sz = cparams.dflash_block_size > 0
        ? cparams.dflash_block_size : hparams.dflash_block_size;
    const bool dspark_rnn_ids_only =
        llama_model_dspark_has_rnn_markov(&model) && n_blocks_est == 1 &&
        cparams.dflash_argmax && cparams.dflash_topk <= 1 && cparams.dflash_sample_temp <= 0.0f &&
        cur->ne[1] > 1;
    const bool dflash2_ids_only =
        model.dflash2_selector_hidden != nullptr && n_blocks_est == 1 &&
        cparams.dflash_argmax && df2_blk_sz > 2 && cur->ne[1] == df2_blk_sz;
    const bool use_dflash2_draft_head = dflash2_ids_only &&
        model.dflash2_draft_head != nullptr && model.dflash2_draft_vocab != nullptr &&
        (!loras || loras->empty());
    ggml_tensor * lm_in = (dspark_rnn_ids_only || dflash2_ids_only)
        ? ggml_view_2d(ctx0, cur, cur->ne[0], cur->ne[1] - 1, cur->nb[1], cur->nb[1])
        : cur;
    ggml_tensor * out_w    = use_dflash2_draft_head ? model.dflash2_draft_head   : output;
    ggml_tensor * out_s    = use_dflash2_draft_head ? model.dflash2_draft_head_s : output_s;
    ggml_tensor * out_in_s = use_dflash2_draft_head ? nullptr                    : output_in_s;
    if (!use_dflash2_draft_head && model.dspark_real_vocab > 0 && model.dspark_real_vocab < output->ne[1] &&
            output->type == GGML_TYPE_BF16 && output_s == nullptr && output_in_s == nullptr &&
            ggml_is_contiguous(output) && (!loras || loras->empty())) {
        out_w = ggml_view_2d(ctx0, output, output->ne[0], model.dspark_real_vocab, output->nb[1], 0);
    }
    cur = build_lora_mm(out_w, lm_in, out_s, out_in_s,
            dspark_rnn_ids_only ? GGML_PREC_F32 : GGML_PREC_DEFAULT);

    // Drop padded vocabulary rows when target head is padded (e.g. Inkling-2: 201024 -> 200058,
    // or EXL3-padded Muse-Glimmer: 202112 -> 202048).
    if (!use_dflash2_draft_head && model.dspark_real_vocab > 0 && model.dspark_real_vocab < cur->ne[0]) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, model.dspark_real_vocab, cur->ne[1], cur->nb[1], 0));
    } else if (!use_dflash2_draft_head && !model.d2t && model.vocab.n_tokens() > 0 &&
               cur->ne[0] > (int64_t) model.vocab.n_tokens()) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, model.vocab.n_tokens(), cur->ne[1], cur->nb[1], 0));
    }

    // reduced-draft-vocab exports: scatter the draft logits to the target vocabulary via d2t
    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    // DSpark: bias the draft logits with the Markov head
    if (llama_model_dspark_has_rnn_markov(&model)) {
        build_dspark_rnn_markov_head(*this, model, dflash_noise_tokens(ctx0, inp_tokens, n_inj),
                f_rnn_cur, output, output_s, output_in_s);
    } else if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, dflash_noise_tokens(ctx0, inp_tokens, n_inj), res->t_embd);
    }

    if (model.dflash2_selector_hidden) {
        ggml_tensor * selector_tokens = dflash_noise_tokens(ctx0, inp_tokens, n_inj);
        if (!llm_build_dflash2_selector(*this, model, selector_tokens, res->t_embd, res->t_logits,
                dflash2_ids_only, use_dflash2_draft_head ? model.dflash2_draft_vocab : nullptr)) {
            build_dflash_draft_argmax(*this);
        }
    } else {
        build_dflash_draft_argmax(*this);
    }

}

// DSV4 DSpark decoder, dual-mode by batch type (see the DFlash decoder above):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
llama_model_dflash::graph_dsv4::graph_dsv4(const llama_model & model, const llm_graph_params & params) :
    llama_model_deepseek4::graph(params) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // KV cache injection: fused target features from the encoder
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd) {
        ggml_tensor * inp_g = build_dflash_inject_input(*this, model, n_embd);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            kv = ggml_rope_set_offset(kv, n_embd_head_nope);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // single-graph fused cycle (see the plain-backbone token branch): rows [0, n_inj)
    // are staged injections gathered from the carry tensor. They are spliced into the
    // post-attn-norm stream each layer, so their MLA latent takes the SAME
    // wkv/kv_norm/rope path as the standalone inject graph and the single cpy_k write
    // inside build_attn (the cached K is read back as V — one write, no K/V divergence).
    // Their q/attention outputs are row-local garbage, dropped by the output slice.
    const int64_t n_inj = cparams.dflash_oneg_stage ? cparams.dflash_oneg_n_inject : 0;
    GGML_ASSERT(n_inj < n_tokens);

    ggml_tensor * inp_g = nullptr;
    if (n_inj > 0) {
        inp_g = build_dflash_staged_enc(*this, model, cparams.dflash_oneg_stage, n_inj);
    }

    // tok_embd from the target model — llama_model_share_tensors fills model.tok_embd
    // with a drafter-schedulable pointer/copy (the ctx_other fallback is not device-safe,
    // see the DFlash decoder above)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = build_get_rows_embd(tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        ggml_tensor * cur = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                &post, &comb, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        if (inp_g) {
            // rows [0, n_inj) take the injection math: wkv applies to the encoder
            // output directly (no attn_norm), as in the standalone inject graph
            cur = ggml_concat(ctx0, inp_g, dflash_noise_rows(ctx0, cur, n_inj), 1);
        }

        cur = build_attention(model, inp_attn, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        cur = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                &post, &comb, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // only the noise rows produce outputs — drop the injection rows here so the
    // logits/nextn tails line up with the batch's output rows
    cur = dflash_noise_rows(ctx0, cur, n_inj);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // lm_head from the target model — see the tok_embd note above (share_tensors
    // provides a drafter-schedulable model.output; the fallback is not device-safe)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    auto * output_in_s = model.output_in_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DSpark decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
        output_in_s = model_other->output_in_s;
    }

    cur = build_lora_mm(output, cur, output_s, output_in_s);
    if (model.vocab.n_tokens() > 0 && cur->ne[0] > (int64_t) model.vocab.n_tokens()) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, model.vocab.n_tokens(), cur->ne[1], cur->nb[1], 0));
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, dflash_noise_tokens(ctx0, inp_tokens, n_inj), res->t_embd);
    }

    build_dflash_draft_argmax(*this);
}

// DeepSeek-V4.1 DSpark decoder (mtp.0..2), dual-mode by batch type like graph_dsv4:
//   * embd batch  -> writes every stage's kv_norm(wkv(main_proj(target features))) into its window ring
//   * token batch -> [anchor, noise...] block through the stages, single-pass mHC, no per-head q norm
llama_model_dflash::graph_dsv41::graph_dsv41(const llama_model & model, const llm_graph_params & params) :
    llama_model_deepseek41::graph(params) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // ratio-0 layers: plain rope at rope_theta, no YaRN (original_seq_len 0)
    const auto rope = [&](ggml_tensor * t, ggml_tensor * pos) {
        t = ggml_rope_ext(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, 0,
                freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd) {
        // staged / fused / pre-encoded target features, as in graph_dsv4
        ggml_tensor * inp_g = build_dflash_inject_input(*this, model, n_embd);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, inp_pos);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // single-graph fused cycle: rows [0, n_inj) are staged injections from the carry tensor,
    // spliced in after attn_norm so their KV takes the inject-graph math (see graph_dsv4).
    // With a single-stream mask they only write KV: the layer stack runs rows [q0, n_tokens)
    const int64_t n_inj = cparams.dflash_oneg_stage ? cparams.dflash_oneg_n_inject : 0;
    GGML_ASSERT(n_inj < n_tokens);

    ggml_tensor * m = inp_attn->self_kq_mask_swa_cnv;
    const bool    m_flat  = m && m->ne[2] == 1 && ggml_is_contiguous(m);
    const bool    kv_inj  = n_inj > 0 && m_flat && m->ne[3] == 1;
    const int64_t q0      = kv_inj ? n_inj : 0;
    const int64_t n_q     = n_tokens - q0;
    const int64_t n_inj_q = n_inj - q0; // injection rows the layer stack still carries
    ggml_tensor * pos_q  = dflash_noise_tokens(ctx0, inp_pos, q0);

    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = build_get_rows_embd(tok_embd, dflash_noise_tokens(ctx0, inp->tokens, q0));
    cb(inpL, "inp_noise_embd", -1);
    // host-side gather first: its split must precede the device work (staged encoder)
    ggml_build_forward_expand(gf, inpL);

    res->add_input(std::move(inp));

    ggml_tensor * inp_g = nullptr;
    if (n_inj > 0) {
        inp_g = build_dflash_staged_enc(*this, model, cparams.dflash_oneg_stage, n_inj);
    }

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_q);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_q, 1);
    cb(inpL, "hc_init", -1);

    // window of a block = window of its first query, see n_swa. A fused cycle rewrites only the
    // noise rows; it reaches the block rewrite only when KV-only (no injection query rows).
    if (m) {
        const int64_t n_blocks = (int64_t) ubatch.n_seqs_unq - (n_inj > 0 ? 1 : 0);
        const int64_t n_noise  = n_tokens - n_inj;
        const int64_t bd       = n_blocks > 0 ? n_noise / n_blocks : 0;
        const size_t  off      = (size_t) n_inj * m->nb[1];
        ggml_tensor * mn = nullptr;
        // blocks may not straddle the per-stream planes of a non-unified mask
        if (bd > 1 && n_noise % n_blocks == 0 && m_flat && (m->ne[3] == 1 || (n_inj == 0 && m->ne[1] % bd == 0))) {
            mn = ggml_view_3d(ctx0, m, m->ne[0], bd, n_blocks, m->nb[1], bd*m->nb[1], off);
            ggml_tensor * r0 = ggml_view_3d(ctx0, m, m->ne[0], 1,  n_blocks, m->nb[1], bd*m->nb[1], off);
            mn = ggml_reshape_2d(ctx0, ggml_repeat(ctx0, r0, mn), m->ne[0], n_noise);
        } else if (kv_inj) {
            mn = ggml_view_2d(ctx0, m, m->ne[0], n_q, m->nb[1], off);
        }
        if (mn) {
            inp_attn->self_kq_mask_swa_cnv = ggml_reshape_4d(ctx0, mn, m->ne[0], n_q / m->ne[3], 1, m->ne[3]);
            cb(inp_attn->self_kq_mask_swa_cnv, "dspark_block_mask", -1);
        }
    }

    ggml_tensor * pre_prev = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        ggml_tensor * attn_pre = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, &post, &comb, il);

        ggml_tensor * cur;
        if (pre_prev == nullptr) {
            // identity pre-mix of the first stage: copy 0
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_q, inpL->nb[2], 0));
        } else {
            cur = build_hc_pre(inpL, pre_prev, il);
        }
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * kv_in = cur;
        if (inp_g) {
            kv_in = ggml_concat(ctx0, inp_g, dflash_noise_rows(ctx0, cur, n_inj_q), 1);
            if (!kv_inj) {
                cur = kv_in;
            }
        }

        // non-causal draft context: block queries see the main-KV ring plus every block key
        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_q);
            q = rope(q, pos_q);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, kv_in);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv, inp_pos);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_q);
            out = ggml_rope_ext_back(ctx0, out, pos_q, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_rope_set_offset(out, n_embd_head_nope);
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_q);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = ggml_mul_mat(ctx0, layer.wo_a, out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_q);

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        ggml_tensor * ffn_pre = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, &post, &comb, il);

        cur = build_hc_pre(inpL, attn_pre, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_q);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);

        pre_prev = ffn_pre;
    }

    // no hc_head: collapse with the last FFN's pre-mix
    ggml_tensor * cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    // only the noise rows produce outputs
    cur = dflash_noise_rows(ctx0, cur, n_inj_q);

    // confidence head takes the un-normed collapsed state
    res->t_embd = cur;

    // the draft loop reads only the first dflash_n_emit rows of every block: run the heads on those
    int64_t n_blk, bd;
    if (model.dspark_markov_w1 && cparams.dflash_n_emit > 0 && dspark_blocks(*this, model, cur->ne[1], n_blk, bd) &&
            cparams.dflash_n_emit < bd) {
        const int64_t n_emit = cparams.dflash_n_emit;
        cur = n_blk == 1
            ? ggml_view_2d(ctx0, cur, n_embd, n_emit, cur->nb[1], 0)
            : ggml_cont_2d(ctx0, ggml_view_3d(ctx0, cur, n_embd, n_emit, n_blk, cur->nb[1], bd*cur->nb[1], 0), n_embd, n_emit*n_blk);
    }
    ggml_tensor * head_inp = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output      = model.output;
    auto * output_s    = model.output_s;
    auto * output_in_s = model.output_in_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DSpark decoder requires the target model's output projection");
        output      = model_other->output;
        output_s    = model_other->output_s;
        output_in_s = model_other->output_in_s;
    }

    cur = build_lora_mm(output, cur, output_s, output_in_s);
    if (model.vocab.n_tokens() > 0 && cur->ne[0] > (int64_t) model.vocab.n_tokens()) {
        cur = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, model.vocab.n_tokens(), cur->ne[1], cur->nb[1], 0));
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, dflash_noise_tokens(ctx0, inp_tokens, n_inj), head_inp);
    }

    build_dflash_draft_argmax(*this);
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(*this, params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            if (hparams.dsv4_hc_mult > 0 && hparams.dsv4_hc_single_pass) {
                return std::make_unique<graph_dsv41>(*this, params);
            }
            if (hparams.dsv4_hc_mult > 0) {
                return std::make_unique<graph_dsv4>(*this, params);
            }
            return std::make_unique<graph<false>>(*this, params);
        default:
            GGML_ABORT("invalid graph type: %d", (int) params.gtype);
    };
}
