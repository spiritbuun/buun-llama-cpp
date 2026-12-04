#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;
    const llama_vocab * vocab;

    // Number of largest raw model logits that provably contain the sampled
    // token: 1 when the chain is exactly the raw argmax, n + 1 when its only
    // change bans n tokens (-inf biases, e.g. ignore_eos), 0 otherwise.
    // Computed once from the chain configuration at construction so callers do
    // not have to duplicate sampler semantics.
    int32_t raw_argmax_k;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // Independent randomness for maximal-coupling speculative verification.
    // The ordinary sampler still runs once per verified row, so all configured
    // sampler RNGs advance exactly once; these draws choose accept/reject and,
    // on rejection, the residual p-q distribution.
    uint32_t speculative_seed;
    std::mt19937 speculative_rng;

    // Greedy chain whose only logit change is a sparse bias (user biases, ignore_eos,
    // suppress tokens): sampling is the argmax of the biased logits. Biases are sorted
    // by token with duplicates summed.
    bool greedy_argmax;
    std::vector<llama_logit_bias> greedy_bias;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
        speculative_rng.seed(speculative_seed);
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    void set_logits(const float * logits, size_t n_logits) {
        GGML_ASSERT(logits != nullptr && n_logits > 0);
        cur.resize(n_logits);
        for (size_t token_id = 0; token_id < n_logits; ++token_id) {
            cur[token_id] = llama_token_data{
                llama_token(token_id), logits[token_id], 0.0f };
        }
        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    // Skip prefill for OUTPUT_FORMAT when thinking mode is active — the JSON schema grammar
    // cannot accept thinking tokens (<think>...) that the template prepends.
    const bool skip_grammar_prefill =
        params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT &&
        !params.reasoning_budget_start.empty();
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar) && !skip_grammar_prefill) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar or OUTPUT_FORMAT grammar is active,
    // which needs rbudget for thinking-block suppression so the grammar doesn't constrain reasoning tokens;
    // also created on demand when reasoning-control is enabled)
    const bool need_rbudget_for_grammar =
        params.grammar_lazy ||
        (grmr && params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT);
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (need_rbudget_for_grammar || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    std::vector<llama_logit_bias> logit_bias = params.logit_bias;
    {
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            logit_bias.push_back({ suppress[i], -INFINITY });
        }

        if (!logit_bias.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), logit_bias.size(), logit_bias.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // default: sample from distribution
            samplers.push_back(llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    uint32_t speculative_seed = llama_sampler_get_seed(chain);
    if (speculative_seed == LLAMA_DEFAULT_SEED) {
        speculative_seed = params.seed;
    }
    // Keep the verifier stream distinct from the target sampler stream even
    // when both originate from the same request seed.
    speculative_seed ^= 0x9e3779b9U;

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .vocab   = */ vocab,
        /* .raw_argmax_k = */ 0,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .speculative_seed = */ speculative_seed,
        /* .speculative_rng  = */ std::mt19937(speculative_seed),
    };

    if (grmr == nullptr && rbudget == nullptr &&
        params.temp <= 0.0f && params.dynatemp_range == 0.0f &&
        params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f &&
        params.penalty_present == 0.0f && params.dry_multiplier == 0.0f &&
        params.xtc_probability == 0.0f && params.typ_p >= 1.0f &&
        params.top_n_sigma < 0.0f && params.adaptive_target < 0.0f &&
        params.mirostat == 0 && params.n_probs == 0) {
        bool has_greedy_selector = false;
        bool supported = true;
        for (const auto sampler : params.samplers) {
            switch (sampler) {
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    has_greedy_selector = true;
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                case COMMON_SAMPLER_TYPE_DRY:
                case COMMON_SAMPLER_TYPE_TOP_K:
                case COMMON_SAMPLER_TYPE_TOP_P:
                case COMMON_SAMPLER_TYPE_MIN_P:
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                case COMMON_SAMPLER_TYPE_XTC:
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    break;
                case COMMON_SAMPLER_TYPE_NONE:
                case COMMON_SAMPLER_TYPE_INFILL:
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    supported = false;
                    break;
            }
        }
        result->greedy_argmax = supported && has_greedy_selector;
        if (result->greedy_argmax) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            auto & bias = result->greedy_bias;
            for (const auto & b : logit_bias) {
                if (b.token >= 0 && b.token < n_vocab) {
                    bias.push_back(b);
                }
            }
            std::sort(bias.begin(), bias.end(), [](const llama_logit_bias & a, const llama_logit_bias & b) {
                return a.token < b.token;
            });
            size_t n = 0;
            for (const auto & b : bias) {
                if (n > 0 && bias[n - 1].token == b.token) {
                    bias[n - 1].bias += b.bias;
                } else {
                    bias[n++] = b;
                }
            }
            bias.resize(n);

            // a banned token never wins, so the answer is the best unbanned one,
            // which ranks within the first n + 1 raw logits (ggml_topk_ext caps K at 64)
            const bool bans_only = std::all_of(bias.begin(), bias.end(), [](const llama_logit_bias & b) {
                return b.bias == -INFINITY;
            });
            if (bans_only && bias.size() < 64) {
                result->raw_argmax_k = (int32_t) bias.size() + 1;
            }
        }
    }

    return result;
}

int32_t common_sampler_raw_argmax_k(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr ? gsmpl->raw_argmax_k : 0;
}

llama_token common_sampler_raw_argmax_pick(const struct common_sampler * gsmpl, const int32_t * cand, int32_t k) {
    const auto & bias = gsmpl->greedy_bias;
    for (int32_t i = 0; i < k; ++i) {
        const bool banned = std::binary_search(bias.begin(), bias.end(), llama_logit_bias{cand[i], 0.0f},
            [](const llama_logit_bias & a, const llama_logit_bias & b) { return a.token < b.token; });
        if (cand[i] >= 0 && !banned) {
            return cand[i];
        }
    }
    return LLAMA_TOKEN_NULL;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    // OUTPUT_FORMAT grammars: suppress during active thinking (grammar can't handle thinking tokens)
    if (gsmpl->params.grammar.type == COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT) {
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * result = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .vocab   = */ gsmpl->vocab,
        /* .raw_argmax_k = */ gsmpl->raw_argmax_k,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .speculative_seed = */ gsmpl->speculative_seed,
        /* .speculative_rng  = */ gsmpl->speculative_rng,
        /* .greedy_argmax    = */ gsmpl->greedy_argmax,
        /* .greedy_bias      = */ gsmpl->greedy_bias,
    };
    result->cur_p.data = gsmpl->cur_p.data ? result->cur.data() : nullptr;
    return result;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->vocab      = src->vocab;
    dst->raw_argmax_k = src->raw_argmax_k;
    dst->greedy_argmax = src->greedy_argmax;
    dst->greedy_bias = src->greedy_bias;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->speculative_seed = src->speculative_seed;
    dst->speculative_rng = src->speculative_rng;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

template <typename ResetLogits>
static llama_token common_sampler_sample_impl(
        struct common_sampler * gsmpl,
        ResetLogits && reset_logits,
        llama_token backend_sampled,
        bool grammar_first,
        bool force_cpu_chain = false) {
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    const auto apply_chain = [&]() {
        if (force_cpu_chain) {
            // Raw host logits have not been processed by a backend graph; run
            // every sampler in the chain on CPU even when backend sampling is
            // attached to the context (e.g. VBR exact-frontier reuse).
            const int n = llama_sampler_chain_n(chain);
            for (int i = 0; i < n; ++i) {
                llama_sampler_apply(llama_sampler_chain_get(chain, i), &cur_p);
            }
        } else {
            llama_sampler_apply(chain, &cur_p);
        }
    };

    reset_logits();

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = backend_sampled;

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    apply_chain();

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    reset_logits();

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    apply_chain();

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // greedy: argmax the (sparsely biased) logits in index order instead of building and
    // partially sorting a candidate per vocab entry
    if (gsmpl->greedy_argmax && llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
        llama_get_sampled_logits_ith(ctx, idx) == nullptr) {
        const auto tm = gsmpl->tm();

        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));

        llama_token id     = LLAMA_TOKEN_NULL;
        float       best   = -INFINITY;
        llama_token next   = 0;
        const auto  scan   = [&](llama_token end) {
            for (llama_token i = next; i < end; ++i) {
                if (logits[i] > best) {
                    best = logits[i];
                    id   = i;
                }
            }
        };
        for (const auto & b : gsmpl->greedy_bias) {
            scan(b.token);
            if (logits[b.token] + b.bias > best) {
                best = logits[b.token] + b.bias;
                id   = b.token;
            }
            next = b.token + 1;
        }
        scan(n_vocab);

        // every candidate at -inf: leave it to the chain
        if (id != LLAMA_TOKEN_NULL) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{id, best, 1.0f};
            gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, true };
            return id;
        }
    }

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    return common_sampler_sample_impl(
        gsmpl,
        [&]() { gsmpl->set_logits(ctx, idx); },
        llama_get_sampled_token_ith(ctx, idx), grammar_first);
}

llama_token common_sampler_sample_from_logits(
        struct common_sampler * gsmpl,
        const float * logits,
        size_t n_logits,
        bool grammar_first) {
    if (!gsmpl || !logits || n_logits == 0) {
        return LLAMA_TOKEN_NULL;
    }
    return common_sampler_sample_impl(
        gsmpl,
        [&]() { gsmpl->set_logits(logits, n_logits); },
        LLAMA_TOKEN_NULL, grammar_first, /* force_cpu_chain = */ false);
}

llama_token common_sampler_sample_from_raw_logits(
        struct common_sampler * gsmpl,
        const float * logits,
        size_t n_logits,
        bool grammar_first) {
    if (!gsmpl || !logits || n_logits == 0) {
        return LLAMA_TOKEN_NULL;
    }
    return common_sampler_sample_impl(
        gsmpl,
        [&]() { gsmpl->set_logits(logits, n_logits); },
        LLAMA_TOKEN_NULL, grammar_first, /* force_cpu_chain = */ true);
}

template <typename Sample>
static std::vector<llama_token> common_sampler_sample_and_accept_n_impl(
        struct common_sampler * gsmpl,
        const llama_tokens & draft,
        Sample && sample) {
    std::vector<llama_token> result;
    result.reserve(draft.size() + 1);

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = sample(i);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(gsmpl->vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = sample(i);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    return common_sampler_sample_and_accept_n_impl(gsmpl, draft, [&](size_t i) {
        return common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
    });
}

std::vector<llama_token> common_sampler_accept_draft(
        struct common_sampler * gsmpl,
        const llama_tokens & sampled,
        const llama_tokens & draft) {
    GGML_ASSERT(sampled.size() == draft.size() + 1 && "sampled.size() must be draft.size() + 1");

    return common_sampler_sample_and_accept_n_impl(gsmpl, draft, [&](size_t i) {
        return sampled[i];
    });
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

static double common_sampler_probability_sum(const llama_token_data_array * distribution) {
    if (!distribution || distribution->size == 0) {
        throw std::runtime_error("speculative distribution is empty");
    }

    double sum = 0.0;
    for (size_t i = 0; i < distribution->size; ++i) {
        const float probability = distribution->data[i].p;
        if (!std::isfinite(probability) || probability < 0.0f) {
            throw std::runtime_error("speculative distribution contains an invalid probability");
        }
        sum += probability;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        throw std::runtime_error("speculative distribution has zero mass");
    }
    return sum;
}

static double common_sampler_sparse_probability_sum(
        const float * probabilities,
        size_t        size) {
    if (!probabilities || size == 0) {
        throw std::runtime_error("sparse speculative distribution is empty");
    }

    double sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        if (!std::isfinite(probabilities[i]) || probabilities[i] < 0.0f) {
            throw std::runtime_error("sparse speculative distribution contains an invalid probability");
        }
        sum += probabilities[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        throw std::runtime_error("sparse speculative distribution has zero mass");
    }
    return sum;
}

double common_sampler_speculative_acceptance_probability(
        const llama_token_data_array * p,
        llama_token                    proposed,
        const int32_t *                q_ids,
        const float *                  q_probs,
        size_t                         q_size) {
    if (!q_ids) {
        throw std::runtime_error("sparse speculative distribution has no token IDs");
    }

    const double p_sum = common_sampler_probability_sum(p);
    const double q_sum = common_sampler_sparse_probability_sum(q_probs, q_size);

    double p_proposed = 0.0;
    for (size_t i = 0; i < p->size; ++i) {
        if (p->data[i].id == proposed) {
            p_proposed = p->data[i].p / p_sum;
            break;
        }
    }

    double q_proposed = 0.0;
    for (size_t i = 0; i < q_size; ++i) {
        if (q_ids[i] == proposed) {
            q_proposed = q_probs[i] / q_sum;
            break;
        }
    }
    if (!(q_proposed > 0.0)) {
        throw std::runtime_error("proposed token has no sparse speculative probability");
    }

    return std::min(1.0, p_proposed / q_proposed);
}

llama_token common_sampler_speculative_sample_residual(
        const llama_token_data_array * p,
        const int32_t *                q_ids,
        const float *                  q_probs,
        size_t                         q_size,
        double                         uniform_draw) {
    if (!q_ids || !(uniform_draw >= 0.0 && uniform_draw < 1.0)) {
        throw std::runtime_error("invalid sparse speculative residual input");
    }

    const double p_sum = common_sampler_probability_sum(p);
    const double q_sum = common_sampler_sparse_probability_sum(q_probs, q_size);

    std::unordered_map<llama_token, double> q_by_token;
    q_by_token.reserve(q_size * 2);
    for (size_t i = 0; i < q_size; ++i) {
        if (!q_by_token.emplace(q_ids[i], q_probs[i] / q_sum).second) {
            throw std::runtime_error("sparse speculative distribution contains duplicate token IDs");
        }
    }

    const auto residual_weight = [&](const llama_token_data & candidate) {
        const auto it = q_by_token.find(candidate.id);
        const double q = it == q_by_token.end() ? 0.0 : it->second;
        return std::max(0.0, candidate.p / p_sum - q);
    };

    double residual_sum = 0.0;
    for (size_t i = 0; i < p->size; ++i) {
        residual_sum += residual_weight(p->data[i]);
    }
    if (!(residual_sum > 0.0) || !std::isfinite(residual_sum)) {
        throw std::runtime_error("speculative residual distribution is empty after rejection");
    }

    double threshold = uniform_draw * residual_sum;
    llama_token fallback = LLAMA_TOKEN_NULL;
    for (size_t i = 0; i < p->size; ++i) {
        const double weight = residual_weight(p->data[i]);
        if (weight > 0.0) {
            fallback = p->data[i].id;
        }
        if (threshold < weight) {
            return p->data[i].id;
        }
        threshold -= weight;
    }

    // Floating-point rounding can leave the threshold a few ulps above the
    // cumulative sum. Return the final token with residual mass.
    if (fallback != LLAMA_TOKEN_NULL) {
        return fallback;
    }
    throw std::runtime_error("failed to sample speculative residual distribution");
}

llama_token common_sampler_proposal_row(
        const llama_token_data_array & candidates,
        float temp, float top_p, double uniform, float * q) {
    if (!q || !candidates.data || candidates.size == 0 ||
            !std::isfinite(temp) || temp <= 0 || !(top_p > 0 && top_p <= 1) ||
            !(uniform >= 0 && uniform < 1)) {
        return LLAMA_TOKEN_NULL;
    }
    const float max_logit = candidates.data[0].logit;
    if (!std::isfinite(max_logit)) {
        return LLAMA_TOKEN_NULL;
    }
    double sum = 0;
    for (size_t i = 0; i < candidates.size; ++i) {
        const float logit = candidates.data[i].logit;
        // Unmapped sidecar vocabulary entries have -inf logits (zero mass).
        if (std::isnan(logit) || logit > max_logit) {
            return LLAMA_TOKEN_NULL;
        }
        q[i] = std::exp((logit - max_logit) / temp);
        sum += q[i];
    }
    double cumulative = 0;
    size_t keep = candidates.size;
    for (size_t i = 0; i < candidates.size; ++i) {
        cumulative += q[i] / sum;
        if (cumulative >= top_p) {
            keep = i + 1;
            break;
        }
    }
    sum = 0;
    for (size_t i = 0; i < keep; ++i) {
        sum += q[i];
    }
    for (size_t i = 0; i < candidates.size; ++i) {
        q[i] = i < keep ? q[i] / sum : 0;
    }
    for (size_t i = 0; i < keep; ++i) {
        uniform -= q[i];
        if (uniform < 0) {
            return candidates.data[i].id;
        }
    }
    return candidates.data[keep - 1].id;
}

bool common_sampler_sample_and_accept_n_q(
        struct common_sampler *      gsmpl,
        struct llama_context *       ctx,
        const std::vector<int> &     idxs,
        const llama_tokens &         draft,
        int32_t                      top_k,
        const std::vector<int32_t> & candidate_ids,
        const std::vector<float> &   q_rows,
        size_t                       q_covered,
        std::vector<llama_token> &   result) {
    if (!gsmpl || !ctx || idxs.size() != draft.size() + 1 ||
            top_k <= 0 || q_covered == 0 || q_covered > draft.size() ||
            q_covered > candidate_ids.size() / (size_t) top_k ||
            q_rows.size() != candidate_ids.size() || candidate_ids.size() % top_k != 0) {
        return false;
    }

    // These selectors update persistent adaptation state from the token they
    // sampled inside apply(). Maximal coupling can choose a different token,
    // so using their prepared distribution would corrupt that state. All
    // ordinary truncation, penalty, XTC, grammar, and reasoning-budget paths
    // update either before selection or from the subsequently accepted token.
    if (gsmpl->params.mirostat != 0 ||
            std::find(gsmpl->params.samplers.begin(), gsmpl->params.samplers.end(),
                COMMON_SAMPLER_TYPE_ADAPTIVE_P) != gsmpl->params.samplers.end()) {
        return false;
    }

    // Reject malformed q before advancing any sampler state. Duplicate IDs
    // would make the sparse subtraction ambiguous, and every actually emitted
    // draft token must have positive proposal mass in its row.
    constexpr double q_sum_tol = 2e-4;
    for (size_t row = 0; row < q_covered; ++row) {
        double sum = 0.0;
        bool found = false;
        for (int32_t k = 0; k < top_k; ++k) {
            const size_t i = row * (size_t) top_k + k;
            const float q = q_rows[i];
            if (candidate_ids[i] < 0 || !std::isfinite(q) || q < 0.0f) {
                return false;
            }
            for (int32_t j = 0; j < k; ++j) {
                if (candidate_ids[i] == candidate_ids[row * (size_t) top_k + j]) {
                    return false;
                }
            }
            sum += q;
            found |= candidate_ids[i] == draft[row] && q > 0.0f;
        }
        if (!found || std::abs(sum - 1.0) > q_sum_tol) {
            return false;
        }
    }

    auto uniform = [&]() {
        return std::generate_canonical<double, 53>(gsmpl->speculative_rng);
    };

    result.clear();
    result.reserve(draft.size() + 1);

    for (size_t row = 0; row < draft.size(); ++row) {
        if (row >= q_covered) {
            const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[row], true);
            common_sampler_accept(gsmpl, id, true);
            result.push_back(id);
            if (id != draft[row] || (llama_vocab_is_eog(gsmpl->vocab, id) && row + 1 < draft.size())) {
                return true;
            }
            continue;
        }

        // Run the real target sampler once. This both produces the fully
        // transformed target distribution p (including grammar) and advances
        // each configured sampler RNG once, just as non-speculative sampling
        // would. The sampled token itself is only a discarded coupling draw.
        common_sampler_sample(gsmpl, ctx, idxs[row], true);
        const llama_token_data_array * p_data = common_sampler_get_candidates(gsmpl, false);
        if (!p_data || p_data->size == 0) {
            throw std::runtime_error("target sampler produced an empty speculative distribution");
        }

        const size_t q_off = row * (size_t) top_k;
        const llama_token proposed = draft[row];
        const double accept_p = common_sampler_speculative_acceptance_probability(
                p_data, proposed, candidate_ids.data() + q_off, q_rows.data() + q_off, top_k);
        llama_token id = proposed;
        if (uniform() >= accept_p) {
            id = common_sampler_speculative_sample_residual(
                    p_data, candidate_ids.data() + q_off, q_rows.data() + q_off, top_k, uniform());
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        if (id != proposed || (llama_vocab_is_eog(gsmpl->vocab, id) && row + 1 < draft.size())) {
            return true;
        }
    }

    const llama_token bonus = common_sampler_sample(gsmpl, ctx, idxs[draft.size()], true);
    common_sampler_accept(gsmpl, bonus, true);
    result.push_back(bonus);
    return true;
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_grammar_is_active(const struct common_sampler * gsmpl) {
    if (!gsmpl || !gsmpl->grmr) {
        return false;
    }
    if (!grammar_should_apply(const_cast<common_sampler *>(gsmpl))) {
        return false;
    }
    return llama_sampler_grammar_is_constraining(gsmpl->grmr);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}
