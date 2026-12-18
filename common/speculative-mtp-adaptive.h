#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Reversible per-request draft-depth control between the two bounds.
//
// Legacy acceptance-only mode (accept(drafted, accepted, other)):
//   Starts at the maximum and drops to the minimum when full-depth probing
//   stops paying for itself; learned depths persist across requests, periodic
//   probes and a matching streak recover the full depth.
//
// Cost-aware mode (accept_timed(elapsed_us, drafted, accepted, other, ...)):
//   Calibrates steady-state cycle latency per depth d in [minimum, maximum]
//   (filtering CUDA-graph warmup/capture visits 1..2 via (depth, shape_tag)),
//   overrides stale steady prices locally when sustained graph rebuilds occur
//   without polluting shared hardware calibration, measures per-position
//   conditional survival probabilities plus request-local CopySpec suffix yield,
//   and selects the depth minimizing us / expected_emitted_tokens.
class common_speculative_mtp_adaptive {
public:
    struct shape_visits {
        struct entry { int depth = -1; int64_t tag = 0; int visits = 0; int64_t last_seen = 0; };
        std::array<entry, 16> entries{};
        int64_t seq = 0;

        int visit(int depth, int64_t tag) {
            ++seq;
            int slot = 0;
            int64_t oldest = std::numeric_limits<int64_t>::max();
            for (int i = 0; i < (int) entries.size(); ++i) {
                if (entries[i].depth == depth && entries[i].tag == tag) {
                    entries[i].last_seen = seq;
                    return ++entries[i].visits;
                }
                if (entries[i].depth < 0) {
                    slot = i;
                    oldest = -1;
                } else if (oldest >= 0 && entries[i].last_seen < oldest) {
                    oldest = entries[i].last_seen;
                    slot = i;
                }
            }
            entries[slot] = { depth, tag, 1, seq };
            return 1;
        }
    };

    struct calibration {
        struct sample { double us = 0.0, dev = 0.0; int count = 0; int64_t at = 0; };
        std::vector<sample> costs;
        shape_visits shapes;
        int64_t ticks = 0;

        void record(int depth, int64_t us) {
            if (depth < 0 || us <= 0) { return; }
            if (depth >= (int) costs.size()) { costs.resize(depth + 1); }
            auto & s = costs[depth];
            if (!fresh(s) || us * 4 < s.us) { s.count = 0; s.dev = 0.0; }
            s.at = ++ticks;
            const double prev = s.us;
            s.count = std::min(s.count + 1, 32);
            s.us += (double(us) - s.us) / s.count;
            if (s.count >= 2) {
                const double diff = std::abs(double(us) - prev);
                s.dev += (diff - s.dev) / (s.count - 1);
            }
        }

        bool fresh(const sample & s) const { return ticks - s.at <= 1024; }

        int count(int depth) const {
            return depth >= 0 && depth < (int) costs.size() && fresh(costs[depth]) ? costs[depth].count : 0;
        }

        bool trusted(int depth) const {
            if (depth < 0 || depth >= (int) costs.size() || !fresh(costs[depth])) { return false; }
            const auto & s = costs[depth];
            if (s.count >= 8) { return true; }
            return s.count >= 2 && s.us > 0.0 && s.dev <= s.us * 0.15;
        }

        bool known(int depth) const { return count(depth) >= 1; }
    };

    explicit common_speculative_mtp_adaptive(int minimum, int maximum)
        : minimum_depth(std::max(1, std::min(minimum, maximum))), maximum_depth(maximum), cap(maximum) {}

    int depth() const { return cap; }

    bool searching() const { return cost_mode && sweep; }

    void reset() { *this = common_speculative_mtp_adaptive(minimum_depth, maximum_depth); }

    // Invalidate local timing state (e.g. context bucket, drafting mode, or
    // multi-slot occupancy change) and force a fresh calibration sweep.
    void reset_timing() {
        if (!cost_mode) { return; }
        clear_local_timing();
        start_cost_sweep(false, -1);
    }

    // Keep a learned depth across requests in legacy mode, or start a fresh
    // request sweep in cost-aware mode (reusing shared single-slot hardware
    // replay costs while clearing request-local CopySpec yield and rebuild
    // overrides; multi-slot (!hardware) also clears local timings per request).
    void begin() {
        attempts = full = prefix_full = full_streak = 0;
        if (cost_mode) {
            if (!hardware) {
                clear_local_timing();
            } else {
                clear_request_overrides();
            }
            start_cost_sweep(false, -1);
        }
    }

    // Legacy acceptance-only update (no cycle timing).
    void accept(int drafted, int accepted, bool other) {
        if (other || drafted != cap || accepted < 0 || accepted > drafted || minimum_depth == maximum_depth) {
            return;
        }

        if (cap == minimum_depth) {
            full_streak = accepted == minimum_depth ? full_streak + 1 : 0;
            if (--hold == 0 || (prefix_full < 12 && full_streak >= 8)) {
                reset();
            }
            return;
        }

        full += accepted == cap;
        prefix_full += accepted >= cap - 1;
        if (++attempts == 16) {
            if (full < 8) {
                cap = minimum_depth;
                hold = 256;
            } else {
                prefix_full = 0;
            }
            attempts = full = 0;
        }
    }

    // Cost-aware update using measured cycle duration, graph shape tag,
    // optional total emitted tokens (including CopySpec suffix extensions;
    // emitted <= 0 defaults to accepted + 1), whether CopySpec is active,
    // optional attempted cap (when p_min shortened the returned prefix below
    // cap; <= 0 defaults to drafted), and actual verified width (<= 0 defaults
    // to drafted; non-native widths stay request-local and are not published to
    // shared hardware calibration).
    void accept_timed(int64_t elapsed_us, int drafted, int accepted, bool other,
                      int64_t shape_tag = 0, calibration * timing = nullptr,
                      int emitted = -1, bool copyspec_active = false,
                      int attempted_cap = -1, int verified_width = -1) {
        if (minimum_depth == maximum_depth) {
            return;
        }
        hardware = timing;
        if (!cost_mode) {
            cost_mode = true;
            pos_attempts.assign(maximum_depth + 1, 0.0);
            pos_matches.assign(maximum_depth + 1, 0.0);
            clear_local_timing();
            selected = maximum_depth;
            start_cost_sweep(false, -1);
        }

        const int attempted = attempted_cap > 0 ? attempted_cap : drafted;
        const int verify_w = verified_width > 0 ? verified_width : drafted;
        const int visits = (hardware ? hardware->shapes : local_shapes).visit(attempted, shape_tag);
        const bool steady = visits >= 3;
        if (other || attempted != cap || drafted <= 0 || drafted > cap ||
            accepted < 0 || accepted > drafted || elapsed_us <= 0) {
            return;
        }

        const int total_emitted = emitted > 0 ? emitted : (accepted + 1);
        const int extra = std::max(0, total_emitted - accepted - 1);
        const bool native_width = verify_w == cap;

        if (cap < (int) local_raw_us.size()) {
            const int rc = std::min(local_raw_count[cap] + 1, 16);
            local_raw_count[cap] = rc;
            local_raw_us[cap] += (double(elapsed_us) - local_raw_us[cap]) / rc;
            local_extra[cap] = local_extra[cap] * 0.875 + double(extra);
            local_extra_obs[cap] = local_extra_obs[cap] * 0.875 + 1.0;
        }
        if (steady) {
            if (hardware && native_width) {
                hardware->record(cap, elapsed_us);
            }
            if (cap < (int) local_us.size()) {
                local_us[cap] += (double(elapsed_us) - local_us[cap]) / ++local_steady[cap];
            }
        }

        max_probed = std::max(max_probed, attempted);
        for (int i = 1; i <= drafted && i <= accepted + 1; ++i) {
            pos_attempts[i] += 1.0;
            pos_matches[i] += accepted >= i ? 1.0 : 0.0;
        }
        // If confidence pruning stopped before cap while matching the whole
        // returned prefix, the unemitted next position produced 0 accepted tokens.
        if (drafted < cap && accepted == drafted && drafted + 1 < (int) pos_attempts.size()) {
            pos_attempts[drafted + 1] += 1.0;
        }

        if (sweep) {
            ++probe_cycles;
            probe_us += double(elapsed_us);
            if (steady) { ++probe_steady; }
            const bool timed = is_trusted(cap);
            const bool early_recover = recovering && timed && accepted == cap;
            const int required = early_recover ? 1 : recovering ? 3 : 4;
            const int need_steady = timed ? 0 : (hardware ? 2 : 1);
            if (probe_cycles < required || (need_steady > 0 && probe_steady < need_steady && probe_cycles < 6)) {
                return;
            }
            if (cap < (int) local_use_raw.size()) {
                const double probe_rebuild = double(probe_cycles - probe_steady) / probe_cycles;
                local_rebuild_ema[cap] = probe_rebuild;
                if (probe_steady == 0 && probe_cycles >= 4) {
                    // Sustained rebuilds during probe: override any stale steady
                    // price locally without writing rebuild cost to hardware->costs.
                    local_use_raw[cap] = true;
                    local_raw_us[cap] = probe_us / probe_cycles;
                } else if (probe_steady > 0) {
                    local_use_raw[cap] = false;
                }
            }
            probe_cycles = 0;
            probe_steady = 0;
            probe_us = 0.0;

            if (!recovering) {
                // Advance to next uncalibrated depth down to minimum_depth.
                // Also re-measure depths whose steady price was overridden by
                // rebuilds (so cleared rebuilds can recover) and, when CopySpec
                // is active, candidates whose suffix yield has not been measured.
                int next_cand = cap - 1;
                while (next_cand >= minimum_depth && is_trusted(next_cand) &&
                       !(next_cand < (int) local_use_raw.size() && local_use_raw[next_cand]) &&
                       (!copyspec_active || (next_cand < (int) local_extra_obs.size() && local_extra_obs[next_cand] > 0.0))) {
                    --next_cand;
                }
                if (next_cand >= minimum_depth) {
                    cap = next_cand;
                    return;
                }
            }

            const int prev_selected = selected;
            choose(recovering ? std::max(selected, cap) : maximum_depth, /*update_baseline=*/true);
            cap = selected;
            sweep = false;
            const bool failed_recovery = recovering && selected == prev_selected;
            if (failed_recovery) {
                failed_recoveries = std::min(failed_recoveries + 1, 2);
                recovery_wait = 16 << failed_recoveries; // 32 -> 64
                // Remember the saturation level that failed to justify cap+1.
                sat_at_select = std::max(sat_at_select, last_win_sat);
            } else {
                failed_recoveries = 0;
                recovery_wait = 16;
                if (!recovering) {
                    hold = 256;
                }
            }
            recovering = false;
            clear_hold_window();
            return;
        }

        --hold;
        if (recovery_wait > 0) { --recovery_wait; }
        ++win_cycles;
        win_accepts += accepted;
        win_extra += extra;
        win_saturated += accepted == cap ? 1 : 0;
        win_us += double(elapsed_us);
        if (steady) { ++win_steady; }

        if (win_cycles >= 8) {
            const double win_emitted = 1.0 + double(win_accepts + win_extra) / win_cycles;
            const double sat_rate = double(win_saturated) / win_cycles;
            last_win_sat = sat_rate;

            if (cap < (int) local_use_raw.size()) {
                const double avg_win_us = win_us / win_cycles;
                const double win_rebuild = double(win_cycles - win_steady) / win_cycles;
                local_raw_us[cap] = local_raw_us[cap] > 0.0
                    ? local_raw_us[cap] * 0.5 + avg_win_us * 0.5 : avg_win_us;
                local_rebuild_ema[cap] = local_rebuild_ema[cap] * 0.5 + win_rebuild * 0.5;
                const bool entry_only = local_hold_windows[cap] == 0 && (win_cycles - win_steady) <= 2;
                ++local_hold_windows[cap];
                if (win_rebuild > 0.0 && !entry_only) {
                    ++local_mixed_windows[cap];
                } else if (local_rebuild_ema[cap] < 0.04) {
                    local_mixed_windows[cap] = 0;
                }
                if (local_rebuild_ema[cap] < 0.04) {
                    local_use_raw[cap] = false;
                } else if (win_steady * 2 <= win_cycles || local_mixed_windows[cap] >= 2) {
                    // Sustained or recurring rebuilds at this depth: rank it at
                    // recent raw cost locally without mutating shared replay cost.
                    local_use_raw[cap] = true;
                }
            }

            const int before = selected;
            // Re-evaluate all depths <= cap (smooth downward stepping with zero extra probes).
            // Preserve sat_at_select unless the chosen depth actually changes so gradual
            // upward saturation increases aren't masked by rolling baseline drift.
            choose(cap, /*update_baseline=*/false);
            cap = selected;

            bool probe_up = false;
            int up_target = -1;
            if (selected == before && cap < maximum_depth && win_saturated > 0) {
                const int next = cap + 1;
                const double cur_us = effective_us(cap);
                const double next_us = effective_us(next);
                const bool viable = cur_us <= 0.0 || next_us <= 0.0 ||
                    (next_us / (win_emitted + sat_rate) < 0.97 * cur_us / win_emitted);
                const bool phase_up = (sat_rate >= sat_at_select + 0.12) ||
                    (sat_rate >= 0.90 && sat_at_select < 0.88);
                const bool near_perfect = sat_rate >= 0.95;
                if (viable && (phase_up || (recovery_wait == 0 && (near_perfect || sat_rate > sat_at_select + 0.05)))) {
                    probe_up = true;
                    up_target = next;
                }
            } else if (selected < before) {
                // Stepped down smoothly; reset recovery cooldown from current saturation.
                failed_recoveries = 0;
                recovery_wait = 16;
            }

            for (int i = 1; i <= maximum_depth; ++i) {
                pos_attempts[i] *= 0.5;
                pos_matches[i] *= 0.5;
            }
            clear_hold_window();

            if (hold <= 0) {
                start_cost_sweep(false, -1);
            } else if (probe_up && up_target > cap) {
                start_cost_sweep(true, up_target);
            }
        } else if (hold <= 0) {
            start_cost_sweep(false, -1);
        }
    }

    // Diagnostic helper for LLAMA_DECODE_TRACE.
    double depth_us(int d) const { return effective_us(d); }

    double expected_emitted(int d) const {
        if (d < 1 || d >= (int) pos_attempts.size()) { return 1.0; }
        double acc = 0.0;
        double survival = 1.0;
        for (int i = 1; i <= d; ++i) {
            const double n = pos_attempts[i];
            survival *= n > 0.0 ? pos_matches[i] / n : 0.0;
            acc += survival;
        }
        const double extra = (d < (int) local_extra_obs.size() && local_extra_obs[d] > 0.0)
            ? local_extra[d] / local_extra_obs[d] : 0.0;
        return 1.0 + acc + extra;
    }

private:
    void clear_request_overrides() {
        local_raw_us.assign(maximum_depth + 1, 0.0);
        local_raw_count.assign(maximum_depth + 1, 0);
        local_extra.assign(maximum_depth + 1, 0.0);
        local_extra_obs.assign(maximum_depth + 1, 0.0);
        local_rebuild_ema.assign(maximum_depth + 1, 0.0);
        local_mixed_windows.assign(maximum_depth + 1, 0);
        local_hold_windows.assign(maximum_depth + 1, 0);
        local_use_raw.assign(maximum_depth + 1, false);
    }

    void clear_local_timing() {
        local_us.assign(maximum_depth + 1, 0.0);
        local_steady.assign(maximum_depth + 1, 0);
        local_shapes = {};
        clear_request_overrides();
    }

    void clear_hold_window() {
        win_cycles = win_accepts = win_extra = win_saturated = win_steady = 0;
        win_us = 0.0;
    }

    bool is_trusted(int d) const {
        if (hardware) { return hardware->trusted(d); }
        return d >= 0 && d < (int) local_steady.size() && local_steady[d] >= 2;
    }

    double measured_us(int d) const {
        if (hardware && hardware->known(d)) {
            return hardware->costs[d].us;
        }
        if (d >= 0 && d < (int) local_us.size() && local_steady[d] > 0) {
            return local_us[d];
        }
        if (d >= 0 && d < (int) local_raw_count.size() && local_raw_count[d] >= 4 && local_raw_us[d] > 0.0) {
            return local_raw_us[d];
        }
        return 0.0;
    }

    double effective_us(int d) const {
        if (d >= 0 && d < (int) local_use_raw.size() && local_use_raw[d] && local_raw_us[d] > 0.0) {
            return local_raw_us[d];
        }
        return measured_us(d);
    }

    void start_cost_sweep(bool upwards, int target) {
        recovering = upwards;
        sweep = true;
        probe_cycles = 0;
        probe_steady = 0;
        probe_us = 0.0;
        clear_hold_window();
        if (upwards) {
            cap = std::clamp(target, minimum_depth, maximum_depth);
            // Clear stale tail observations beyond the incumbent so the upward
            // probe measures the new phase cleanly rather than old rejections.
            for (int i = selected + 1; i <= maximum_depth && i < (int) pos_attempts.size(); ++i) {
                pos_attempts[i] = 0.0;
                pos_matches[i] = 0.0;
            }
        } else {
            pos_attempts.assign(maximum_depth + 1, 0.0);
            pos_matches.assign(maximum_depth + 1, 0.0);
            local_extra.assign(maximum_depth + 1, 0.0);
            local_extra_obs.assign(maximum_depth + 1, 0.0);
            local_hold_windows.assign(maximum_depth + 1, 0);
            max_probed = 0;
            failed_recoveries = 0;
            recovery_wait = 16;
            cap = maximum_depth;
        }
    }

    void choose(int upper_bound, bool update_baseline) {
        const int lim = std::min(upper_bound, std::min(maximum_depth, max_probed));
        if (lim < minimum_depth) { return; }

        const int incumbent = std::clamp(selected, minimum_depth, lim);
        double incumbent_cost = std::numeric_limits<double>::infinity();
        double best_cost = std::numeric_limits<double>::infinity();
        int best_d = incumbent;

        // Find the true minimum-cost depth without candidate-order bias, then
        // apply the 3% hysteresis band strictly against the incumbent.
        for (int d = minimum_depth; d <= lim; ++d) {
            const double us = effective_us(d);
            if (us <= 0.0) { continue; }
            const double cost = us / expected_emitted(d);
            if (d == incumbent) {
                incumbent_cost = cost;
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_d = d;
            }
        }

        const int next_selected = (best_d != incumbent && best_cost < incumbent_cost * 0.97)
            ? best_d : incumbent;
        const bool changed = next_selected != selected;
        selected = next_selected;

        if (update_baseline || changed) {
            // Record estimated probability of saturating selected depth.
            double survival = 1.0;
            for (int i = 1; i <= selected && i < (int) pos_attempts.size(); ++i) {
                const double n = pos_attempts[i];
                survival *= n > 0.0 ? pos_matches[i] / n : 0.0;
            }
            sat_at_select = survival;
        }
    }

    int minimum_depth;
    int maximum_depth;
    int cap;
    // Legacy acceptance-only fields
    int attempts = 0;
    int full = 0;
    int prefix_full = 0;
    int full_streak = 0;
    int hold = 0;
    // Cost-aware fields
    bool cost_mode = false;
    bool sweep = false;
    bool recovering = false;
    calibration * hardware = nullptr;
    shape_visits local_shapes;
    std::vector<double> pos_attempts;
    std::vector<double> pos_matches;
    std::vector<double> local_us;
    std::vector<int> local_steady;
    std::vector<double> local_raw_us;
    std::vector<int> local_raw_count;
    std::vector<double> local_extra;
    std::vector<double> local_extra_obs;
    std::vector<double> local_rebuild_ema;
    std::vector<int> local_mixed_windows;
    std::vector<int> local_hold_windows;
    std::vector<bool> local_use_raw;
    int selected = 1;
    int max_probed = 0;
    int probe_cycles = 0;
    int probe_steady = 0;
    double probe_us = 0.0;
    int recovery_wait = 16;
    int failed_recoveries = 0;
    int win_cycles = 0;
    int win_accepts = 0;
    int win_extra = 0;
    int win_saturated = 0;
    int win_steady = 0;
    double win_us = 0.0;
    double sat_at_select = 0.0;
    double last_win_sat = 0.0;
};

// Online Dinkelbach pooled-throughput per-step stopping controller for greedy
// chained MTP drafting.
//
// Maximizes pooled throughput sum(G_r) / sum(L_r) via Dinkelbach's additive
// score: continue drafting token k+1 iff calibrated cumulative survival
//   S_k = prod_{j=0..k} clamp(alpha_j * q_j, 0, 1) >= rho * delta_L
// where:
//   - alpha_j is an online Bayesian-prior EMA calibrating raw drafter top-K
//     peak probability q_j to conditional empirical acceptance P(A > j | A >= j),
//   - rho is the online pooled decode throughput (emitted tokens / us),
//   - delta_L is the marginal per-token cycle latency (us/token) estimated by
//     online OLS over steady-state per-depth cycle latencies L(d).
//
// Zero offline calibration dataset is needed; hardware latency estimates persist
// across requests within the same context bucket while request acceptance/rho
// adapt smoothly within ~10 cycles.
class common_speculative_mtp_dinkelbach {
public:
    static constexpr int k_max_tracked = 16;

    explicit common_speculative_mtp_dinkelbach(int max_depth = 6)
        : max_depth_(std::clamp(max_depth, 1, k_max_tracked)) {
        reset_all();
    }

    void reset_all() {
        reset_timing();
        reset_request();
        alpha_acc_.fill(0.0);
        alpha_prob_.fill(0.0);
        pos_acc_.fill(0.0);
        pos_att_.fill(0.0);
    }

    void reset_timing() {
        depth_us_.fill(0.0);
        depth_count_.fill(0);
        depth_visits_.fill(0);
        ema_emitted_ = 0.0;
        ema_cycle_us_ = 0.0;
        rho_peak_ = 0.0;
        steady_cycles_ = 0;
    }

    void reset_request() {
        // Keep learned hardware latency curve (depth_us_) and mild prior on
        // alpha across requests, but soften rho and positional acceptance so a
        // prose->code transition adapts within a few cycles.
        ema_emitted_ *= 0.25;
        ema_cycle_us_ *= 0.25;
        rho_peak_ *= 0.90;
        steady_cycles_ = std::min(steady_cycles_, 4);
        for (int j = 0; j < k_max_tracked; ++j) {
            pos_acc_[j] *= 0.25;
            pos_att_[j] *= 0.25;
        }
    }

    double alpha(int pos) const {
        if (pos < 0 || pos >= k_max_tracked) {
            return 0.85;
        }
        // Prior: 6 pseudo-observations at alpha_0 = 0.85 (slight raw overconfidence).
        constexpr double n0 = 6.0;
        constexpr double a0 = 0.85;
        const double num = alpha_acc_[pos] + a0 * n0;
        const double den = alpha_prob_[pos] + n0;
        return std::clamp(num / den, 0.25, 1.10);
    }

    // Online conditional acceptance probability P(A > pos | A >= pos) used to
    // estimate expected marginal gain E[gain(k+1)] = S_k * c_cond(k+1).
    double cond_accept(int pos) const {
        if (pos < 0 || pos >= k_max_tracked) {
            return 0.65;
        }
        constexpr double n0 = 8.0;
        constexpr double c0 = 0.65;
        return std::clamp((pos_acc_[pos] + c0 * n0) / (pos_att_[pos] + n0), 0.20, 0.95);
    }

    double rho_tok_per_us() const {
        if (steady_cycles_ < 6 || ema_cycle_us_ <= 0.0) {
            return 0.0;
        }
        const double cur = ema_emitted_ / ema_cycle_us_;
        return std::max(cur, rho_peak_ * 0.90);
    }

    double marginal_us() const {
        double sum_w = 0.0;
        double sum_d = 0.0;
        double sum_y = 0.0;
        int n_depths = 0;
        for (int d = 1; d <= max_depth_; ++d) {
            if (depth_count_[d] >= 3 && depth_us_[d] > 0.0) {
                const double w = (double) std::min(depth_count_[d], 16);
                sum_w += w;
                sum_d += w * (double) d;
                sum_y += w * depth_us_[d];
                ++n_depths;
            }
        }
        if (n_depths < 2 || sum_w <= 0.0) {
            return 0.0;
        }
        const double mean_d = sum_d / sum_w;
        const double mean_y = sum_y / sum_w;
        double num = 0.0;
        double den = 0.0;
        for (int d = 1; d <= max_depth_; ++d) {
            if (depth_count_[d] >= 3 && depth_us_[d] > 0.0) {
                const double w = (double) std::min(depth_count_[d], 16);
                const double dd = (double) d - mean_d;
                num += w * dd * (depth_us_[d] - mean_y);
                den += w * dd * dd;
            }
        }
        if (den < 2.0) {
            return 0.0;
        }
        const double slope = num / den;
        return std::clamp(slope, 0.06 * mean_y, 0.30 * mean_y);
    }

    // Dinkelbach marginal cost threshold rho * delta_L (expected marginal tokens
    // required from drafting step pos+1 to beat current pooled throughput rho).
    double threshold() const {
        const double rho = rho_tok_per_us();
        const double dl  = marginal_us();
        if (rho > 0.0 && dl > 0.0) {
            return std::clamp(rho * dl, 0.18, 0.65);
        }
        return 0.32;
    }

    // Update running calibrated cumulative survival after draft step `pos`
    // (0-indexed) and return true iff expected marginal gain
    //   S_pos * E[accept pos+1 | reach pos+1, cal_c] >= rho * delta_L.
    // Blending positional acceptance with current-token calibrated confidence
    // captures local autocorrelation (e.g. code boilerplate streaks) while
    // stopping early on uncertain tokens.
    bool should_continue(int pos, float raw_prob, float & survival) const {
        const float cal_c = std::clamp((float) alpha(pos) * raw_prob, 0.0f, 1.0f);
        survival *= cal_c;
        const double next_c = 0.5 * cond_accept(pos + 1) + 0.5 * (double) cal_c;
        const double exp_gain = (double) survival * next_c;
        return exp_gain >= threshold();
    }

    void observe(int64_t elapsed_us, int drafted, int accepted, int emitted,
                 bool is_other, bool steady, const float * probs, int n_probs) {
        if (is_other || drafted <= 0 || accepted < 0 || accepted > drafted) {
            return;
        }

        // 1. Update unbiased conditional per-position confidence calibration and
        //    empirical conditional acceptance rate P(A > j | A >= j).
        const int lim = std::min({ drafted, accepted + 1, n_probs, k_max_tracked });
        for (int j = 0; j < lim; ++j) {
            const double q = std::clamp((double) probs[j], 0.01, 1.0);
            const double y = (accepted > j) ? 1.0 : 0.0;
            alpha_acc_[j]  = alpha_acc_[j]  * 0.96 + y;
            alpha_prob_[j] = alpha_prob_[j] * 0.96 + q;
            pos_acc_[j]    = pos_acc_[j]    * 0.96 + y;
            pos_att_[j]    = pos_att_[j]    * 0.96 + 1.0;
        }

        // 2. Update steady-state per-depth latency L(d) and pooled throughput rho.
        if (!steady || elapsed_us <= 0) {
            return;
        }
        const int total_emitted = emitted > 0 ? emitted : (accepted + 1);
        const double us = (double) elapsed_us;

        if (drafted >= 1 && drafted <= max_depth_) {
            // Skip the first 2 visits at each depth to avoid cold CUDA graph /
            // cache-fill spikes poisoning the OLS latency slope.
            const int visits = ++depth_visits_[drafted];
            if (visits >= 3) {
                int & cnt = depth_count_[drafted];
                double & avg = depth_us_[drafted];
                if (cnt == 0) {
                    avg = us;
                    cnt = 1;
                } else if (us < avg) {
                    // GPU cycle latency has a hard hardware floor and one-sided
                    // positive host jitter: track the lower envelope (~P25) fast
                    // downward and slowly upward so host stalls never poison dL.
                    const double step = (cnt < 8) ? 0.50 : 0.20;
                    avg += step * (us - avg);
                    cnt = std::min(cnt + 1, 32);
                } else if (us <= avg * 1.20) {
                    avg += 0.05 * (us - avg);
                    cnt = std::min(cnt + 1, 32);
                }
                // Positive outliers (> 1.20x lower envelope) are ignored for L(d).
            }
        }

        // Update pooled throughput EMA (exclude positive host-jitter outliers).
        const double ref_us = (drafted >= 1 && drafted <= max_depth_ && depth_count_[drafted] >= 2 && depth_us_[drafted] > 0.0)
            ? depth_us_[drafted]
            : (steady_cycles_ >= 4 && ema_cycle_us_ > 0.0
                ? (ema_cycle_us_ / (1.0 - std::pow(0.92, std::min(steady_cycles_, 64))))
                : us);
        if (steady_cycles_ < 4 || us <= ref_us * 1.35) {
            ema_emitted_  = ema_emitted_  * 0.92 + (double) total_emitted;
            ema_cycle_us_ = ema_cycle_us_ * 0.92 + us;
            ++steady_cycles_;
            if (steady_cycles_ >= 6 && ema_cycle_us_ > 0.0) {
                const double cur_rho = ema_emitted_ / ema_cycle_us_;
                rho_peak_ = std::max(rho_peak_ * 0.996, cur_rho);
            }
        }
    }

    int steady_cycles() const { return steady_cycles_; }
    double depth_us(int d) const { return (d >= 1 && d <= max_depth_) ? depth_us_[d] : 0.0; }
    int depth_count(int d) const { return (d >= 1 && d <= max_depth_) ? depth_count_[d] : 0; }

private:
    int max_depth_ = 6;
    std::array<double, k_max_tracked + 1> depth_us_{};
    std::array<int,    k_max_tracked + 1> depth_count_{};
    std::array<int,    k_max_tracked + 1> depth_visits_{};
    std::array<double, k_max_tracked>     alpha_acc_{};
    std::array<double, k_max_tracked>     alpha_prob_{};
    std::array<double, k_max_tracked>     pos_acc_{};
    std::array<double, k_max_tracked>     pos_att_{};
    double ema_emitted_  = 0.0;
    double ema_cycle_us_ = 0.0;
    double rho_peak_     = 0.0;
    int    steady_cycles_ = 0;
};
