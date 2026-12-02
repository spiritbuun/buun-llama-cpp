#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

// Drafting and target verification have shape-dependent costs, and their batch
// kernels need not scale linearly. Measure intermediate depths even when full
// speculation beats target-only.
class common_speculative_dflash_adaptive {
public:
    // Shape costs are steady-cycle means. Verification cost varies per cycle
    // (offloaded MoE experts miss or hit), so a lifetime minimum keeps the
    // luckiest cycle of whichever depth ran most and makes that depth sticky.
    // GGML_DFLASH_DRAFT_COST_MIN=1 restores lifetime-minimum costs.
    static bool cost_min() {
        static const bool on = getenv("GGML_DFLASH_DRAFT_COST_MIN") && atoi(getenv("GGML_DFLASH_DRAFT_COST_MIN")) != 0;
        return on;
    }

    // Target-only competes like any depth: an offloaded MoE target whose verify
    // rows cost more than the drafts return decodes faster without drafting.
    // GGML_DFLASH_DRAFT_OFFRAMP=0 keeps zero a calibration arm only.
    static bool offramp() {
        static const bool on = !getenv("GGML_DFLASH_DRAFT_OFFRAMP") || atoi(getenv("GGML_DFLASH_DRAFT_OFFRAMP")) != 0;
        return on;
    }

    // Shared by a slot's requests. A depth the controller stops running keeps
    // whatever it last measured, e.g. a cold server's first request at seconds
    // per cycle, and a trusted cost is never probed again. Costs expire after
    // 256 cycles at other depths, and a cycle four times cheaper than its mean
    // restarts the mean.
    struct calibration {
        struct sample { double us = 0; int count = 0; int64_t at = 0; };
        std::vector<sample> costs;
        int64_t ticks = 0;
        void record(int depth, int64_t us) {
            if (depth >= (int) costs.size()) { costs.resize(depth + 1); }
            auto & s = costs[depth];
            if (cost_min()) {
                s.us = s.count ? std::min(s.us, double(us)) : us;
                s.count = std::min(s.count + 1, 3);
                return;
            }
            if (!fresh(s) || us * 4 < s.us) { s.count = 0; }
            s.at = ++ticks;
            s.count = std::min(s.count + 1, 32);
            s.us += (us - s.us) / s.count;
        }
        bool fresh(const sample & s) const { return cost_min() || ticks - s.at <= 256; }
        int count(int depth) const {
            return depth < (int) costs.size() && fresh(costs[depth]) ? costs[depth].count : 0;
        }
        // Sweeps reuse a trusted cost without probing it again; a mean needs
        // more cycles than a minimum. Ranking uses every steady cycle so far.
        bool trusted(int depth) const { return count(depth) >= (cost_min() ? 3 : 8); }
        bool known(int depth) const { return count(depth) >= (cost_min() ? 3 : 1); }
    };

    int depth(int maximum, int minimum = 1, calibration * timing = nullptr) {
        hardware = timing;
        minimum = std::max(1, minimum);
        if (ceiling != maximum || floor != minimum) {
            ceiling = maximum;
            floor = minimum;
            selected = maximum;
            initial = true;
            start_sweep();
        }
        return cap;
    }

    bool searching() const { return sweep; }

    // Tracing: the last ranking (cycle cost, expected tokens per cycle per
    // candidate) and every timed cycle per depth, steady or not.
    struct ranked { int depth = 0; double us = 0, emitted = 0; };
    struct spent  { double us = 0; int cycles = 0, tokens = 0; };
    std::array<ranked, 6> ranking{};
    int n_ranked = 0;
    std::vector<spent> spending;

    // Called once per completed cycle, excluding clipped drafts or proposals
    // supplied by another implementation. Emitted includes the target token and
    // any CopySpec extension; accepted counts only our own proposal prefix.
    void observe(int64_t elapsed_us, int drafted, int accepted, int emitted) {
        // The first cycle at a new shape pays graph/carry setup; it prices the
        // shape only until a steady cycle replaces it.
        const bool steady = drafted == last_drafted || cost_min();
        last_drafted = drafted;
        if (drafted != cap || emitted <= 0 || elapsed_us <= 0) {
            return;
        }
        if (cap >= (int) spending.size()) { spending.resize(cap + 1); }
        spending[cap].us += elapsed_us;
        spending[cap].cycles++;
        spending[cap].tokens += emitted;
        if (hardware && steady) { hardware->record(cap, elapsed_us); }
        accepts += accepted;
        saturated += cap > 0 && accepted == cap;
        ++cycles;
        for (int i = 1; i <= drafted && i <= accepted + 1; ++i) {
            ++attempts[i];
            matches[i] += accepted >= i;
        }
        if (sweep) {
            auto & sample = costs[candidate];
            if (cost_min()) {
                sample.us = sample.cycles ? std::min(sample.us, double(elapsed_us)) : elapsed_us;
            } else if (steady) {
                sample.us += (elapsed_us - sample.us) / ++sample.steady;
            } else if (sample.steady == 0) {
                sample.us = elapsed_us;
            }
            ++sample.cycles;
            sample.extra += std::max(0, emitted - accepted - 1);
            const bool timed = hardware && hardware->trusted(cap);
            const int required = recovering && timed ? 1 : candidate == 0 ? 4 : 3;
            if (cycles < required) {
                return;
            }
            // High-acceptance full-depth drafting already amortizes verification
            // well. Avoid spending a short code response on exploration. This
            // exemption is only for the first window, not periodic rechecks or
            // a later phase change.
            if (initial && candidate == 0 && cap == ceiling && cap >= 7 &&
                    accepts >= cycles * cap * 0.8) {
                selected_acceptance = double(accepts) / (cycles * cap);
                initial = sweep = false;
                hold = 256;
                recovery_wait = 16;
                clear_sample();
                return;
            }
            // Once the middle probe yields at least five tokens per cycle,
            // don't spend a short response exploring tiny batches (whose best
            // possible yield is three). Later rechecks still test every shape.
            if (cap == 7 && ceiling > 7) {
                saturated_native = initial && accepts >= cycles * 4;
            }
            clear_sample();
            ++candidate;
            // a trusted cost spares a probe, but acceptance needs at least one drafting shape per sweep
            while (candidate < n_candidates && costs[candidate].cycles &&
                    (candidates[candidate] == 0 || attempts[1] > 0)) {
                ++candidate;
            }
            if (saturated_native) {
                while (candidate < n_candidates && candidates[candidate] < 7) {
                    ++candidate;
                }
            }
            if (candidate < n_candidates) {
                cap = candidates[candidate];
            } else {
                choose();
                cap = selected;
                sweep = false;
                initial = false;
                hold = cap == 0 ? idle_hold() : 256;
                idle = cap == 0 ? idle + 1 : 0;
                recovery_wait = recovering && selected == candidates[0] ? 256 : cap >= 7 ? 8 : 16;
            }
            return;
        }

        --hold;
        if (recovery_wait > 0) { --recovery_wait; }
        // Phase changes deserve a fresh comparison, not an unconditional jump
        // to full depth. Periodic exploration also recovers from target-only.
        bool changed = false;
        bool probe_up = false;
        if (cycles >= 8) {
            const double acceptance = cap ? double(accepts) / (cycles * cap) : 0.0;
            changed = cap > 0 && acceptance <= 0.50 && selected_acceptance > 0.80;
            // A shallow cap censors the later positions: even unchanged perfect
            // prefix acceptance can conceal a newly useful longer proposal.
            const bool newly_high_match = acceptance >= 0.90 && selected_acceptance < 0.80;
            if (cap > 0 && cap < ceiling && saturated > 0 && (recovery_wait == 0 || newly_high_match)) {
                const int next = cap < 7 && ceiling > 7 && floor <= 7 ? 7 : ceiling;
                const double current_us = measured_us(cap);
                const double next_us = measured_us(next);
                const double emitted = 1.0 + double(accepts) / cycles;
                // Only fully accepted prefixes can gain from an unseen tail.
                // Probe when even this optimistic bound can repay the wider
                // verification. Known shape costs need only an acceptance probe.
                const double upper_emitted = emitted + double(saturated) / cycles * (next - cap);
                probe_up = next_us == 0 || current_us == 0 ||
                    next_us / upper_emitted < 0.97 * current_us / emitted;
            }
            choose();
            cap = selected;
            if (cap == 0) { hold = std::min(hold, idle_hold()); }
            for (int i = 1; i <= ceiling; ++i) {
                attempts[i] *= 0.5;
                matches[i] *= 0.5;
            }
            prior_decay *= 0.5;
            clear_sample();
        }
        if (hold <= 0 || changed) {
            start_sweep();
        } else if (probe_up && selected < ceiling) {
            start_sweep(true);
        }
    }

private:
    // Target-only holds double while consecutive sweeps keep choosing it: each
    // recheck drafts at a losing depth.
    int idle_hold() const {
        return 32 << std::min(idle, 3);
    }

    double measured_us(int depth) const {
        if (hardware && hardware->known(depth)) {
            return hardware->costs[depth].us;
        }
        for (int j = 0; j < n_candidates; ++j) {
            if (candidates[j] == depth && costs[j].cycles) { return costs[j].us; }
        }
        return 0;
    }

    void choose() {
        const int incumbent = selected;
        const int middle = ceiling > 7 && floor <= 7 ? 7 : ceiling > 2 && floor <= 2 ? 2 : ceiling;
        const double full_us = measured_us(ceiling);
        const double middle_us = measured_us(middle);
        double prior = 0;
        if (middle < ceiling && full_us > 0 && middle_us > 0) {
            // Conservatism should reflect the cost of a wrong short-depth
            // decision. If middle is faster even with perfect full acceptance,
            // an unseen long tail cannot rescue full depth. As that worst-case
            // penalty grows, give the unseen tail a weak optimistic allowance.
            const double dominance = double(middle + 1) / (ceiling + 1);
            const double risk = (middle_us / full_us - dominance) / (1.0 - dominance);
            prior = 2 * prior_decay * std::clamp(risk, 0.0, 1.0);
        }
        const int common_prefix = floor <= 2 ? 2 : floor <= 7 ? 7 : ceiling;
        double best_cost = std::numeric_limits<double>::infinity();
        double best_acceptance = 0.0;
        ranking = {};
        n_ranked = n_candidates;
        auto consider = [&](int j) {
            const auto & sample = costs[j];
            ranking[j].depth = candidates[j];
            if (sample.cycles == 0) { return; }
            double accepted = 0.0;
            double survival = 1.0;
            // Estimate conditional survival at each position. A shallow probe
            // updates the common prefix without treating an unobserved tail as
            // a rejection. Later-position observations remain conditional on
            // reaching that position, so improving prefixes can lift the tail.
            for (int i = 1; i <= candidates[j]; ++i) {
                const double allowance = i > common_prefix ? prior : 0;
                const double n = attempts[i] + allowance;
                survival *= n ? (matches[i] + allowance) / n : 0.0;
                accepted += survival;
            }
            const double emitted = 1.0 + accepted + double(sample.extra) / sample.cycles;
            const double cost = measured_us(candidates[j]) / emitted;
            ranking[j].us = measured_us(candidates[j]);
            ranking[j].emitted = emitted;
            if (cost < best_cost * 0.97) {
                best_cost = cost;
                selected = candidates[j];
                best_acceptance = selected ? accepted / selected : 0.0;
            }
        };
        // Prefer the current choice inside the noise band even after a rescore.
        for (int j = 0; j < n_candidates; ++j) {
            if (candidates[j] == incumbent) { consider(j); }
        }
        for (int j = 0; j < n_candidates; ++j) { consider(j); }
        if (sweep || selected != incumbent) {
            selected_acceptance = best_acceptance;
        }
    }

    void clear_sample() {
        cycles = accepts = saturated = 0;
    }

    void start_sweep(bool upwards = false) {
        recovering = upwards;
        cost_sample incumbent_cost{};
        if (upwards) {
            for (int j = 0; j < n_candidates; ++j) {
                if (candidates[j] == selected) { incumbent_cost = costs[j]; }
            }
        }
        n_candidates = 0;
        auto add = [&](int value) {
            if (value < 0 || value > ceiling || (value > 0 && value < floor) ||
                    std::find(candidates.begin(), candidates.begin() + n_candidates, value) !=
                    candidates.begin() + n_candidates) {
                return;
            }
            candidates[n_candidates++] = value;
        };
        // Seven proposals is the native eight-position DFlash2 block. Two
        // covers low-match verification; the caller's ceiling is always
        // measured, including when it is below those landmarks.
        add(selected);
        if (upwards) {
            add(selected < 7 && ceiling > 7 && floor <= 7 ? 7 : ceiling);
        } else {
            add(ceiling);
            add(7);
            add(2);
            // short-block drafters (DSpark) have no native landmark between 2 and
            // their ceiling; measure the midpoint too
            if (ceiling < 7) { add((ceiling + 2) / 2); }
            if (offramp() || n_candidates == 0) { add(0); }
        }
        // The hold window already supplied observations of the incumbent. An
        // upward probe should measure the unseen tail immediately, not spend
        // another four cycles at the depth we are trying to leave.
        candidate = upwards ? 1 : 0;
        cap = candidates[candidate];
        saturated_native = false;
        sweep = true;
        costs = {};
        if (upwards) {
            costs[0] = incumbent_cost;
        } else {
            attempts.assign(ceiling + 1, 0);
            matches.assign(ceiling + 1, 0);
            prior_decay = 1;
            if (hardware) {
                for (int j = 0; j < n_candidates; ++j) {
                    const int d = candidates[j];
                    if (hardware->trusted(d)) {
                        costs[j].us = hardware->costs[d].us;
                        costs[j].cycles = 1;
                    }
                }
            }
        }
        clear_sample();
    }

    std::array<int, 6> candidates{};
    calibration * hardware = nullptr;
    struct cost_sample { double us = 0; int cycles = 0, extra = 0, steady = 0; };
    std::array<cost_sample, 6> costs{};
    std::vector<double> attempts, matches;
    int ceiling = -1, floor = 1, cap = 0, selected = 0;
    int candidate = 0, n_candidates = 0, hold = 0;
    int idle = 0; // consecutive sweeps that chose target-only
    bool sweep = false;
    bool initial = true;
    bool recovering = false;
    int recovery_wait = 0;
    bool saturated_native = false;
    int cycles = 0, accepts = 0, saturated = 0;
    int last_drafted = -1;
    double selected_acceptance = 0.0;
    double prior_decay = 1.0;
};
