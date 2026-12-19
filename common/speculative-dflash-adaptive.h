#pragma once

#include <algorithm>
#include <array>
#include <cmath>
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

    // Per-shape visit table: tracks warmup (visit 1), capture (visit 2), and
    // steady replay (visit 3+) independently per (depth, shape_tag) so
    // alternating warm verify widths (e.g. DSpark truncation) do not reset each
    // other back to cold setup.
    struct shape_visits {
        struct entry { int depth = -1; int64_t tag = 0; int visits = 0; int64_t last_seen = 0; };
        std::array<entry, 32> entries{};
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

    // Shared by a slot's requests. A depth the controller stops running keeps
    // whatever it last measured, e.g. a cold server's first request at seconds
    // per cycle, and a trusted cost is never probed again. Costs expire after
    // 1024 cycles at other depths, and a cycle four times cheaper than its mean
    // restarts the mean.
    struct calibration {
        struct sample { double us = 0, dev = 0; int count = 0; int64_t at = 0; };
        std::vector<sample> costs;
        shape_visits shapes;
        int64_t ticks = 0;
        void record(int depth, int64_t us) {
            if (depth >= (int) costs.size()) { costs.resize(depth + 1); }
            auto & s = costs[depth];
            if (cost_min()) {
                s.us = s.count ? std::min(s.us, double(us)) : us;
                s.count = std::min(s.count + 1, 3);
                return;
            }
            if (!fresh(s) || us * 4 < s.us) { s.count = 0; s.dev = 0; }
            s.at = ++ticks;
            const double prev = s.us;
            s.count = std::min(s.count + 1, 32);
            s.us += (us - s.us) / s.count;
            if (s.count >= 2) {
                const double diff = std::abs(double(us) - prev);
                s.dev += (diff - s.dev) / (s.count - 1);
            }
        }
        bool fresh(const sample & s) const { return cost_min() || ticks - s.at <= 1024; }
        int count(int depth) const {
            return depth < (int) costs.size() && fresh(costs[depth]) ? costs[depth].count : 0;
        }
        // Sweeps reuse a trusted cost without probing it again. Resident GPU
        // shapes have tight steady cycle times and converge in 2 steady samples
        // (one 3-cycle probe); noisy offloaded-MoE shapes wait for 8 samples.
        bool trusted(int depth) const {
            if (depth >= (int) costs.size() || !fresh(costs[depth])) { return false; }
            const auto & s = costs[depth];
            if (cost_min()) { return s.count >= 3; }
            if (s.count >= 8) { return true; }
            return s.count >= 2 && s.us > 0.0 && s.dev <= s.us * 0.15;
        }
        bool known(int depth) const { return count(depth) >= (cost_min() ? 3 : 1); }
    };

    int depth(int maximum, int minimum = 1, calibration * timing = nullptr, int max_verify = -1) {
        hardware = timing;
        minimum = std::max(1, minimum);
        const int ext = max_verify == 0 ? 0 : std::max(maximum, max_verify);
        if (ceiling != maximum || floor != minimum || extend_ceiling != ext) {
            ceiling = maximum;
            floor = minimum;
            extend_ceiling = ext;
            selected = maximum;
            // When hardware calibration already proves the extended ceiling
            // sits on a steep cost cliff above the native 8-token DFlash2
            // block (e.g. T > 8 MMA/MoE transitions), start warm requests at
            // d=7 instead of burning 4 cycles at the slow ceiling every time.
            // If d=7 saturates, upward recovery still explores ceiling.
            if (hardware && ceiling > 7 && floor <= 7 &&
                    hardware->trusted(ceiling) && hardware->trusted(7) &&
                    hardware->costs[ceiling].us > hardware->costs[7].us * 1.18) {
                selected = 7;
            }
            initial = true;
            failed_recoveries = 0;
            recovery_cursor = 0;
            local_override_us.assign(ceiling + 1, 0.0);
            start_sweep();
        }
        return cap;
    }

    bool searching() const { return sweep; }

    // Tracing: the last ranking (cycle cost, expected tokens per cycle per
    // candidate) and every timed cycle per depth, steady or not.
    struct ranked { int depth = 0; double us = 0, emitted = 0; };
    struct spent  { double us = 0; int cycles = 0, tokens = 0; };
    std::array<ranked, 8> ranking{};
    int n_ranked = 0;
    std::vector<spent> spending;

    // Called once per completed cycle, excluding clipped drafts or proposals
    // supplied by another implementation. Emitted includes the target token and
    // any CopySpec extension; accepted counts only our own proposal prefix.
    // shape_tag identifies external verify-shape changes (such as KV cache
    // bucket growth) that invalidate CUDA graph replay even at constant depth.
    void observe(int64_t elapsed_us, int drafted, int accepted, int emitted, int64_t shape_tag = 0) {
        // Each distinct (drafted, shape_tag) pays warmup on visit 1 and CUDA
        // graph capture on visit 2; visit 3+ reflects steady graph replay.
        const int visits = (hardware ? hardware->shapes : local_shapes).visit(drafted, shape_tag);
        const bool steady = visits >= 3 || cost_min();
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
        hold_us += elapsed_us;
        hold_steady += steady;
        if (steady) { hold_steady_us += elapsed_us; }
        hold_extra += std::max(0, emitted - accepted - 1);
        max_probed = std::max(max_probed, drafted);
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
            sample.obs += 1.0;
            sample.raw_us += (elapsed_us - sample.raw_us) / sample.obs;
            sample.extra += std::max(0, emitted - accepted - 1);
            sample.use_raw = false;
            const bool timed = hardware && hardware->trusted(cap);
            // Upward recovery probes need 3 cycles before rejecting a wider
            // depth on single-cycle noise, but a fully saturated first cycle
            // already proves the wider shape pays off. Cold uncalibrated shapes
            // with shared hardware timing run 4 cycles so cycles 3 & 4 yield
            // two clean steady graph-replay samples in a single request.
            const bool early_recover = recovering && timed && cap > 0 && accepted >= cap;
            const bool cold_hw = hardware && !timed && !cost_min();
            const int required = early_recover ? 1 : (candidate == 0 || cold_hw) ? 4 : 3;
            // Extend an uncalibrated probe up to 6 cycles when shape transitions
            // or alternating widths leave it short of steady replay samples
            // (2 steady samples for shared hardware calibration, 1 for local).
            const int need_steady = cold_hw ? 2 : (!cost_min() && !timed ? 1 : 0);
            if (cycles < required || (need_steady > 0 && sample.steady < need_steady && cycles < 6)) {
                return;
            }
            if (!cost_min() && sample.steady == 0 && sample.obs >= 4.0 && sample.raw_us > 0.0) {
                sample.use_raw = true;
                if (measured_us(cap) > 0.0 && cap < (int) local_override_us.size()) {
                    local_override_us[cap] = sample.raw_us;
                }
            } else if (!cost_min() && sample.steady > 0 && cap < (int) local_override_us.size()) {
                local_override_us[cap] = 0.0;
            }
            if (!cost_min() && sample.obs > 0.0) {
                sample.rebuild_ema = (sample.obs - sample.steady) / sample.obs;
            }
            // High-acceptance full-depth drafting already amortizes verification
            // well. Avoid spending a short code response on exploration. This
            // exemption is only for the first window, not periodic rechecks or
            // a later phase change. When shared hardware calibration is active
            // and the off-ramp baseline d=0 has never been measured, still give
            // d=0 one bounded probe before taking the shortcut; when d=0 is
            // already trusted and beats ceiling throughput, switch immediately.
            const bool need_cold_zero = offramp() && hardware && !hardware->trusted(0);
            if (initial && candidate == 0 && cap == ceiling && cap >= 7 &&
                    accepts >= cycles * cap * 0.8) {
                if (!need_cold_zero) {
                    // Rank ceiling against any already-priced candidates (e.g.
                    // trusted intermediate depths and d=0) with zero extra probes.
                    choose();
                    cap = selected;
                    sweep = false;
                    initial = false;
                    hold = cap == 0 ? idle_hold() : 256;
                    idle = cap == 0 ? idle + 1 : 0;
                    recovery_wait = 16;
                    clear_sample();
                    return;
                }
                // Skip intermediate drafting depths and measure d=0 once.
                clear_sample();
                ++candidate;
                while (candidate < n_candidates && candidates[candidate] != 0) {
                    ++candidate;
                }
                if (candidate < n_candidates) {
                    cap = candidates[candidate];
                    return;
                }
                choose();
                cap = selected;
                sweep = false;
                initial = false;
                hold = cap == 0 ? idle_hold() : 256;
                idle = cap == 0 ? idle + 1 : 0;
                recovery_wait = 16;
                return;
            }
            // Once the middle probe yields at least five tokens per cycle,
            // don't spend a short response exploring tiny batches (whose best
            // possible yield is three). Later rechecks still test every shape.
            if (cap == 7 && ceiling > 7) {
                saturated_native = initial && accepts >= cycles * 4;
            }
            // Avoid a cold target-only graph capture on single-shot (unshared)
            // requests when drafting already yields >= 4 tokens/cycle. When
            // shared hardware calibration is active, measure d=0 once so a fresh
            // baseline can compete across requests; trusted(0) then skips re-probing.
            if (initial && cap >= 2 && accepts >= cycles * 3 && (!hardware || hardware->trusted(0))) {
                skip_initial_offramp = true;
            }
            clear_sample();
            ++candidate;
            // a trusted cost spares a probe, but acceptance needs at least one drafting shape per sweep
            while (candidate < n_candidates && costs[candidate].cycles &&
                    (candidates[candidate] == 0 || attempts[1] > 0)) {
                ++candidate;
            }
            if (saturated_native) {
                // Only prune tiny batches (d=2, and already-calibrated d=0) when
                // d=7 emits >= 5 tokens/cycle; keep d=5 (max yield 6) and any
                // unmeasured shared d=0 baseline.
                while (candidate < n_candidates && candidates[candidate] < 5 &&
                        (candidates[candidate] > 0 || !hardware || hardware->trusted(0))) {
                    ++candidate;
                }
            }
            if (skip_initial_offramp) {
                while (candidate < n_candidates && candidates[candidate] == 0) {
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
                const bool failed_recovery = recovering && selected == candidates[0];
                // Preserve the remaining periodic full-sweep deadline across all
                // upward recoveries (failed or bouncing 5->7->5) so partial
                // recovery probes cannot indefinitely postpone a full sweep.
                if (cap == 0) {
                    hold = idle_hold();
                    ++idle;
                } else {
                    hold = recovering ? std::max(hold, 1) : 256;
                }
                if (failed_recovery) {
                    failed_recoveries = std::min(failed_recoveries + 1, 2);
                    ++recovery_cursor;
                    recovery_wait = 16 << failed_recoveries; // 32 -> 64 (not 256)
                } else {
                    failed_recoveries = 0;
                    recovery_cursor = 0;
                    recovery_wait = cap >= 7 ? 8 : 16;
                }
            }
            return;
        }

        --hold;
        if (recovery_wait > 0) { --recovery_wait; }
        // Phase changes deserve a fresh comparison, not an unconditional jump
        // to full depth. Periodic exploration also recovers from target-only.
        bool changed = false;
        int upward_target = -1;
        const int before_choose = selected;
        if (cycles >= 8) {
            // Update the active depth's live CopySpec extension yield, local
            // steady replay cost, and decayed rebuild-heavy total cycle cost
            // from real hold-window observations (preserving any shared replay
            // price for when replay resumes).
            for (int j = 0; j < n_candidates; ++j) {
                if (candidates[j] == cap) {
                    costs[j].extra = costs[j].extra * 0.5 + hold_extra;
                    costs[j].obs   = costs[j].obs   * 0.5 + cycles;
                    const double win_us = hold_us / cycles;
                    const double win_rebuild = double(cycles - hold_steady) / cycles;
                    costs[j].raw_us = costs[j].raw_us > 0.0
                        ? costs[j].raw_us * 0.5 + win_us * 0.5 : win_us;
                    costs[j].rebuild_ema = costs[j].rebuild_ema * 0.5 + win_rebuild * 0.5;
                    if (!cost_min()) {
                        // The first hold window after entering a depth pays at most
                        // 2 one-time entry visits (warmup + capture); don't count
                        // that initial re-entry as a recurring rebuild.
                        const bool entry_only = costs[j].hold_windows == 0 && (cycles - hold_steady) <= 2;
                        ++costs[j].hold_windows;
                        if (win_rebuild > 0.0 && !entry_only) {
                            ++costs[j].mixed_windows;
                        } else if (costs[j].rebuild_ema < 0.04) {
                            costs[j].mixed_windows = 0;
                        }
                        if (costs[j].rebuild_ema < 0.04) {
                            costs[j].use_raw = false;
                            if (cap < (int) local_override_us.size()) {
                                local_override_us[cap] = 0.0;
                            }
                        } else if (hold_steady * 2 <= cycles || costs[j].mixed_windows >= 2) {
                            costs[j].use_raw = true;
                            if (measured_us(cap) > 0.0 && cap < (int) local_override_us.size()) {
                                local_override_us[cap] = costs[j].raw_us;
                            }
                        }
                    }
                }
            }
            const double acceptance = cap ? double(accepts) / (cycles * cap) : 0.0;
            changed = cap > 0 && acceptance <= 0.50 && selected_acceptance > 0.80;
            // A shallow cap censors the later positions: even unchanged perfect
            // prefix acceptance can conceal a newly useful longer proposal.
            const bool newly_high_match = acceptance >= 0.90 && selected_acceptance < 0.80;
            if (cap > 0 && cap < ceiling && saturated > 0 && (recovery_wait == 0 || newly_high_match)) {
                const double current_us = effective_us(cap);
                const double emitted = 1.0 + double(accepts) / cycles + double(hold_extra) / cycles;
                upward_target = next_upward_target(emitted, double(saturated) / cycles, current_us);
            }
            choose();
            cap = selected;
            if (selected != before_choose) {
                for (int j = 0; j < n_candidates; ++j) {
                    if (candidates[j] == selected) { costs[j].hold_windows = 0; }
                }
            }
            if (cap == 0) {
                hold = std::min(hold, idle_hold());
                if (before_choose != 0) { ++idle; }
                stable_windows = 0;
            } else {
                bool stable = true;
                for (int j = 0; j < n_candidates; ++j) {
                    if (candidates[j] == cap && costs[j].rebuild_ema >= 0.04) { stable = false; }
                }
                if (stable && ++stable_windows >= 4) { idle = 0; }
                else if (!stable) { stable_windows = 0; }
            }
            for (int i = 1; i <= ceiling; ++i) {
                attempts[i] *= 0.5;
                matches[i] *= 0.5;
            }
            prior_decay *= 0.5;
            clear_sample();
        }
        if (hold <= 0 || changed) {
            start_sweep();
        } else if (upward_target > selected && selected == before_choose && selected < ceiling) {
            start_sweep(true, upward_target);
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
            if (candidates[j] == depth && costs[j].cycles &&
                    (cost_min() || costs[j].steady > 0)) {
                return costs[j].us;
            }
        }
        return 0;
    }

    double effective_us(int depth) const {
        for (int j = 0; j < n_candidates; ++j) {
            if (candidates[j] == depth && costs[j].use_raw && costs[j].raw_us > 0.0) {
                return costs[j].raw_us;
            }
        }
        if (depth >= 0 && depth < (int) local_override_us.size() && local_override_us[depth] > 0.0) {
            return local_override_us[depth];
        }
        const double replay = measured_us(depth);
        if (replay > 0.0) { return replay; }
        for (int j = 0; j < n_candidates; ++j) {
            if (candidates[j] == depth && costs[j].obs >= 6.0 && costs[j].raw_us > 0.0) {
                return costs[j].raw_us;
            }
        }
        return 0.0;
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
        const int common_prefix = floor <= 2 ? 2
            : (use_depth3() && floor <= 3) ? 3
            : floor <= 5 ? 5 : floor <= 7 ? 7 : ceiling;
        double best_cost = std::numeric_limits<double>::infinity();
        double best_acceptance = 0.0;
        ranking = {};
        n_ranked = n_candidates;
        bool any_priced = false;
        for (int j = 0; j < n_candidates; ++j) {
            if (costs[j].cycles > 0 && candidates[j] <= max_probed &&
                    effective_us(candidates[j]) > 0.0) {
                any_priced = true;
                break;
            }
        }
        auto consider = [&](int j) {
            const auto & sample = costs[j];
            ranking[j].depth = candidates[j];
            if (sample.cycles == 0) { return; }
            // Never select a wider depth that has never been drafted during
            // this sweep (e.g. ceiling skipped on a warm d=7 start); upward
            // recovery probes it first if the active depth saturates.
            if (candidates[j] > max_probed) { return; }
            // Prefer steady replay cost unless the current hold window is
            // rebuild-heavy (use_raw) or a 6-cycle probe timed out without a
            // steady replay; never report/publish rebuild cost as replay price.
            const double depth_us = measured_us(candidates[j]);
            const double local_us = effective_us(candidates[j]);
            if (any_priced && local_us <= 0.0) { return; }
            const double eval_us = local_us > 0.0 ? local_us : sample.us;
            double accepted = 0.0;
            double survival = 1.0;
            // Estimate conditional survival at each position. A shallow probe
            // updates the common prefix without treating an unobserved tail as
            // a rejection. Later-position observations remain conditional on
            // reaching that position, so improving prefixes can lift the tail.
            for (int i = 1; i <= candidates[j]; ++i) {
                const double allowance = (i > common_prefix && attempts[i] > 0.0) ? prior : 0.0;
                const double n = attempts[i] + allowance;
                survival *= n ? (matches[i] + allowance) / n : 0.0;
                accepted += survival;
            }
            const double extra_per_cycle = sample.obs > 0.0 ? sample.extra / sample.obs : 0.0;
            const double emitted = 1.0 + accepted + extra_per_cycle;
            const double cost = eval_us / emitted;
            ranking[j].us = sample.use_raw ? 0.0 : depth_us;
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
        hold_us = 0.0;
        hold_steady_us = 0.0;
        hold_steady = 0;
        hold_extra = 0;
    }

    bool use_depth3() const {
        if (ceiling < 5 || floor > 3) { return false; }
        if (ceiling < 7 || floor == 3) { return true; }
        if (!hardware) { return false; }
        if (hardware->trusted(3)) { return true; }
        return hardware->trusted(5) && hardware->trusted(2) &&
               hardware->costs[5].us > hardware->costs[2].us * 1.25;
    }

    int next_upward_target(double emitted, double sat_rate, double current_us) const {
        // Test each higher landmark independently against its optimistic upper
        // bound (allowing CopySpec suffix extensions up to ceiling+1 when
        // current depth saturates) and rotate across passing targets on
        // repeated failed recoveries so an unproductive d=7 cannot hide a
        // profitable d=5 (or ceiling).
        std::array<int, 6> targets{};
        int n = 0;
        auto push = [&](int d) {
            if (d > cap && d <= ceiling && d >= floor &&
                    std::find(targets.begin(), targets.begin() + n, d) == targets.begin() + n) {
                targets[n++] = d;
            }
        };
        if (cap < 7) {
            push(7);
            push(5);
            if (ceiling < 7) { push((ceiling + 2) / 2); }
            if (use_depth3()) { push(3); }
        }
        push(ceiling);
        std::array<int, 6> passing{};
        int n_passing = 0;
        for (int i = 0; i < n; ++i) {
            const int d = targets[i];
            // Don't jump directly from a shallow depth (<7) over a steep T>8
            // cost cliff unless saturation is genuinely high (>=75%); let d=7
            // (or d=5/3) handle moderate saturation first.
            if (cap < 7 && d > 7 && sat_rate < 0.75 && hardware &&
                    hardware->trusted(d) && hardware->trusted(7) &&
                    hardware->costs[d].us > hardware->costs[7].us * 1.18) {
                continue;
            }
            const double d_us = (d >= 0 && d < (int) local_override_us.size() && local_override_us[d] > 0.0)
                ? local_override_us[d] : measured_us(d);
            const int max_d = extend_ceiling > 0 ? std::max(d, extend_ceiling) : d;
            const double upper_emitted = emitted + sat_rate * (max_d - cap);
            if (d_us == 0 || current_us == 0 ||
                    d_us / upper_emitted < 0.97 * current_us / emitted) {
                passing[n_passing++] = d;
            }
        }
        if (n_passing == 0) { return -1; }
        return passing[recovery_cursor % n_passing];
    }

    int sweep_anchor() const {
        if (!hardware) { return selected; }
        std::array<int, 8> marks{};
        int n = 0;
        auto push = [&](int d) {
            if (d >= floor && d <= ceiling &&
                    std::find(marks.begin(), marks.begin() + n, d) == marks.begin() + n) {
                marks[n++] = d;
            }
        };
        push(ceiling);
        push(7);
        push(5);
        if (ceiling < 7) { push((ceiling + 2) / 2); }
        if (use_depth3()) { push(3); }
        push(2);
        push(selected);
        for (int i = 1; i < n; ++i) {
            const int v = marks[i];
            int j = i;
            while (j > 0 && marks[j - 1] < v) {
                marks[j] = marks[j - 1];
                --j;
            }
            marks[j] = v;
        }

        // Pick the widest viable landmark so periodic sweeps from a shallow
        // incumbent still observe acceptance up to every profitable wider shape.
        // Account for the full verification budget (ceiling+1, allowing CopySpec
        // suffix extensions): us(d)/(ceiling+1) >= us(s)/(s+1) strictly dominates
        // depth d even under full extension.
        for (int i = 0; i < n; ++i) {
            const int d = marks[i];
            if (!hardware->trusted(d)) { return d; }
            // Keep the 1.18x warm-start cliff shortcut for initial sweeps only;
            // periodic sweeps must still explore any ceiling not excluded by the
            // exact dominance bound below.
            if (initial && d > 7 && d > selected && floor <= 7 && hardware->trusted(7) &&
                    hardware->costs[d].us > hardware->costs[7].us * 1.18) {
                continue;
            }
            bool dominated = false;
            const int max_d = extend_ceiling > 0 ? std::max(d, extend_ceiling) : d;
            for (int j = i + 1; j < n; ++j) {
                const int s = marks[j];
                if (hardware->trusted(s) &&
                        hardware->costs[d].us * (s + 1) >= hardware->costs[s].us * (max_d + 1)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) { return d; }
        }
        return selected > 0 ? selected : ceiling;
    }

    void start_sweep(bool upwards = false, int upward_target = -1) {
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
        // Seven proposals is the native eight-position DFlash2 block. Five
        // (b=6) covers the medium-acceptance prose/code sweet spot between two
        // and seven; two covers low-match verification; ceiling is always measured.
        if (upwards) {
            add(selected);
            const int next = upward_target > selected ? upward_target
                : (selected < 7 && ceiling > 7 && floor <= 7 ? 7 : ceiling);
            add(next);
            // If d=5 sits between incumbent and next and its cost is already
            // trusted, include it so choose() can land on the exact optimum
            // across {incumbent, 5, next} without extra probe cycles.
            if (selected < 5 && next > 5 && hardware && hardware->trusted(5)) {
                add(5);
            }
            if (selected < 3 && next > 3 && use_depth3() && hardware && hardware->trusted(3)) {
                add(3);
            }
        } else {
            add(sweep_anchor());
            add(selected);
            add(ceiling);
            add(7);
            add(5);
            if (ceiling < 7) { add((ceiling + 2) / 2); }
            if (use_depth3()) { add(3); }
            add(2);
            if (offramp() || n_candidates == 0) { add(0); }
        }
        // The hold window already supplied observations of the incumbent. An
        // upward probe should measure the unseen tail immediately, not spend
        // another four cycles at the depth we are trying to leave.
        candidate = upwards ? 1 : 0;
        cap = candidates[candidate];
        saturated_native = false;
        skip_initial_offramp = false;
        sweep = true;
        stable_windows = 0;
        costs = {};
        if (upwards) {
            costs[0] = incumbent_cost;
            if (hardware) {
                for (int j = 2; j < n_candidates; ++j) {
                    const int d = candidates[j];
                    if (hardware->trusted(d)) {
                        costs[j].us = hardware->costs[d].us;
                        costs[j].cycles = 1;
                    }
                }
            }
        } else {
            attempts.assign(ceiling + 1, 0);
            matches.assign(ceiling + 1, 0);
            local_override_us.assign(ceiling + 1, 0.0);
            max_probed = 0;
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

    std::array<int, 8> candidates{};
    calibration * hardware = nullptr;
    struct cost_sample { double us = 0, raw_us = 0, obs = 0, extra = 0, rebuild_ema = 0; int cycles = 0, steady = 0, mixed_windows = 0, hold_windows = 0; bool use_raw = false; };
    std::array<cost_sample, 8> costs{};
    std::vector<double> attempts, matches, local_override_us;
    int ceiling = -1, floor = 1, extend_ceiling = 0, cap = 0, selected = 0;
    int candidate = 0, n_candidates = 0, hold = 0;
    int idle = 0; // consecutive sweeps that chose target-only
    bool sweep = false;
    bool initial = true;
    bool recovering = false;
    int recovery_wait = 0;
    int failed_recoveries = 0;
    int recovery_cursor = 0;
    int stable_windows = 0;
    bool saturated_native = false;
    bool skip_initial_offramp = false;
    int cycles = 0, accepts = 0, saturated = 0, max_probed = 0;
    double hold_us = 0.0, hold_steady_us = 0.0;
    int hold_steady = 0, hold_extra = 0;
    shape_visits local_shapes;
    double selected_acceptance = 0.0;
    double prior_decay = 1.0;
};

// Online HybridSpec-style Dinkelbach Draft-Side Selector for parallel block
// drafters (DFlash2).
//
// Because DFlash2 emits all D draft positions and their conditional top-K
// softmax distributions Q[step][0..K-1] in a single parallel drafter pass
// (sunk draft cost), we score EVERY candidate verification length
// M in [min_d..max_d] simultaneously via Dinkelbach's pooled-throughput
// objective (HybridSpec Eq. 5):
//
//   M* = argmax_{M in [min_d..max_d]} ( 1 + sum_{i=0}^{M-1} p_hat[i] - rho * C(M) )
//
// where:
//   - p_hat[i] = prod_{j=0..i} clamp(alpha_j * q_j, 0, 1) uses fast online
//     unbiased per-position calibration alpha_j (adapting within ~15 cycles to
//     prose<->code transitions while preserving full q -> 0.999 resolution),
//   - rho is the online trimmed-mean pooled throughput (emitted tokens / us),
//   - C(M) is the online steady-state round latency at verify length M, fitted
//     with HybridSpec App. D.1's smooth concave basis a + b*(M+1) + c*sqrt(M+1)
//     (falling back to linear OLS when < 3 depths are observed).
class common_speculative_dflash_dinkelbach {
public:
    // A 64-row DFlash2 block includes the anchor and up to 63 proposals.
    static constexpr int k_max_tracked = 63;

    explicit common_speculative_dflash_dinkelbach(int max_depth = 15, bool is_dense = false)
        : max_depth_(std::clamp(max_depth, 1, k_max_tracked))
        , is_dense_(is_dense) {
        reset_all();
    }

    void set_max_depth(int max_depth) {
        max_depth_ = std::clamp(max_depth, 1, k_max_tracked);
    }

    void reset_all() {
        reset_timing();
        alpha_acc_.fill(0.0);
        alpha_prob_.fill(0.0);
    }

    void reset_timing() {
        depth_us_.fill(0.0);
        depth_count_.fill(0);
        depth_visits_.fill(0);
        ema_emitted_   = 0.0;
        ema_cycle_us_  = 0.0;
        ema_weight_    = 0.0;
        steady_cycles_ = 0;
    }

    void soften_timing() {
        for (int d = 1; d <= k_max_tracked; ++d) {
            depth_count_[d] = std::min(depth_count_[d], 4);
        }
    }

    void reset_request() {
        if (ema_weight_ > 4.0) {
            const double scale = 4.0 / ema_weight_;
            ema_emitted_  *= scale;
            ema_cycle_us_ *= scale;
            ema_weight_    = 4.0;
        }
        for (int j = 0; j < k_max_tracked; ++j) {
            alpha_acc_[j]  *= 0.35;
            alpha_prob_[j] *= 0.35;
        }
    }

    double alpha(int pos) const {
        if (pos < 0 || pos >= k_max_tracked) {
            return 0.85;
        }
        constexpr double n0 = 6.0;
        constexpr double a0 = 0.85;
        return std::clamp((alpha_acc_[pos] + a0 * n0) / (alpha_prob_[pos] + n0), 0.15, 1.35);
    }

    double calibrated_accept(double q, int pos = 0) const {
        return std::clamp(alpha(pos) * std::clamp(q, 0.0, 1.0), 0.02, 0.995);
    }

    double rho_tok_per_us() const {
        if (ema_weight_ < 2.0 || ema_cycle_us_ <= 0.0) {
            return 0.0;
        }
        return ema_emitted_ / ema_cycle_us_;
    }

    // Fit HybridSpec App. D.1 concave cost model C(m) = a + b*(m+1) + c*sqrt(m+1)
    // (falling back to linear a + b*(m+1) when < 3 steady depths are available).
    bool fit_cost_curve(double & a_out, double & b_out, double & c_out, double & mean_y_out) const {
        double sum_w = 0.0, sum_d = 0.0, sum_y = 0.0;
        int n_depths = 0;
        for (int d = 1; d <= max_depth_; ++d) {
            if (depth_count_[d] >= 2 && depth_us_[d] > 0.0) {
                const double w = (double) std::min(depth_count_[d], 16);
                sum_w += w;
                sum_d += w * (double) (d + 1);
                sum_y += w * depth_us_[d];
                ++n_depths;
            }
        }
        if (n_depths < 2 || sum_w <= 0.0) {
            return false;
        }
        const double mean_d = sum_d / sum_w;
        const double mean_y = sum_y / sum_w;
        mean_y_out = mean_y;

        double num = 0.0, den = 0.0;
        for (int d = 1; d <= max_depth_; ++d) {
            if (depth_count_[d] >= 2 && depth_us_[d] > 0.0) {
                const double w = (double) std::min(depth_count_[d], 16);
                const double dd = (double) (d + 1) - mean_d;
                num += w * dd * (depth_us_[d] - mean_y);
                den += w * dd * dd;
            }
        }
        if (den < 1.5) {
            return false;
        }
        // Dense target verify latency is nearly flat across small batch widths (weights
        // are read once regardless of m), whereas MoE verify scales with activated experts.
        const double min_slope_frac = is_dense_ ? 0.0 : 0.015;
        const double lin_b = std::clamp(num / den, min_slope_frac * mean_y, 0.25 * mean_y);
        const double lin_a = mean_y - lin_b * mean_d;

        if (n_depths < 3) {
            a_out = lin_a;
            b_out = lin_b;
            c_out = 0.0;
            return true;
        }

        double M[3][4] = {};
        for (int d = 1; d <= max_depth_; ++d) {
            if (depth_count_[d] >= 2 && depth_us_[d] > 0.0) {
                const double wt = (double) std::min(depth_count_[d], 16);
                const double f[3] = { 1.0, (double) (d + 1), std::sqrt((double) (d + 1)) };
                const double y = depth_us_[d];
                for (int r = 0; r < 3; ++r) {
                    for (int col = 0; col < 3; ++col) {
                        M[r][col] += wt * f[r] * f[col];
                    }
                    M[r][3] += wt * f[r] * y;
                }
            }
        }
        M[2][2] += 0.25 * sum_w;

        for (int col = 0; col < 3; ++col) {
            int piv = col;
            for (int r = col + 1; r < 3; ++r) {
                if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) {
                    piv = r;
                }
            }
            if (std::fabs(M[piv][col]) < 1e-9) {
                a_out = lin_a;
                b_out = lin_b;
                c_out = 0.0;
                return true;
            }
            if (piv != col) {
                for (int j = col; j < 4; ++j) {
                    std::swap(M[col][j], M[piv][j]);
                }
            }
            const double inv = 1.0 / M[col][col];
            for (int j = col; j < 4; ++j) {
                M[col][j] *= inv;
            }
            for (int r = 0; r < 3; ++r) {
                if (r == col) { continue; }
                const double fac = M[r][col];
                for (int j = col; j < 4; ++j) {
                    M[r][j] -= fac * M[col][j];
                }
            }
        }
        const double a = M[0][3];
        const double b = M[1][3];
        const double c = M[2][3];
        const double s_lo = b + c / (2.0 * std::sqrt(2.0));
        const double s_hi = b + c / (2.0 * std::sqrt((double) (max_depth_ + 1)));
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) ||
            s_lo < min_slope_frac * mean_y || s_hi < min_slope_frac * mean_y ||
            s_lo > 0.30 * mean_y  || s_hi > 0.30 * mean_y) {
            a_out = lin_a;
            b_out = lin_b;
            c_out = 0.0;
            return true;
        }
        a_out = a;
        b_out = b;
        c_out = c;
        return true;
    }

    double marginal_us() const {
        double a = 0.0, b = 0.0, c = 0.0, my = 0.0;
        if (!fit_cost_curve(a, b, c, my)) {
            return 0.0;
        }
        const double w_mid = 0.5 * (double) (max_depth_ + 2);
        return b + c / (2.0 * std::sqrt(std::max(2.0, w_mid)));
    }

    // Select optimal verification length M* in [min_d..max_d] using HybridSpec
    // Eq. 5 global argmax over all candidate depths. Also populates out_probs[0..D-1]
    // for unbiased post-verify calibration.
    int select(const float * q_rows, int top_k, int n_steps, int min_d, int max_d,
               float * out_probs, int out_cap) const {
        const int d_lim = std::min({ n_steps, max_d, max_depth_ });
        const int d_min = std::clamp(min_d, 1, std::max(1, d_lim));
        // Even a forced width supplies fresh confidence for observe().
        if (d_lim <= 0 || !q_rows || top_k <= 0) {
            return d_lim;
        }

        double p_hat[k_max_tracked];
        double surv = 1.0;
        for (int i = 0; i < d_lim; ++i) {
            const float * row = q_rows + (size_t) i * (size_t) top_k;
            float q_max = 0.0f;
            for (int c = 0; c < top_k; ++c) {
                if (row[c] > q_max) {
                    q_max = row[c];
                }
            }
            if (out_probs && i < out_cap) {
                out_probs[i] = q_max;
            }
            const double cal_c = calibrated_accept((double) q_max, i);
            surv *= cal_c;
            p_hat[i] = surv;
        }

        const double rho = rho_tok_per_us();
        double a = 0.0, b = 0.0, c = 0.0, mean_y = 0.0;
        const bool have_cost = (rho > 0.0) && fit_cost_curve(a, b, c, mean_y);

        int best_m = d_min;
        double best_score = -std::numeric_limits<double>::infinity();
        double cum_gain = 1.0;
        for (int m = 1; m <= d_lim; ++m) {
            cum_gain += p_hat[m - 1];
            if (m < d_min) {
                continue;
            }
            double cost_term = 0.0;
            if (have_cost) {
                // Always score with the smooth monotonic fitted curve C(m) (as
                // in HybridSpec App. A.2) rather than raw per-depth EMAs so a
                // single noisy visit at depth m never permanently shadows m.
                const double w = (double) (m + 1);
                const double c_us = a + b * w + c * std::sqrt(w);
                cost_term = rho * c_us;
            } else {
                // Cold-start affine prior before 2 depths have steady timings.
                // Dense targets have near-zero marginal verify cost per extra draft token,
                // so explore deep instead of getting trapped at tiny widths.
                const double cold_slope = is_dense_ ? 0.03 : 0.22;
                cost_term = cold_slope * (double) m;
            }
            const double score = cum_gain - cost_term;
            // Strict > favors shorter M on ties (HybridSpec Sec. 3.3).
            if (score > best_score) {
                best_score = score;
                best_m = m;
            }
        }
        return best_m;
    }

    void observe(int64_t elapsed_us, int drafted, int accepted, int emitted,
                 bool steady, const float * probs, int n_probs) {
        if (drafted <= 0 || accepted < 0 || accepted > drafted) {
            return;
        }

        // Unbiased conditional per-position calibration: update position j only
        // when positions 0..j-1 were all accepted.
        const int lim = std::min({ drafted, accepted + 1, n_probs, k_max_tracked });
        for (int j = 0; j < lim; ++j) {
            const double q = std::clamp((double) probs[j], 0.01, 1.0);
            const double y = (accepted > j) ? 1.0 : 0.0;
            alpha_acc_[j]  = alpha_acc_[j]  * 0.95 + y;
            alpha_prob_[j] = alpha_prob_[j] * 0.95 + q;
        }

        if (!steady || elapsed_us <= 0) {
            return;
        }
        const int total_emitted = emitted > 0 ? emitted : (accepted + 1);
        const double us = (double) elapsed_us;

        if (drafted >= 1 && drafted <= max_depth_) {
            const int visits = ++depth_visits_[drafted];
            if (visits >= 3) {
                int & cnt = depth_count_[drafted];
                double & avg = depth_us_[drafted];
                if (cnt == 0) {
                    avg = us;
                    cnt = 1;
                } else if (us < avg) {
                    const double step = (cnt < 8) ? 0.50 : 0.20;
                    avg += step * (us - avg);
                    cnt = std::min(cnt + 1, 32);
                } else if (us <= avg * 1.20) {
                    avg += 0.05 * (us - avg);
                    cnt = std::min(cnt + 1, 32);
                }
            }
        }

        const double ref_us = (drafted >= 1 && drafted <= max_depth_ && depth_count_[drafted] >= 2 && depth_us_[drafted] > 0.0)
            ? depth_us_[drafted]
            : (ema_weight_ >= 2.0 && ema_cycle_us_ > 0.0 ? (ema_cycle_us_ / ema_weight_) : us);
        if (ema_weight_ < 2.0 || us <= ref_us * 1.30) {
            ema_emitted_  = ema_emitted_  * 0.96 + (double) total_emitted;
            ema_cycle_us_ = ema_cycle_us_ * 0.96 + us;
            ema_weight_   = ema_weight_   * 0.96 + 1.0;
            ++steady_cycles_;
        }
    }

    int steady_cycles() const { return steady_cycles_; }
    double depth_us(int d) const { return (d >= 1 && d <= max_depth_) ? depth_us_[d] : 0.0; }
    int depth_count(int d) const { return (d >= 1 && d <= max_depth_) ? depth_count_[d] : 0; }

private:
    int max_depth_ = 15;
    bool is_dense_ = false;
    std::array<double, k_max_tracked + 1> depth_us_{};
    std::array<int,    k_max_tracked + 1> depth_count_{};
    std::array<int,    k_max_tracked + 1> depth_visits_{};
    std::array<double, k_max_tracked>     alpha_acc_{};
    std::array<double, k_max_tracked>     alpha_prob_{};
    double ema_emitted_   = 0.0;
    double ema_cycle_us_  = 0.0;
    double ema_weight_    = 0.0;
    int    steady_cycles_ = 0;
};
