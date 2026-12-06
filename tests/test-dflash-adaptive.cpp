#include "../common/speculative-dflash-adaptive.h"

#include <cassert>
#include <cstdio>

// Synthetic cycle costs isolate policy from GPU timing noise. Live gates still
// measure the search overhead, which is deliberately not hidden in these tests.
static int settle(common_speculative_dflash_adaptive & policy, int maximum, int winner) {
    for (int i = 0; i < 100; ++i) {
        const int depth = policy.depth(maximum);
        const int accepted = depth > 0 ? std::min(depth, winner > 2 ? 6 : 1) : 0;
        const int tokens = accepted + 1;
        policy.observe((depth == winner ? 5000 : 12000) * tokens, depth, accepted, tokens);
        if (!policy.searching()) {
            return policy.depth(maximum);
        }
    }
    assert(false);
    return -1;
}

int main() {
    // Reuse hardware cost, never a prior request's acceptance or chosen depth.
    // Steep ceiling cliff (100 ms at d=12 vs 40 ms at d=7): warm request starts
    // directly at d=7 instead of burning 4 cycles at the slow ceiling.
    common_speculative_dflash_adaptive::calibration timing;
    for (int i = 0; i < 8; ++i) {
        timing.record(12, 100000);
        timing.record(7, 40000);
        timing.record(5, 36000);
        timing.record(2, 30000);
        timing.record(0, 20000);
    }
    common_speculative_dflash_adaptive warm;
    for (int i = 0; i < 4; ++i) {
        assert(warm.depth(12, 1, &timing) == 7);
        warm.observe(40000, 7, 6, 7);
    }
    assert(warm.depth(12, 1, &timing) == 7 && !warm.searching());
    common_speculative_dflash_adaptive fresh;
    assert(fresh.depth(12, 1, &timing) == 7 && fresh.searching());
    // Flat cost curve (44 ms at d=12 vs 40 ms at d=7): warm request still
    // starts at ceiling d=12 so dense models keep full-block startup.
    common_speculative_dflash_adaptive::calibration flat_timing;
    for (int i = 0; i < 8; ++i) {
        flat_timing.record(12, 44000);
        flat_timing.record(7, 40000);
        flat_timing.record(5, 36000);
        flat_timing.record(2, 30000);
        flat_timing.record(0, 20000);
    }
    common_speculative_dflash_adaptive flat_warm;
    for (int i = 0; i < 4; ++i) {
        assert(flat_warm.depth(12, 1, &flat_timing) == 12);
        flat_warm.observe(44000, 12, 5, 6);
    }
    assert(flat_warm.depth(12, 1, &flat_timing) == 5 && !flat_warm.searching());
    common_speculative_dflash_adaptive flat_high;
    for (int i = 0; i < 4; ++i) {
        assert(flat_high.depth(12, 1, &flat_timing) == 12);
        flat_high.observe(44000, 12, 10, 11);
    }
    assert(flat_high.depth(12, 1, &flat_timing) == 12 && !flat_high.searching());
    // An entirely rejected observed prefix must extinguish the tail allowance.
    // The prior is not permission to fabricate acceptance in low-match prose;
    // the known target-only cost then beats even the cheapest drafting shape.
    const bool offramp = common_speculative_dflash_adaptive::offramp();
    common_speculative_dflash_adaptive reject;
    for (int i = 0; i < 4; ++i) {
        const int d = reject.depth(12, 1, &timing);
        reject.observe(d == 12 ? 100000 : 40000, d, 0, 1);
    }
    assert(reject.depth(12, 1, &timing) == (offramp ? 0 : 2));
    common_speculative_dflash_adaptive::calibration recovery_timing;
    for (int i = 0; i < 8; ++i) {
        recovery_timing.record(12, 24000);
        recovery_timing.record(7, 15000);
        recovery_timing.record(2, 10000);
        recovery_timing.record(0, 20000);
    }
    common_speculative_dflash_adaptive censored;
    for (int i = 0; i < 40 && censored.depth(12, 1, &recovery_timing) != 2; ++i) {
        const int d = censored.depth(12, 1, &recovery_timing);
        censored.observe(d == 12 ? 24000 : 15000, d, 1, 2);
    }
    assert(censored.depth(12, 1, &recovery_timing) == 2);
    for (int i = 0; i < 16; ++i) {
        const int accepted = i % 2 ? 2 : 0;
        censored.observe(10000, 2, accepted, accepted + 1);
    }
    // Only 50% acceptance at depth two, but successful prefixes could conceal
    // enough accepted tail tokens to make the known depth-seven cost worthwhile.
    const int recovered = censored.depth(12, 1, &recovery_timing);
    assert(recovered >= 7);
    censored.observe(recovered == 7 ? 15000 : 24000, recovered, recovered, recovered + 1);
    assert(!censored.searching());
    for (int maximum : {0, 1, 2, 3, 4, 7, 12}) {
        for (int winner : {0, 2, 4, 7, 12}) {
            if (winner == 0 && maximum != 0) { continue; }
            if (winner > maximum) { continue; }
            if (winner == 4 && maximum != 4) { continue; }
            common_speculative_dflash_adaptive policy;
            assert(settle(policy, maximum, winner) == winner);
        }
    }
    // Finding middle depth must not depend on poor acceptance at full depth.
    common_speculative_dflash_adaptive policy;
    assert(settle(policy, 12, 7) == 7);
    // A changed request ceiling invalidates the old search; never exceed it.
    assert(policy.depth(2) == 2);
    assert(settle(policy, 2, 2) == 2);
    // Fully accepted shallow drafts trigger exploration rather than permanent
    // depth-2 lock-in. Rejected drafts are a separate phase-change signal.
    common_speculative_dflash_adaptive shallow;
    assert(settle(shallow, 12, 2) == 2);
    for (int i = 0; i < 16; ++i) {
        shallow.observe(15000, 2, 2, 3);
    }
    // Recovery measures the unseen positions immediately; it must not spend
    // another incumbent window at two after the high-match window just did so.
    assert(shallow.depth(12) > 2);
    // An explicit zero ceiling must not prevent recovery when the caller
    // changes its limit. It is not an automatically selected off-ramp.
    common_speculative_dflash_adaptive off;
    assert(settle(off, 0, 0) == 0);
    for (int i = 0; i < 32; ++i) { off.observe(12000, 0, 0, 1); }
    assert(off.searching());
    assert(settle(off, 12, 12) == 12);
    // Clipped/failed attempts do not price the configured shape.
    common_speculative_dflash_adaptive clipped;
    assert(clipped.depth(12) == 12);
    for (int i = 0; i < 100; ++i) { clipped.observe(10, 1, 1, 2); }
    assert(clipped.depth(12) == 12);
    assert(settle(clipped, 12, 7) == 7);
    // The depth-7 arm encounters an unusually easy sentence. Pooling prefix
    // observations must not mistake that difference for a faster kernel.
    common_speculative_dflash_adaptive uneven;
    for (int i = 0; i < 100; ++i) {
        const int depth = uneven.depth(12);
        const int accepted = depth == 7 ? 3 : depth == 0 || depth == 12 ? 0 : 1;
        const int time = depth == 12 ? 80000 : depth == 7 ? 50000 :
                         (depth == 5 || depth == 4) ? 45000 : depth == 2 ? 30000 : 20000;
        uneven.observe(time, depth, accepted, accepted + 1);
        if (!uneven.searching()) { break; }
    }
    assert(uneven.depth(12) == 2 && !uneven.searching());
    // High-match short responses avoid a tour of smaller batches. A periodic
    // recheck must still test middle depth even when acceptance stays perfect.
    common_speculative_dflash_adaptive code;
    for (int i = 0; i < 20; ++i) {
        const int depth = code.depth(12);
        assert(depth == 12 || depth == 7);
        code.observe(depth == 12 ? 100000 : 45000, depth, depth, depth + 1);
        if (!code.searching()) { break; }
    }
    assert(code.depth(12) == 12 && !code.searching());
    for (int i = 0; i < 256; ++i) { code.observe(100000, 12, 12, 13); }
    assert(code.searching());
    for (int i = 0; i < 20; ++i) {
        const int depth = code.depth(12);
        code.observe(depth == 12 ? 100000 : 45000, depth, depth, depth + 1);
        if (!code.searching()) { break; }
    }
    assert(code.depth(12) == 7 && !code.searching());
    // Falling acceptance is reversible too; a perfect code window doesn't
    // entitle the controller to keep its depth throughout subsequent prose.
    for (int i = 0; i < 8; ++i) { code.observe(45000, 7, 0, 1); }
    assert(code.searching());
    assert(settle(code, 12, 2) == 2);
    common_speculative_dflash_adaptive minimum;
    for (int i = 0; i < 40; ++i) {
        const int depth = minimum.depth(12, 5);
        assert(depth == 0 || depth >= 5);
        minimum.observe(10000, depth, 0, 1);
    }
    // Independent slots must not share learned depths.
    assert(policy.depth(2) == 2);
    common_speculative_dflash_adaptive reset;
    assert(reset.depth(12) == 12);
    // Offloaded MoE verification varies per cycle. Depth three is slower on
    // average (105 ms per 2.5 tokens vs 87 ms per 2.25) but has cheap cycles;
    // the depth that runs most must not win on its luckiest cycle.
    common_speculative_dflash_adaptive::calibration noisy_timing;
    int late = -1;
    for (int request = 0; request < 6; ++request) {
        common_speculative_dflash_adaptive noisy;
        for (int i = 0; i < 300; ++i) {
            const int depth = noisy.depth(3, 1, &noisy_timing);
            const int accepted = std::min(depth, i % 4);
            noisy.observe(depth == 3 ? (i % 2 ? 150000 : 60000) : 87000, depth, accepted, accepted + 1);
        }
        late = noisy.depth(3, 1, &noisy_timing);
    }
    assert(common_speculative_dflash_adaptive::cost_min() || late == 2);
    // A cold server's first request runs seconds per cycle. Neither the depth
    // it settled on nor the one it abandoned may keep pricing later requests.
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        for (int winner : {2, 0}) {
            common_speculative_dflash_adaptive::calibration cold_timing;
            int chosen = 0;
            for (int request = 0; request < 8; ++request) {
                common_speculative_dflash_adaptive cold;
                for (int i = 0; i < 300; ++i) {
                    const int depth = cold.depth(2, 1, &cold_timing);
                    const int accepted = std::min(depth, i % 4);
                    const int warm = depth == 0 ? 40000 : winner == 2 ? 80000 : 120000;
                    const int scale = request > 0 ? 1 : depth == 0 ? (winner == 2 ? 45 : 60) : (winner == 2 ? 60 : 20);
                    cold.observe(warm * scale, depth, accepted, accepted + 1);
                    chosen += request == 7 && depth == winner;
                }
            }
            assert(chosen >= 270);
        }
    }
    // Offloaded MoE at 3 GPUs: a target-only token (33 ms) beats drafting at
    // ~1.5 tokens per verify (52-58 ms/token), so the controller stops drafting.
    // A high-match phase must win drafting back although every drafting cost is
    // already trusted and target-only cycles observe no acceptance.
    if (offramp) {
        common_speculative_dflash_adaptive::calibration ramp_timing;
        common_speculative_dflash_adaptive ramp;
        int zero = 0, drafting = 0;
        for (int i = 0; i < 3000; ++i) {
            const bool easy = i >= 1000;
            const int depth = ramp.depth(3, 1, &ramp_timing);
            const int accepted = easy ? depth : std::min(depth, i % 2);
            ramp.observe(depth == 0 ? 33000 : 60000 + 9000 * depth, depth, accepted, accepted + 1);
            if (i >= 500 && i < 1000) { zero += depth == 0; }
            if (i >= 2000) { drafting += depth == 3; }
        }
        assert(zero >= 450 && drafting >= 900);
    }
    // Exercise changing limits, request resets, warm timing reuse, CopySpec
    // progress, and clipped proposals independently of GPU scheduling.
    common_speculative_dflash_adaptive walk;
    common_speculative_dflash_adaptive::calibration walk_timing;
    uint32_t random = 17;
    int maximum = 12, floor = 1;
    for (int i = 0; i < 20000; ++i) {
        random = random * 1664525u + 1013904223u;
        if (i % 500 == 0) {
            maximum = (random >> 16) % 25;
            floor = 1 + random % std::max(1, maximum);
            walk = {};
        }
        const int depth = walk.depth(maximum, floor, &walk_timing);
        assert(depth >= 0 && depth <= maximum);
        assert(depth == 0 ? maximum == 0 || offramp : depth >= floor);
        const int accepted = random % (depth + 1);
        if (i % 7 == 0) {
            walk.observe(1, depth - 1, std::max(0, accepted - 1), accepted + 1);
        } else {
            walk.observe(5000 + random % 30000, depth, accepted, accepted + 1 + i % 3);
        }
        for (const auto & sample : walk_timing.costs) {
            assert(sample.count == 0 || sample.us >= 5000);
        }
    }
    // A single unlucky cycle during upward recovery must not lock out d=7 for
    // the rest of the request; 3-cycle recovery rides through 1-cycle noise.
    {
        common_speculative_dflash_adaptive::calibration rec;
        for (int i = 0; i < 4; ++i) {
            rec.record(12, 14570);
            rec.record(7, 9300);
            rec.record(5, 8770);
            rec.record(2, 7650);
            rec.record(0, 5830);
        }
        assert(rec.trusted(12) && rec.trusted(7) && rec.trusted(5) && rec.trusted(2));
        common_speculative_dflash_adaptive noisy_up;
        for (int i = 0; i < 4; ++i) {
            assert(noisy_up.depth(12, 1, &rec) == 7);
            noisy_up.observe(9300, 7, 1, 2); // low-match start -> picks d=2
        }
        assert(noisy_up.depth(12, 1, &rec) == 2 && !noisy_up.searching());
        // Code section begins: d=2 saturates for 16 cycles -> triggers upward probe to d=7.
        for (int i = 0; i < 16; ++i) {
            noisy_up.observe(7650, 2, 2, 3);
        }
        assert(noisy_up.depth(12, 1, &rec) == 7 && noisy_up.searching());
        // Cycle 1 of probe hits noise (0 accepts); must NOT abort on 1 cycle.
        noisy_up.observe(9300, 7, 0, 1);
        assert(noisy_up.searching() && noisy_up.depth(12, 1, &rec) == 7);
        noisy_up.observe(9300, 7, 5, 6);
        noisy_up.observe(9300, 7, 6, 7);
        assert(!noisy_up.searching() && noisy_up.depth(12, 1, &rec) == 7);
    }
    // Blackwell NVFP4 prose vs code: warm requests start at d=7 (never d=12),
    // pick d=5 when positions 6..7 fail (prose) and d=7 when they hold (code).
    {
        common_speculative_dflash_adaptive::calibration bw;
        const int need = common_speculative_dflash_adaptive::cost_min() ? 3 : 2;
        for (int i = 0; i < need; ++i) { // 2 tight steady samples already trusted in default mode!
            bw.record(12, 14570);
            bw.record(7, 9300);
            bw.record(5, 8770);
            bw.record(2, 7650);
            bw.record(0, 5830);
        }
        assert(bw.trusted(12) && bw.trusted(7) && bw.trusted(5) && bw.trusted(2) && bw.trusted(0));
        common_speculative_dflash_adaptive prose;
        for (int i = 0; i < 4; ++i) {
            assert(prose.depth(12, 1, &bw) == 7);
            prose.observe(9300, 7, i % 2 ? 5 : 1, i % 2 ? 6 : 2); // avg 3.0 acc, 0 past pos 5
        }
        assert(!prose.searching() && prose.depth(12, 1, &bw) == 5);
        common_speculative_dflash_adaptive code_bw;
        for (int i = 0; i < 4; ++i) {
            assert(code_bw.depth(12, 1, &bw) == 7);
            code_bw.observe(9300, 7, i % 2 ? 6 : 2, i % 2 ? 7 : 3); // strong tail -> d=7
        }
        assert(!code_bw.searching() && code_bw.depth(12, 1, &bw) == 7);
    }
    // Cold graph warmup (cycle 1) and graph capture (cycle 2) spikes must not
    // poison hardware calibration: only cycles 3+ record steady replay cost.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration cold_graph;
        common_speculative_dflash_adaptive probe;
        int last_d = -1, run = 0;
        probe.depth(12, 1, &cold_graph);
        for (int i = 0; i < 40 && probe.searching(); ++i) {
            const int d = probe.depth(12, 1, &cold_graph);
            if (d == last_d) { ++run; } else { last_d = d; run = 0; }
            const int64_t steady_us = d == 12 ? 14570 : d == 7 ? 9300 : d == 5 ? 8770 : d == 2 ? 7650 : 5830;
            const int64_t us = run == 0 ? 38000 : run == 1 ? 15000 : steady_us;
            probe.observe(us, d, std::min(d, 2), std::min(d, 2) + 1);
        }
        assert(!probe.searching());
        assert(cold_graph.trusted(12) && cold_graph.trusted(7) && cold_graph.trusted(5) && cold_graph.trusted(2));
        assert(!offramp || cold_graph.trusted(0));
        assert(cold_graph.costs[5].us >= 8700 && cold_graph.costs[5].us <= 8850);
        assert(cold_graph.costs[7].us >= 9250 && cold_graph.costs[7].us <= 9350);
    }
    // Finding 1: cold target-only baseline must not be suppressed at 1 accepted
    // proposal/cycle when target-only (2 ms) beats drafting (8 ms / 2 tok = 4 ms/tok).
    if (offramp) {
        common_speculative_dflash_adaptive::calibration f1_cal;
        common_speculative_dflash_adaptive f1;
        int chose_zero = 0;
        for (int i = 0; i < 120; ++i) {
            const int d = f1.depth(7, 1, &f1_cal);
            const int acc = d > 0 ? 1 : 0;
            f1.observe(d == 0 ? 2000 : 8000, d, acc, acc + 1);
            chose_zero += !f1.searching() && f1.depth(7, 1, &f1_cal) == 0;
        }
        assert(f1_cal.trusted(0));
        assert(chose_zero >= 80);
    }
    // Finding 2: recovery from d=2 must find profitable d=5 even when d=7 and d=12
    // are too expensive to beat d=2 at full acceptance (both via upward recovery
    // and via periodic sweep).
    {
        common_speculative_dflash_adaptive::calibration f2_cal;
        for (int i = 0; i < 4; ++i) {
            f2_cal.record(12, 12000);
            f2_cal.record(7, 12000);
            f2_cal.record(5, 4000);
            f2_cal.record(2, 3000);
            f2_cal.record(0, 6000);
        }
        common_speculative_dflash_adaptive f2;
        int at_five = 0;
        for (int i = 0; i < 420; ++i) {
            const int d = f2.depth(12, 1, &f2_cal);
            const int acc = d > 0 ? std::min(d, i < 48 ? 1 : 5) : 0;
            const int us = d == 12 ? 12000 : d == 7 ? 12000 : d == 5 ? 4000 : d == 2 ? 3000 : 6000;
            f2.observe(us, d, acc, acc + 1);
            if (i >= 100 && !f2.searching()) { at_five += f2.depth(12, 1, &f2_cal) == 5; }
        }
        assert(at_five >= 300);
    }
    // Finding 3: cold-start pruning when d=7 emits 5 tokens must keep d=5 (whose
    // max yield is 6 tokens and can match d=7 at lower cost).
    {
        common_speculative_dflash_adaptive f3;
        for (int i = 0; i < 120; ++i) {
            const int d = f3.depth(12);
            const int acc = d > 0 ? std::min(d, 4) : 0;
            const int us = d == 12 ? 15000 : d == 7 ? 9000 : d == 5 ? 6000 : d == 2 ? 5000 : 4000;
            f3.observe(us, d, acc, acc + 1);
        }
        assert(!f3.searching() && f3.depth(12) == 5);
    }
    // Finding 4: ceiling=5 must retain its midpoint d=3 so floor=3, ceiling=5
    // can pick the cheaper d=3 shape.
    {
        common_speculative_dflash_adaptive f4;
        for (int i = 0; i < 120; ++i) {
            const int d = f4.depth(5, 3);
            const int acc = d > 0 ? std::min(d, 3) : 0;
            const int us = d == 5 ? 8000 : d == 3 ? 4000 : 5000;
            f4.observe(us, d, acc, acc + 1);
        }
        assert(!f4.searching() && f4.depth(5, 3) == 3);
    }
    // Finding 5 + R2 Finding 1: crossing a verify-shape boundary mid-probe must
    // reset steady_run, extend the cold probe (up to 6 cycles) so 2 clean steady
    // replay samples are collected in the *same* controller, and rank d=7 at its
    // true 9300 us replay cost over d=5 at 10000 us.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration f5_cal;
        common_speculative_dflash_adaptive f5;
        assert(f5.depth(7, 1, &f5_cal) == 7);
        // Cycles 1 & 2 in shape 0 (warmup + capture)
        f5.observe(35000, 7, 3, 4, /*shape_tag=*/0);
        f5.observe(15000, 7, 3, 4, /*shape_tag=*/0);
        // Cycles 3 & 4 enter shape 1 (warmup + capture for wider graph)
        f5.observe(14800, 7, 3, 4, /*shape_tag=*/1);
        f5.observe(14900, 7, 3, 4, /*shape_tag=*/1);
        // Neither spike from shape 1 may be recorded or trusted, and probe stays on d=7.
        assert(!f5_cal.trusted(7) && f5_cal.count(7) == 0);
        assert(f5.searching() && f5.depth(7, 1, &f5_cal) == 7);
        // Cycles 5 & 6 in shape 1 collect 2 steady replay samples (9300 us).
        f5.observe(9300, 7, 3, 4, /*shape_tag=*/1);
        f5.observe(9310, 7, 3, 4, /*shape_tag=*/1);
        assert(f5_cal.trusted(7) && f5_cal.costs[7].us >= 9250 && f5_cal.costs[7].us <= 9350);
        // Finish the same controller's sweep with d=5 at 10000 us, d=2 at 10000 us, d=0 at 10000 us:
        // d=7 (9305 us / 4 tok) must beat d=5 (10000 us / 4 tok) in this same controller.
        for (int i = 0; i < 40 && f5.searching(); ++i) {
            const int d = f5.depth(7, 1, &f5_cal);
            const int acc = std::min(d, 3);
            f5.observe(d == 7 ? 9300 : 10000, d, acc, acc + 1, /*shape_tag=*/1);
        }
        assert(!f5.searching() && f5.depth(7, 1, &f5_cal) == 7);
    }
    // R2 Finding 3: periodic exploration from d=0 must not apply the 1.25x
    // warm-start cliff shortcut and bypass a profitable ceiling (d=12: 12/13=0.923
    // beats d=0: 1.000, whereas d=7: 9/8=1.125 loses to d=0).
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r2f3_cal;
        for (int i = 0; i < 4; ++i) {
            r2f3_cal.record(0, 1000);
            r2f3_cal.record(2, 4000);
            r2f3_cal.record(5, 7000);
            r2f3_cal.record(7, 9000);
            r2f3_cal.record(12, 12000);
        }
        common_speculative_dflash_adaptive r2f3;
        int at_twelve = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r2f3.depth(12, 1, &r2f3_cal);
            const int us = d == 0 ? 1000 : d == 2 ? 4000 : d == 5 ? 7000 : d == 7 ? 9000 : 12000;
            r2f3.observe(us, d, d, d + 1);
            if (i >= 200 && !r2f3.searching()) { at_twelve += r2f3.depth(12, 1, &r2f3_cal) == 12; }
        }
        assert(at_twelve >= 400);
    }
    // R2 Finding 4: shared calibration must measure cold d=0 at least once even
    // when initial acceptance reaches 3 accepts/cycle (12 ms/4 = 3 ms/tok vs 2 ms d=0).
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r2f4_cal;
        int zero_cycles = 0;
        for (int req = 0; req < 4; ++req) {
            common_speculative_dflash_adaptive r2f4;
            for (int i = 0; i < 100; ++i) {
                const int d = r2f4.depth(7, 1, &r2f4_cal);
                const int acc = std::min(d, 3);
                r2f4.observe(d == 0 ? 2000 : 12000, d, acc, acc + 1);
                zero_cycles += !r2f4.searching() && d == 0;
            }
        }
        assert(r2f4_cal.trusted(0));
        assert(zero_cycles >= 300);
    }
    // R3 Finding 3: failed upward recoveries to d=7 must not reset the periodic
    // full-sweep deadline and indefinitely postpone testing ceiling d=12.
    {
        common_speculative_dflash_adaptive::calibration r3f3_cal;
        for (int i = 0; i < 4; ++i) {
            r3f3_cal.record(0, 3000);
            r3f3_cal.record(2, 5000);
            r3f3_cal.record(5, 6000);
            r3f3_cal.record(7, 7600);
            r3f3_cal.record(12, 9600);
        }
        common_speculative_dflash_adaptive r3f3;
        const int horizons[5] = {5, 5, 12, 12, 12};
        int at_twelve = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r3f3.depth(12, 1, &r3f3_cal);
            const int acc = std::min(d, horizons[i % 5]);
            const int us = d == 0 ? 3000 : d == 2 ? 5000 : d == 5 ? 6000 : d == 7 ? 7600 : 9600;
            r3f3.observe(us, d, acc, acc + 1);
            if (i >= 320 && !r3f3.searching()) { at_twelve += r3f3.depth(12, 1, &r3f3_cal) == 12; }
        }
        assert(at_twelve >= 300);
    }
    // R3 Finding 4: high-acceptance early return must still measure cold d=0
    // once when shared hardware calibration and off-ramp are enabled.
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r3f4_cal;
        int zero_cycles = 0;
        for (int req = 0; req < 4; ++req) {
            common_speculative_dflash_adaptive r3f4;
            for (int i = 0; i < 100; ++i) {
                const int d = r3f4.depth(7, 1, &r3f4_cal);
                r3f4.observe(d == 0 ? 1000 : 12000, d, d, d + 1);
                zero_cycles += !r3f4.searching() && d == 0;
            }
        }
        assert(r3f4_cal.trusted(0));
        assert(zero_cycles >= 300);
    }
    // R3 Finding 5: probe timeout with continuously changing shapes (A,A,B,B,C,C)
    // must leave d=7 unpriced (ranking us == 0, not 14900) so it retries cleanly
    // once shapes stabilize and selects d=7 at 9300 us over d=5 at 10000 us.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r3f5_cal;
        common_speculative_dflash_adaptive r3f5;
        assert(r3f5.depth(7, 1, &r3f5_cal) == 7);
        const int64_t tags[6] = {10, 10, 20, 20, 30, 30};
        for (int i = 0; i < 6; ++i) {
            r3f5.observe(14900, 7, 5, 6, tags[i]);
        }
        assert(!r3f5_cal.known(7));
        // Finish remaining initial sweep on stable shape tag 40 (d=5,2,0 at 10000 us).
        for (int i = 0; i < 40 && r3f5.searching(); ++i) {
            const int d = r3f5.depth(7, 1, &r3f5_cal);
            const int acc = std::min(d, 5);
            r3f5.observe(10000, d, acc, acc + 1, /*shape_tag=*/40);
        }
        assert(!r3f5.searching() && r3f5.depth(7, 1, &r3f5_cal) == 5);
        // Verify d=7 was left unpriced (not ranked at 14900 us).
        for (int j = 0; j < r3f5.n_ranked; ++j) {
            if (r3f5.ranking[j].depth == 7) { assert(r3f5.ranking[j].us == 0.0); }
        }
        // Now shapes stabilize on tag 40: d=5 saturates (5/5), triggers upward
        // retry of unpriced d=7, which measures steady 9300 us and wins.
        for (int i = 0; i < 40; ++i) {
            const int d = r3f5.depth(7, 1, &r3f5_cal);
            const int acc = std::min(d, 5);
            r3f5.observe(d == 7 ? 9300 : 10000, d, acc, acc + 1, /*shape_tag=*/40);
        }
        assert(r3f5_cal.trusted(7) && r3f5_cal.costs[7].us <= 9350);
        assert(!r3f5.searching() && r3f5.depth(7, 1, &r3f5_cal) == 7);
    }
    // R4 Finding 1: alternating warm verify widths (DSpark confidence truncation)
    // must not disqualify speculative depths in favor of target-only.
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r4f1_cal;
        common_speculative_dflash_adaptive r4f1;
        int zero_cycles = 0, positive_cycles = 0;
        for (int i = 0; i < 420; ++i) {
            const int d = r4f1.depth(7, 1, &r4f1_cal);
            const int w = d == 0 ? 0 : d == 2 ? (i % 2 ? 2 : 1) : (i % 2 ? 3 : 2);
            r4f1.observe(5000, d, w, w + 1, /*shape_tag=*/w);
            if (i >= 60) {
                zero_cycles += d == 0;
                positive_cycles += d > 0;
            }
        }
        assert(r4f1_cal.trusted(7) || r4f1_cal.trusted(5));
        assert(positive_cycles >= 320 && zero_cycles <= 40);
    }
    // R4 Finding 2: warm request taking the high-acceptance early return must
    // immediately select an already-trusted cheaper target-only baseline after
    // its 4-cycle acceptance check (not burn 8 extra ceiling cycles).
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r4f2_cal;
        for (int i = 0; i < 4; ++i) {
            r4f2_cal.record(7, 12000);
            r4f2_cal.record(0, 1000);
        }
        common_speculative_dflash_adaptive r4f2;
        int ceil_cycles = 0;
        for (int i = 0; i < 30; ++i) {
            const int d = r4f2.depth(7, 1, &r4f2_cal);
            ceil_cycles += d == 7;
            r4f2.observe(d == 0 ? 1000 : 12000, d, d, d + 1);
        }
        assert(ceil_cycles == 4);
        assert(!r4f2.searching() && r4f2.depth(7, 1, &r4f2_cal) == 0);
    }
    // R4 Finding 4: multi-slot (!hardware) ranking must also require local steady
    // samples so setup-only timings (A,A,B,B -> 14900 us) do not price d=7 above
    // steady d=5 (10000 us) when d=7 replays at 9300 us.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive r4f4;
        assert(r4f4.depth(7) == 7);
        r4f4.observe(14900, 7, 3, 4, /*shape_tag=*/1);
        r4f4.observe(14900, 7, 3, 4, /*shape_tag=*/1);
        r4f4.observe(14900, 7, 3, 4, /*shape_tag=*/2);
        r4f4.observe(14900, 7, 3, 4, /*shape_tag=*/2);
        // Must still probe d=7 (0 steady samples so far) to capture steady replay on tag 2.
        assert(r4f4.searching() && r4f4.depth(7) == 7);
        r4f4.observe(9300, 7, 3, 4, /*shape_tag=*/2);
        for (int i = 0; i < 40 && r4f4.searching(); ++i) {
            const int d = r4f4.depth(7);
            const int acc = std::min(d, 3);
            r4f4.observe(d == 7 ? 9300 : 10000, d, acc, acc + 1, /*shape_tag=*/2);
        }
        assert(!r4f4.searching() && r4f4.depth(7) == 7);
    }
    // R5 Finding 1: alternating verify widths colliding in the same host graph
    // slot rebuild on every switch (advancing build_gen every cycle). A recurring
    // rebuild-heavy depth (5/7 emitting 5-6 tok in 5ms) must still beat steady
    // d=2 (3 tok in 5ms) via its local observed total cost without publishing a
    // replay price into shared calibration.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r5f1_cal;
        common_speculative_dflash_adaptive r5f1;
        int64_t build_gen = 0;
        int last_slot_n = -1;
        int wide_cycles = 0;
        for (int i = 0; i < 420; ++i) {
            const int d = r5f1.depth(7, 1, &r5f1_cal);
            const int v = d == 0 ? 0 : d == 2 ? 2 : (i % 2 ? 5 : 4);
            const int n_tok = v + 1;
            // Model 16-slot collision between n_tok=5 and n_tok=6 (both map to same slot).
            if (n_tok == 5 || n_tok == 6) {
                if (last_slot_n != n_tok) {
                    ++build_gen;
                    last_slot_n = n_tok;
                }
            }
            const int64_t tag = (build_gen << 16) | v;
            r5f1.observe(5000, d, v, v + 1, tag);
            if (i >= 60) { wide_cycles += (d == 5 || d == 7); }
        }
        assert(!r5f1_cal.known(7) && !r5f1_cal.known(5));
        assert(wide_cycles >= 300);
    }
    // R5 Finding 2: seeded trusted timing must not dilute CopySpec extra tokens
    // per cycle (7 own + 8 CopySpec = 16 emitted in 16ms = 1.00 ms/tok < 1.05 d=0).
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r5f2_cal;
        for (int i = 0; i < 4; ++i) {
            r5f2_cal.record(7, 16000);
            r5f2_cal.record(0, 1050);
        }
        common_speculative_dflash_adaptive r5f2;
        for (int i = 0; i < 4; ++i) {
            assert(r5f2.depth(7, 1, &r5f2_cal) == 7);
            r5f2.observe(16000, 7, 7, 16);
        }
        assert(!r5f2.searching() && r5f2.depth(7, 1, &r5f2_cal) == 7);
    }
    // R5 Finding 3: warm high-acceptance shortcut must rank all already-priced
    // candidates (d=5 at 6.2/6=1.033 beats d=0 at 1.080 and d=7 at 8/7=1.143)
    // with zero extra probes.
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r5f3_cal;
        for (int i = 0; i < 4; ++i) {
            r5f3_cal.record(0, 1080);
            r5f3_cal.record(2, 4000);
            r5f3_cal.record(5, 6200);
            r5f3_cal.record(7, 8000);
        }
        common_speculative_dflash_adaptive r5f3;
        for (int i = 0; i < 4; ++i) {
            assert(r5f3.depth(7, 1, &r5f3_cal) == 7);
            r5f3.observe(8000, 7, 6, 7);
        }
        assert(!r5f3.searching() && r5f3.depth(7, 1, &r5f3_cal) == 5);
    }
    // R6 Finding 1: a historical shared replay price (5ms) must not override
    // current rebuild-heavy hold costs (20ms/5.5tok = 3.64ms/tok vs 2ms d=0),
    // while preserving the shared 5ms replay price for when replay resumes.
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r6f1_cal;
        for (int i = 0; i < 4; ++i) {
            r6f1_cal.record(0, 2000);
            r6f1_cal.record(2, 10000);
            r6f1_cal.record(5, 12000);
            r6f1_cal.record(7, 5000);
        }
        common_speculative_dflash_adaptive r6f1;
        int64_t build_gen = 0;
        int last_n = -1;
        int zero_cycles = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r6f1.depth(7, 1, &r6f1_cal);
            const int v = d == 0 ? 0 : d == 7 ? (i % 2 ? 5 : 4) : std::min(d, 4);
            if (d == 7 && last_n != v + 1) { ++build_gen; last_n = v + 1; }
            const int us = d == 0 ? 2000 : d == 7 ? 20000 : d == 5 ? 12000 : 10000;
            r6f1.observe(us, d, v, v + 1, (build_gen << 16) | v);
            if (i >= 40) { zero_cycles += d == 0; }
        }
        assert(zero_cycles >= 550);
        assert(r6f1_cal.costs[7].us >= 4900 && r6f1_cal.costs[7].us <= 5100);
    }
    // R6 Finding 2: CopySpec extra yield must update during hold windows so when
    // extensions stop (16 -> 8 emitted in 16ms = 2.00ms/tok vs 1.05ms d=0), the
    // controller switches to d=0 instead of staying frozen at 16 emitted.
    if (offramp) {
        common_speculative_dflash_adaptive::calibration r6f2_cal;
        for (int i = 0; i < 4; ++i) {
            r6f2_cal.record(7, 16000);
            r6f2_cal.record(0, 1050);
        }
        common_speculative_dflash_adaptive r6f2;
        int zero_cycles = 0;
        for (int i = 0; i < 104; ++i) {
            const int d = r6f2.depth(7, 1, &r6f2_cal);
            const int emitted = d == 0 ? 1 : (i < 4 ? 16 : 8);
            r6f2.observe(d == 0 ? 1050 : 16000, d, d, emitted);
            if (i >= 24) { zero_cycles += d == 0; }
        }
        assert(zero_cycles >= 60);
    }
    // R6 Finding 3: depth pruning and recovery must allow CopySpec extensions up
    // to ceiling+1 so d=5 (12ms / 13 tok = 0.92ms/tok with 7 extension tokens)
    // is discovered and beats d=2 (5ms / 3 tok = 1.67ms/tok).
    {
        common_speculative_dflash_adaptive::calibration r6f3_cal;
        for (int i = 0; i < 4; ++i) {
            r6f3_cal.record(0, 5000);
            r6f3_cal.record(2, 5000);
            r6f3_cal.record(5, 12000);
            r6f3_cal.record(7, 18000);
            r6f3_cal.record(12, 35000);
        }
        common_speculative_dflash_adaptive r6f3;
        int at_five = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r6f3.depth(12, 1, &r6f3_cal);
            const int acc = d == 0 ? 0 : d == 2 ? 2 : d == 5 ? 5 : 2;
            const int emitted = d == 5 ? 13 : acc + 1;
            const int us = d == 0 ? 5000 : d == 2 ? 5000 : d == 5 ? 12000 : d == 7 ? 18000 : 35000;
            r6f3.observe(us, d, acc, emitted);
            at_five += d == 5;
        }
        assert(at_five >= 500);
    }
    // R6 Finding 4: recovery must use the active depth's effective local total
    // cost (6ms for alternating d=5) rather than treating it as unknown and
    // wasting probes on an expensive trusted d=7 (40ms).
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r6f4_cal;
        for (int i = 0; i < 4; ++i) {
            r6f4_cal.record(0, 10000);
            r6f4_cal.record(2, 10000);
            r6f4_cal.record(7, 40000);
        }
        common_speculative_dflash_adaptive r6f4;
        int64_t build_gen = 0;
        int last_n = -1;
        int late_seven = 0;
        for (int i = 0; i < 240; ++i) {
            const int d = r6f4.depth(7, 1, &r6f4_cal);
            const int v = d == 0 ? 0 : d == 2 ? 2 : (i % 2 ? 5 : 4);
            if (d == 5 && last_n != v + 1) { ++build_gen; last_n = v + 1; }
            const int us = d == 7 ? 40000 : d == 5 ? 6000 : 10000;
            r6f4.observe(us, d, v, v + 1, (build_gen << 16) | v);
            if (i >= 30) { late_seven += d == 7; }
        }
        assert(late_seven == 0);
    }
    // R7 Finding 1: recurring mixed windows (2 setup 20ms + 2 replay 5ms per 4
    // cycles -> 12.5ms / 5.5tok = 2.27ms/tok vs 2.00ms d=0) must override the
    // shared 5ms replay price locally without overwriting hardware->costs[7].
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r7f1_cal;
        for (int i = 0; i < 4; ++i) {
            r7f1_cal.record(0, 2000);
            r7f1_cal.record(2, 10000);
            r7f1_cal.record(5, 12000);
            r7f1_cal.record(7, 5000);
        }
        common_speculative_dflash_adaptive r7f1;
        int64_t build_gen = 0;
        int last_n = -1;
        int zero_cycles = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r7f1.depth(7, 1, &r7f1_cal);
            const int v = d == 0 ? 0 : d == 7 ? ((i / 4) % 2 ? 5 : 4) : std::min(d, 4);
            bool setup = false;
            if (d == 7) {
                if (last_n != v + 1) { ++build_gen; last_n = v + 1; setup = true; }
                else if (i % 4 == 1) { setup = true; } // capture cycle 2 of group
            }
            const int us = d == 0 ? 2000 : d == 7 ? (setup ? 20000 : 5000) : d == 5 ? 12000 : 10000;
            r7f1.observe(us, d, v, v + 1, (build_gen << 16) | v);
            if (i >= 40) { zero_cycles += d == 0; }
        }
        assert(zero_cycles >= 500);
        assert(r7f1_cal.costs[7].us >= 4900 && r7f1_cal.costs[7].us <= 5100);
    }
    // R7 Finding 2: verification budget (15) larger than model ceiling (7) must
    // allow CopySpec-extended d=5 (16ms / 16 tok = 1.00ms/tok) to beat d=2 (5/3).
    {
        common_speculative_dflash_adaptive::calibration r7f2_cal;
        for (int i = 0; i < 4; ++i) {
            r7f2_cal.record(0, 5000);
            r7f2_cal.record(2, 5000);
            r7f2_cal.record(5, 16000);
            r7f2_cal.record(7, 30000);
        }
        common_speculative_dflash_adaptive r7f2;
        int at_five = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r7f2.depth(7, 1, &r7f2_cal, /*max_verify=*/15);
            const int acc = d == 0 ? 0 : d == 2 ? 2 : d == 5 ? 5 : 2;
            const int emitted = d == 5 ? 16 : acc + 1;
            const int us = d == 0 ? 5000 : d == 2 ? 5000 : d == 5 ? 16000 : 30000;
            r7f2.observe(us, d, acc, emitted);
            at_five += d == 5;
        }
        assert(at_five >= 500);
    }
    // R7 Finding 3: recovery target rotation must keep alternating across
    // passing targets (7, 12, 7, 12, ...) even after failed_recoveries hits 2.
    {
        common_speculative_dflash_adaptive::calibration r7f3_cal;
        for (int i = 0; i < 4; ++i) {
            r7f3_cal.record(0, 5000);
            r7f3_cal.record(2, 3000);
            r7f3_cal.record(5, 15000);
            r7f3_cal.record(7, 9000);
            r7f3_cal.record(12, 12000);
        }
        common_speculative_dflash_adaptive r7f3;
        int at_twelve_early = 0;
        for (int i = 0; i < 240; ++i) {
            const int d = r7f3.depth(12, 1, &r7f3_cal, /*max_verify=*/0);
            const int acc = i < 70 ? std::min(d, 2) : d;
            const int us = d == 0 ? 5000 : d == 2 ? 3000 : d == 5 ? 15000 : d == 7 ? 9000 : 12000;
            r7f3.observe(us, d, acc, acc + 1);
            if (i >= 150 && i < 240) { at_twelve_early += d == 12; }
        }
        // Must recover to d=12 via rotation BEFORE the 256-cycle periodic sweep!
        assert(at_twelve_early >= 30);
    }
    // R8 Finding 2: a challenger whose recent rebuild cost (20ms) is much worse
    // than its historical replay price (5ms) must not be repeatedly retried during
    // upward recovery against d=5 (6ms) before the periodic full sweep.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r8f2_cal;
        for (int i = 0; i < 4; ++i) {
            r8f2_cal.record(0, 9000);
            r8f2_cal.record(2, 10000);
            r8f2_cal.record(5, 6000);
            r8f2_cal.record(7, 5000);
        }
        common_speculative_dflash_adaptive r8f2;
        int64_t build_gen = 0;
        int seven_cycles = 0;
        for (int i = 0; i < 256; ++i) {
            const int d = r8f2.depth(7, 1, &r8f2_cal, /*max_verify=*/0);
            if (d == 7) { ++build_gen; ++seven_cycles; }
            const int acc = std::min(d, 5);
            const int us = d == 7 ? 20000 : d == 5 ? 6000 : d == 2 ? 10000 : 9000;
            r8f2.observe(us, d, acc, acc + 1, (build_gen << 16) | acc);
        }
        // Only the 4 initial probe cycles should run at d=7 before the 256-cycle sweep!
        assert(seven_cycles <= 8);
    }
    // R8 Finding 3: multi-slot (!hardware) controllers must learn the local
    // steady replay price (20ms) when a previously raw-only depth (4.5ms) stabilizes,
    // and switch to cheaper d=0 (2ms/tok vs 20/3 = 6.67ms/tok).
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive r8f3;
        int zero_cycles = 0;
        for (int i = 0; i < 220; ++i) {
            const int d = r8f3.depth(7);
            const bool cold_phase = d == 7 && i < 6;
            const int64_t tag = cold_phase ? (i + 1) : 100;
            const int acc = d == 0 ? 0 : std::min(d, 2);
            const int us = d == 0 ? 2000 : cold_phase ? 4500 : 20000;
            r8f3.observe(us, d, acc, acc + 1, tag);
            if (i >= 40) { zero_cycles += d == 0; }
        }
        assert(zero_cycles >= 140);
    }
    // R8 Finding 4: regularly spaced rebuilds every 16 cycles (2 setup 20ms +
    // 14 replay 5ms -> 1.253ms/tok vs 1.10ms/tok d=0) must accumulate across
    // alternating mixed/pure windows and switch to d=0 while keeping 5ms replay.
    if (offramp && !common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration r8f4_cal;
        for (int i = 0; i < 4; ++i) {
            r8f4_cal.record(0, 1100);
            r8f4_cal.record(2, 10000);
            r8f4_cal.record(5, 10000);
            r8f4_cal.record(7, 5000);
        }
        common_speculative_dflash_adaptive r8f4;
        int64_t build_gen = 0;
        int seven_i = 0;
        int zero_cycles = 0;
        for (int i = 0; i < 700; ++i) {
            const int d = r8f4.depth(7, 1, &r8f4_cal, /*max_verify=*/0);
            bool setup = false;
            int v = d == 0 ? 0 : std::min(d, 4);
            if (d == 7) {
                const int phase = seven_i % 16;
                v = ((seven_i / 16) % 2) ? 5 : 4;
                if (phase == 0) { ++build_gen; setup = true; }
                else if (phase == 1) { setup = true; }
                ++seven_i;
            }
            const int us = d == 0 ? 1100 : d == 7 ? (setup ? 20000 : 5000) : 10000;
            r8f4.observe(us, d, v, v + 1, (build_gen << 16) | v);
            if (i >= 80) { zero_cycles += d == 0; }
        }
        assert(zero_cycles >= 450);
        assert(r8f4_cal.costs[7].us >= 4900 && r8f4_cal.costs[7].us <= 5100);
    }
    // Steep MoE d=5/d=2 slope (>1.25x) must include d=3 (b=4) as a landmark,
    // pick d=3 when it beats d=2 and d=5, and not jump from shallow d=2/d=3
    // over a >1.18x T>8 cliff to d=12 under moderate saturation (<75%).
    {
        common_speculative_dflash_adaptive::calibration moe_cal;
        for (int i = 0; i < 4; ++i) {
            moe_cal.record(0, 7400);
            moe_cal.record(2, 10600);
            moe_cal.record(5, 14650);
            moe_cal.record(7, 17150);
            moe_cal.record(12, 21050); // 1.227x over d=7 (>1.18x cliff)
        }
        // Request 1 calibrates d=3 once and picks d=3 (11750/3.2 = 3672 < d=2 10600/2.6 = 4077, d=5 14650/3.5 = 4186).
        common_speculative_dflash_adaptive moe;
        int at_three = 0, at_twelve = 0;
        for (int i = 0; i < 120; ++i) {
            const int d = moe.depth(12, 1, &moe_cal, /*max_verify=*/0);
            if (d == 12) { ++at_twelve; }
            const int acc = d == 0 ? 0 : std::min(d, i % 2 ? 3 : 1); // 50% sat at d=3 (<75%)
            const int us = d == 12 ? 21050 : d == 7 ? 17150 : d == 5 ? 14650 : d == 3 ? 11750 : d == 2 ? 10600 : 7400;
            moe.observe(us, d, acc, acc + 1);
            if (!moe.searching() && d == 3) { ++at_three; }
        }
        assert(moe_cal.trusted(3));
        assert(at_three >= 80);
        assert(at_twelve == 0);
    }
    // Per-depth mixed_windows: one-time depth entry (2 visits) + one KV-bucket
    // rebuild (2 visits) on a steady depth must not falsely poison it with use_raw.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration entry_cal;
        for (int i = 0; i < 4; ++i) {
            entry_cal.record(0, 7400);
            entry_cal.record(2, 10600);
            entry_cal.record(3, 12800);
            entry_cal.record(5, 14650);
            entry_cal.record(7, 17150);
        }
        common_speculative_dflash_adaptive steady_sw;
        int64_t tag = 100;
        // 4 warm-start cycles at d=7 (2 entry visits + 2 steady), then switches to d=5.
        for (int i = 0; i < 4; ++i) {
            assert(steady_sw.depth(7, 1, &entry_cal) == 7);
            steady_sw.observe(i < 2 ? 20000 : 17150, 7, 4, 5, (tag << 16) | 7);
        }
        assert(!steady_sw.searching() && steady_sw.depth(7, 1, &entry_cal) == 5);
        // Window 1 at d=5: 2 one-time entry visits + 6 steady.
        // Window 2 at d=5: 1 KV-bucket boundary (2 visits) + 6 steady.
        int stayed_five = 0;
        for (int i = 0; i < 24; ++i) {
            if (i == 8) { ++tag; } // one-time KV bucket growth
            const int d = steady_sw.depth(7, 1, &entry_cal);
            const bool setup = (i < 2) || (i >= 8 && i < 10);
            steady_sw.observe(setup ? 22000 : 14650, d, std::min(d, 4), std::min(d, 4) + 1, (tag << 16) | d);
            stayed_five += d == 5;
        }
        assert(stayed_five == 24);
    }
    // Ceiling=6 must still retain its d=4 midpoint alongside d=3 so a workload
    // with 4 accepted tokens and a cost step at d=5 can select d=4.
    {
        common_speculative_dflash_adaptive ceil6;
        for (int i = 0; i < 120; ++i) {
            const int d = ceil6.depth(6, 1);
            const int acc = d > 0 ? std::min(d, 4) : 0;
            const int us = d == 4 ? 6000 : d >= 5 ? 12000 : 8000;
            ceil6.observe(us, d, acc, acc + 1);
        }
        assert(!ceil6.searching() && ceil6.depth(6, 1) == 4);
    }
    // Cold sweep re-entry: a depth probed during the cold sweep (7->5->2->0->5)
    // pays 2 setup visits on re-entry into hold mode; one subsequent KV-bucket
    // change must NOT trigger use_raw and kick it off d=5 to slower d=7.
    if (!common_speculative_dflash_adaptive::cost_min()) {
        common_speculative_dflash_adaptive::calibration cold_re_cal;
        common_speculative_dflash_adaptive cold_re;
        int64_t tag = 10;
        int last_d = -1;
        cold_re.depth(7, 1, &cold_re_cal);
        for (int i = 0; i < 40 && cold_re.searching(); ++i) {
            const int d = cold_re.depth(7, 1, &cold_re_cal);
            if (d != last_d) { ++tag; last_d = d; }
            const int acc = d == 0 ? 0 : std::min(d, 4);
            const int us = d == 7 ? 17150 : d == 5 ? 14650 : d == 2 ? 12000 : 7400;
            cold_re.observe(us, d, acc, acc + 1, (tag << 16) | d);
        }
        assert(!cold_re.searching() && cold_re.depth(7, 1, &cold_re_cal) == 5);
        ++tag; // re-entry into d=5 after probing d=2 and d=0
        int stayed_five = 0;
        for (int i = 0; i < 24; ++i) {
            if (i == 8) { ++tag; } // one-time KV bucket growth
            const int d = cold_re.depth(7, 1, &cold_re_cal);
            const bool setup = (i < 2) || (i >= 8 && i < 10);
            cold_re.observe(setup ? 22000 : 14650, d, std::min(d, 4), std::min(d, 4) + 1, (tag << 16) | d);
            stayed_five += d == 5;
        }
        assert(stayed_five == 24);
    }
    // Configured floor=3 with ceiling>=7 and empty calibration must still
    // include and calibrate d=3 (not require d=2 below floor).
    {
        common_speculative_dflash_adaptive::calibration fl3_cal;
        common_speculative_dflash_adaptive fl3;
        for (int i = 0; i < 60; ++i) {
            const int d = fl3.depth(7, 3, &fl3_cal);
            const int acc = d == 0 ? 0 : std::min(d, 3);
            const int us = d == 7 ? 18000 : d == 5 ? 15000 : d == 3 ? 9000 : 7400;
            fl3.observe(us, d, acc, acc + 1);
        }
        assert(fl3_cal.trusted(3));
        assert(!fl3.searching() && fl3.depth(7, 3, &fl3_cal) == 3);
    }
    std::puts("DFlash2 adaptive policy tests passed");
}
