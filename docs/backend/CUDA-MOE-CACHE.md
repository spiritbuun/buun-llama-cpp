# CUDA MoE expert cache

> **Credit.** MoE expert cache by leloch (github.com/leloch/llama.cpp, branch
> `moe-cache-v2-pr`; RFC ggml-org/llama.cpp#24528); soft-mode partial-eviction fit by
> giveen (TheTom/llama-cpp-turboquant#284). MIT. Ported into this fork with the original
> commit series and authorship preserved; the Metal/Vulkan v1 backends from that PR were
> not ported (CUDA/ROCm fork).

The CUDA MoE expert cache speeds up decode when routed expert weights live in host memory. It
keeps a dynamic, demand-driven working set of experts in VRAM. No per-model hot list is shipped:
residency is learned at run time (optionally warm-started from a per-model heat profile), so any
new MoE model works without preparation.

The cache started as a CPU-side split, where hits run on CUDA and misses run on the CPU. It has
since grown a device-routed path, which is now the default for pinned or RAM-tiered experts at
decode batch sizes. On the routed path the whole `MUL_MAT_ID` runs on the GPU and misses cross
PCIe in the same launch. Both paths are described below. Unsupported nodes, unavailable capacity,
contention and cache failures fall back to stock execution.

Source map (all under `ggml/src/ggml-cuda/` unless noted):

| File | Role |
| --- | --- |
| `moe-cache.cu` / `.cuh` | sessions, budgets, pools, residency policy, fill worker, route tables, CPU-side dispatch |
| `moe-tier.cu` / `.cuh` | RAM tier: pinned host arenas in front of file-mapped expert banks (Linux + CUDA) |
| `ggml/src/ggml-moe-store.cpp` | expert store: direct-I/O readers that fill the RAM tier, cgroup-aware host room |
| `moe-zc-share.cu` | page-cache registration so fills are direct DMA (`REGISTER_FILL`); split copies at registration edges |
| `moe-cpu-share.cu`, `moe-weighted-reduction.cu` | host computes a share of a routed layer's misses |
| `exl3.cu` | EXL3 routed launch: tier resolve, stage plan, stage copy, grouped gemv |
| `ggml-cuda.cu` | registration, routed `MUL_MAT_ID` call sites, trim on allocation pressure |
| `ggml/src/ggml-backend.cpp`, `ggml-backend-meta.cpp` | scheduler session binding, route claim, tensor-split expert ranges |
| `common/fit.cpp` | cache-aware placement, load-mode choice, `-ub auto` |

## Storage hierarchy

One routed expert can live at up to three levels:

1. **Host weights.** These are either pinned (`--load-mode none`, or chosen by fit for EXL3 when
   the experts fit in RAM) or file-mapped. A pinned bank is device-readable, so a routed kernel
   can read it directly. A mapped bank is not.
2. **RAM tier** (mapped banks only). This is a per-device pinned arena of recently routed experts,
   filled from the file with direct I/O, bypassing the page cache. See [RAM tier](#ram-tier).
3. **VRAM cache slot.** This is a fixed-size slot in a per-shape pool on one device.

A route table per bank and device holds, for each expert, its VRAM slot address when resident.
Otherwise it holds the host or RAM-tier address, or null for a tiered expert not in RAM. Kernels
read the table on the GPU, so residency changes never require re-planning the graph.

## Execution paths

### Device-routed (default for pinned or tiered experts at decode sizes)

The scheduler asks the cache whether a node is routable (`ggml_backend_sched_moe_routed`), and a
routable node is claimed by the device that already holds the layer's activations. The decision
depends on op shape and session only, never on current residency. The node routes when all of
these hold:

- `GGML_CUDA_MOE_ROUTE` is on (the default).
- The source is pinned, or file-mapped with the RAM tier enabled.
- The session is not expert-parallel across two or more devices.
- The op is decode-sized: at most 512 routed pairs, and within the type's MMVQ batch cap. EXL3
  additionally needs `pairs <= n_expert` or a windowed op.

Larger batches (prompt processing) take the CPU-side path or the prefill paths described below.

Per layer, everything runs on the backend stream with no host sync:

1. The router computes top-k on the GPU.
2. Tiered routes only: `ggml_moe_tier_resolve` points null table entries at RAM-tier copies,
   blocking in-kernel on a store read if the expert is only on disk.
3. **Stage** (`moe-stage.cu`, shared by the EXL3 and MMVQ launches): `moe_stage_plan` finds the
   distinct selected experts that are still in host memory, and `moe_stage_copy` streams up to
   `GGML_CUDA_MOE_STAGE` (default 16) of them into VRAM before the gemv. A streaming copy runs
   near link rate, while zero-copy reads through the IOMMU fall to about 4 GB/s. The copy goes to
   a **landing slot** if one is offered, in which case the copy itself becomes the cache fill
   (see below). Otherwise it goes to per-launch scratch and is discarded. Experts the CPU share
   takes are neither copied nor read by the gemv. One copy stages every matrix of a launch. An
   MMVQ up/gate launch also stages its layer's untiered down matrix, into a persistent per-device
   buffer that the down launch takes (same ids, no table repoint in between), so a layer pays one
   copy ramp rather than two.
4. A grouped or fused gemv runs, and the output stays on the device.

**A routed miss therefore always pays a PCIe transfer of the whole expert in the current token**,
or host compute through the CPU share. Admission only decides whether a *later* token hits.

The kernels log routed ids into a mapped 512-entry log. Residency bookkeeping (probe counts,
admission, LRU touch) runs on the host *after* launch, in the drain at the outermost session leave,
while the evaluation is still in flight. Table repoints are batched into one kernel on a route
stream and applied at the next session enter.

### CPU-side split (the original model)

This path is used for expert-parallel sessions, `--no-host`, `GGML_CUDA_MOE_ROUTE=0`, mmapped
GGUF banks without the tier, and batches above the routed limits up to the CPU-side limit (10
tokens, 64 rows). `moe_cache_plan` pins hits and leaves misses in the CPU work set. The hits run
on a per-device compute stream and are collected back, either synchronously or deferred by event
(async, zero-copy or device scatter outputs). An exact gate/up/SwiGLU subgraph, including
DeepSeek's per-input clamps, can fuse rows resident in both weights; EXL3 does not fuse on this
path. On this path a miss is never transferred for the current matvec. It stays on the CPU, and
the fill happens in the background.

When every routed row is resident, a bounded amount of work can stay on the CPU while CUDA computes
the rest (`--moe-cache-cpu-overlap`, below). EXL3 keeps resident rows on the GPU.

### Prompt processing

Nodes above the decode limits do not drive admission. Instead:

- `prefill_copy` handles nodes whose ids exceed 16 tokens.
- Weight prefetch handles batches of 2048 tokens or more. It streams whole expert tensors into a
  compute buffer, gathering resident experts from the slab and copying the rest from host, with 4
  lookaheads per device and a 1 GiB per-tensor cap (`GGML_CUDA_MOE_PREFETCH_MAX_MIB`).
- The RAM-tier prefill ring serves tiered banks.

For EXL3, prompts of at most 48 × n_gpu tokens are split into ubatches of the cache's max batch,
so short prompts take the routed decode path.

## Lifecycle

1. **Session create** (one per scheduler). No VRAM is touched yet. The session:
   - reads the configuration;
   - registers each physical device as a budget participant, coordinated process-wide across
     target, draft, MTP and server schedulers;
   - loads the heat profile;
   - resolves the policy defaults (below).
2. **Census.** The CPU-side path records tensor shapes on visits. The routed path records them at
   `supports_op` time, so the warmup and prompt graphs census every layer. Warmup is census only
   and never builds pools.
3. **Pool build.** This happens at the first non-warmup evaluation (eager build at session enter).
   - The visit rule from the CPU-side path still applies.
   - The device budget is claimed once:
     (free − largest participant reserve − outstanding claims) / remaining participants.
   - Each shape gets a 64-slot floor plus a share weighted by expert size × tensor count, and
     never more slots than the census entry count.
   - On VMM builds, slabs are mapped in 64 MiB chunks. A partial pool also *borrows* the
     scheduler's compute buffer as extra slots (`borrowed=` in the pool log), reclaimed when
     compute needs it.
4. **Warm start.** For pinned or registered sources, every free slot is queued for a seed fill
   immediately. Order is profile heat descending when a profile exists, otherwise an even spread.
   The log line is `warm start: seeding N slots`.
   - The worker tops up 16 seeds whenever its queue is empty. Seeds use free slots only, never
     evict, and land at the LRU head so they are the first victims.
   - Mapped sources get no bulk seed. They get at most 8 profile seeds per tensor plus
     `MADV_WILLNEED` on the 32 hottest experts, then demand fill and landing slots.
5. **Steady state.** Demand admission and eviction (below), landing commits each evaluation, and
   periodic statistics (`GGML_CUDA_MOE_CACHE_STATS=N`).
6. **Teardown.** Admission stops, queued work is cancelled, workers are joined, and storage is
   freed. The heat profile is merged (prior halved, current counts added) and replaced atomically.

## Residency policy

The policy is the same for both paths: one host-side lookup per routed probe
(`moe_cache_lookup_or_queue_locked`).

- **Counts.** Every probe increments a saturating count: `slot.freq` for residents,
  `demand_count[key]` for non-residents. The count moves with the expert on admit and evict.
- **Default on Linux CUDA: LRU with immediate admission.** This applies unless the LFU, admit or
  throttle knob is set explicitly. Admit and readmit are both 1, there is no frequency contest, and
  `REGISTER_FILL` is on.
  - The reasoning: a fill sourced from registered memory is a direct DMA, cheap enough that
    immediate admission measured better than the hot-set policy on DeepSeek V4 GGUF.
  - The landing gate still uses these counts; worker fills do not run an LFU contest.
- **LFU hot-set policy.** This applies on HIP or non-Linux, when any of the three knobs is
  explicit, or as a fallback when mmap-backed routed experts exceed host room (then with margin 4).
  - Counts age by halving every `LFU_WINDOW` × pool-slot probes and are capped at `LFU_CAP`.
  - A full pool admits only when `freq > LFU_MARGIN × victim.freq`.
  - The first admission waits for `ADMIT_AFTER` misses (1 for a pool that covers every entry).
- **Expert-parallel sessions** use 16 inserts per node and a replace threshold of 40, unless the
  LRU default overrides the threshold.
- **Victim choice** samples evictable slots in LRU order and takes the least frequently used
  of the sample. The walk starts at the least-recently-used end and skips
  three kinds of slot:
  - slots with readers;
  - routed slots while a graph is capturing;
  - with `GGML_CUDA_MOE_EVICT_RAM=1` (default), tiered experts that have no RAM-tier copy, so a
    victim never has to come back from disk.
  A hit moves its slot to the LRU tail.
- **Gates on enqueue:** inserts per node (8, or 16 with expert parallel), and a queue limit per
  device of 128 jobs and 512 MiB. Slot sources are tried in order: free list, cooled list
  (`COOL`, default 0), eviction.
- **Eviction drops the VRAM copy.** The table entry reverts to the host or RAM-tier address
  (null for a tiered expert not in RAM). The RAM tier is a separate cache with its own CLOCK
  eviction. When too many VRAM slots lack a RAM copy, tier save can copy cold candidates to RAM
  before eviction so they need not be fetched from disk again.

### Fill worker

- There is one worker thread and one lowest-priority non-blocking stream per device.
- A batch is up to `FILL_BATCH` (16) jobs whose wait events have fired, with one stream sync per
  batch.
- A job's source is the RAM-tier copy when one exists, otherwise the host bytes.
- With `REGISTER_FILL`, the page-aligned source range is registered in place
  (`cudaHostRegister`, ReadOnly), so the copy is direct DMA from the page cache. The locked-RAM
  budget is `GGML_MOE_ZC_SHARE_GB`, default max(64 GiB, RAM/2).
- Fills run in parallel across devices when there are two or more cc ≥ 8.0 devices, otherwise
  serially.
- On completion the slot becomes valid at the LRU tail (head for a seed) and a table repoint is
  queued. A failed fill trims the device.

### Landing slots (routed, tiered)

- A tiered pool starts with 8 landing slots and adjusts up to 64 with demand. The default is
  zero without a tiered route. `GGML_CUDA_MOE_LAND` sets a fixed reserve (0–256).
- The routed stage copy writes a missed expert straight into an offered slot, so the
  current-token transfer *is* the fill.
- At the next session enter, landed experts become residents at the LRU tail with count 1.
- A miss lands when its next demand count beats the victim floor, or a peer projection of the
  same expert passes its floor. Landing bypasses the fill queue, not the admission decision.

## RAM tier

Linux + CUDA only.

- **When it is on.** For file-mapped banks, the RAM tier is a per-device pinned arena between the
  file and VRAM. It is on when `GGML_CUDA_MOE_TIER` is set, or when fit enables it. Fit enables
  it for EXL3 experts that do not fit in host RAM, and for offloaded experts under `-sm tensor`.
- **Filling.** A GPU resolve kernel posts the routed ids it cannot find to a mapped mailbox and
  spin-waits. A host thread assigns arena slots and queues direct-I/O reads in 1 MiB pieces
  (`TIER_READERS`, default 16), with priority demand < prefill < hint.
- **Eviction** is CLOCK and prefers experts already resident in VRAM.
- **Sizing.**
  - Headroom is host room minus `GGML_CUDA_MOE_TIER_MARGIN_MB` (10240 MiB). Host room is the
    tightest cgroup v2 limit less used memory, capped by MemAvailable.
  - The per-device budget is min(headroom, pool / devices).
  - The first chunk is pinned synchronously; a grower thread then pins 1 GiB chunks while
    headroom allows.
- **Hints (default on).**
  - `TIER_HINT` runs layer N+1's router on layer N's input during single-token decode.
  - `TIER_SIBLINGS` resolves the layer's other matrices together.
  - `TIER_PREFILL` serves prompt-sized launches through a pinned ring (`TIER_RING_MB`, default
    1024).

## Host share of routed misses

- For a fused up·GLU(gate)·down layer (SWIGLU or SWIGLU_CLAMP, at most 8 tokens, at most 64
  pairs, CPU type traits with nrows == 1), host workers compute some missing experts' whole FFN.
  A weighted-reduction kernel merges their rows on the GPU.
- The GPU's fraction of misses starts at 0.4 and is auto-balanced from EMAs of host ns/byte vs
  bus ns/byte, probing the starved side every 64th launch. The host takes the experts with the
  most bytes left on the bus.
- Setting `GGML_CUDA_MOE_CPU_SHARE` pins the fraction; a value of 1 or more disables the share.
- The misses the GPU keeps are staged by the launch's stage copy, whose measured speed is the
  bus ns/byte the balance uses.
- EXL3 layers use the same doorbell, measured bus rate and merge. The share defaults on with one
  routing device and off with two or more. The host only takes experts with all three matrices in RAM.

## Multi-GPU

- **Expert parallel** (CPU-side, non-EXL3).
  - Enabled automatically with four or more devices. It is disabled for mixed-precision banks,
    host EXL3 experts and asymmetric up/gate types.
  - Each (expert, layer) is hashed to an owner device, weighted by each device's budget plus lent
    bytes.
  - A row runs on the GPU only if up, gate and down all hit.
  - It disables single-device routing.
- **Tensor split** (`-sm tensor`, `GGML_CUDA_MOE_ROUTE_META`, default on).
  - Offloaded experts stay file-mapped behind the RAM tier, and fit turns expert parallel off for
    the session, since it would claim the pools the route needs. An explicit
    `--moe-cache-expert-parallel N` keeps the fanout instead, and with the route off (either
    `GGML_CUDA_MOE_ROUTE` or `GGML_CUDA_MOE_ROUTE_META` set to 0) misses run on the CPU.
  - Each device owns a contiguous range of the expert axis and runs a windowed `MUL_MAT_ID` over
    it, with its own cache pools and RAM tier.
  - Ranges are even by default, with the remainder going to the first devices.
  - With a GPU drafter, the server weights ranges by each device's free memory after the drafter.
- **Budget coordination.** Each physical device's budget is shared by every session in the
  process, with per-session reservations. A device that a capped session does not fill can be
  claimed by its peers.

## Configuration

| Flag | Default | Meaning |
| --- | --- | --- |
| `--moe-cache auto\|soft\|off\|N` | `auto` | `auto` lets cache-aware fit choose placement and capacity. `soft` keeps stock placement and spills experts only as needed. `N` caps cache slabs and scratch at N MiB per device. `on` is a deprecated alias of `auto --no-repack`. |
| `--moe-cache-profile` / `--no-moe-cache-profile` | on | Load and save the per-model heat profile in the llama.cpp cache directory |
| `--moe-cache-expert-parallel auto\|N` | auto | Expert-parallel fanout; `auto` = all devices at 4 or more GPUs |
| `--moe-cache-cpu-overlap auto\|N` | provider | CPU rows kept when every row is resident (CPU-side path); EXL3 keeps them on GPU |
| `-ub N\|auto` | auto | Ubatch from streamed bytes (see fit) |
| `--load-mode` | auto | Fit picks `none` (pinned) for EXL3 experts that fit RAM |
| `--numa` | auto | `experts` when usable CPUs span several nodes |
| `-sm` | auto | Tensor split when fit places the whole model on several GPUs or coverage is at least 95% |

`LLAMA_ARG_MOE_CACHE` and friends are the environment equivalents. An explicit `--moe-cache` also
controls the loader's repacking. `llama-bench` takes `--moe-cache auto|soft|off|0|MiB` per arm, and
rejects repacking with a fixed budget.

### Cache-aware fit

- Fit inventories exact expert shapes, model, context and compute memory with a no-allocation
  load.
- It keeps stock placement when the whole model fits, or when no experts spill.
- Otherwise it keeps canonical expert weights in host memory and picks a dense placement:
  - *spread* (proportional to free memory) when experts route on more than one device;
  - *main-device*;
  - *packed* as a fallback.
- Per-device cache capacity is (free − margin − used) − reserve. The automatic reserve is 3% of
  VRAM in 128 MiB steps, clamped to 512–3072 MiB and at most a quarter of VRAM (640 MiB on a
  24 GiB card). `GGML_CUDA_MOE_CACHE_RESERVE_MB` overrides it.
- A device counts only if it holds scratch plus the larger of the complete pool set and the 1 GiB
  slab floor.
- Draft and MTP sidecars are charged before the cache is priced. An embedded MTP context gets its
  own one-device session.
- Explicit `--cpu-moe`, `--n-cpu-moe`, tensor overrides, `-ngl` and `-ts` remain authoritative.
- `-ub auto`:
  - With nothing streamed it targets 256 × n_expert / n_expert_used for MoE models.
  - Otherwise it picks the knee from the streamed bytes / H2D rate.
  - It then halves until the compute buffer fits 0.6 of the VRAM share (the cache lends its slab
    to compute) and a quarter of host memory.
  - Fit is rerun at the chosen ubatch, and the ubatch is halved again while it would lose context,
    placement or cache coverage.
- The compute buffer may trim the cache at run time. Whole 64 MiB chunks are unmapped from the top
  of the pools first, keeping 4 chunks of free floor. The device is disabled only if that is not
  enough.

### Eligibility

- The weight is a host buffer, 3-D, with a name containing `_exps` or `_chexps`, in a type the
  cache matvec supports.
- One expert meets the size floor: 256 KiB on SM75, 512 KiB on Ampere and newer or HIP, 1 MiB on
  older devices. EXL3 uses 128 KiB and Q2_0 halves the floor.
- The device can hold 64 slots of the shape (aggregated across same-shape tensors).
- In `auto`, at least one device has 1 GiB of slab capacity after scratch.
- If any routed expert shape is uncacheable, fit reports cache placement as infeasible.

## Measured validation

The measurements below predate the device-routed path and the RAM tier unless stated; they
record the CPU-side model on GGUF banks.

### DeepSeek V4 Flash and MXFP4

The DeepSeek V4 Flash GGUF uses the conventional `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` tensors. These names contain `_exps`, and CPU-resident canonical weights reach the regular `MUL_MAT_ID` path, so the MXFP4 experts are compatible with the cache. For this model, the gate and up projections have `(n_in, n_out) = (4096, 2048)` and the down projection has `(n_in, n_out) = (2048, 4096)`. Each projection occupies 4,456,448 bytes per expert.

Automatic mode accepts up to ten tokens per node. This covers the current DSpark target-verification batch, whose tested node shape is six tokens selecting six experts each. Prompt nodes above ten tokens bypass the cache and do not drive admission. The model-free cache test compares the 6 x 6 hit path with the stock CPU result.

The server understands the target/draft dependency and is the supported DSpark entry point. With automatic fit, draft-device selection, and cache policy, a four-GPU launch is:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 ./build/bin/llama-server \
    -m /path/to/DeepSeek-V4-Flash-0731.gguf \
    -md /path/to/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf \
    --spec-type draft-dspark --spec-draft-n-max 5 \
    --fit on --moe-cache auto \
    -t 24 -tb 48 -fa on -c 8192 -np 1 \
    -ctk q8_0 -ctv q8_0
```

When no draft device is explicit, the server places the DSpark sidecar on the eligible GPU with the most available memory, excluding the target main device when possible. The draft device is moved to the front of its own device list and receives its one-layer split while the remaining target backends stay available. The server measures this draft placement against both the packed and main-device no-allocation target placements, then reserves the per-device maximum before fitting. An explicit `--spec-draft-device` remains authoritative for draft weights, but target backends are appended when needed because DFlash and DSpark share the target embedding and output tensors. `--spec-draft-device none` keeps the sidecar weights on CPU while retaining those target backends for the shared operations. Sleep/wake reload starts from the original placement request and repeats measurement and fitting instead of accumulating old reservations.

When `--moe-cache` and `draft-dspark` are both explicit and `-ngld 0` leaves the draft backbone on the CPU, the server defaults to placing the output and final lightweight draft layer on the selected draft GPU. This GPU-assist path keeps the experts on the CPU and costs about 204 MiB beyond the output/Markov-only placement on the tested 2x RTX 3090 system. Use `--no-spec-dspark-gpu-assist` to retain the smaller placement, or `--spec-draft-device none` for a fully CPU-resident sidecar.

On the measured 4x RTX 3090 system, the current target-only fused path reached `28.24 +/- 0.05` t/s. Disabling fusion in the same source reduced it to `27.64 +/- 0.02` t/s, a 2.18% isolated gain; an earlier cache-off control was `23.20 +/- 0.05` t/s. A final DSpark rerun produced six exact settled responses from 69.54 to 70.25 t/s, averaging 70.06 t/s, with 213 of 215 draft tokens accepted in every request. The controlled fusion comparison averaged 69.39 t/s with multi-token fusion and 65.86 t/s on the preceding single-token-fusion branch, a 5.37% isolated gain. The earlier cache-off control was 51.63 t/s. Auto-fit projected 53,636 MiB of target cache capacity after reserving the sidecar, and the loaded target allocated 57,671 MiB of pools. Explicit GPU, CPU-only draft, and sleep/wake reload paths also produced correct output. A low-acceptance prose request remained coherent at about 27.7 t/s, illustrating that speculative gain depends on the workload rather than the cache hit rate alone. Retain the 3072 MiB reserve or remeasure when increasing context, slots, or other CUDA allocations.

#### Measured DeepSeek V4 validation

The following canonical-weight scaling sweep used the Q8_K_XL target, CPU-resident experts, all dense weights on the first RTX 3090, 256 untimed generation warmup tokens, and otherwise matched cache-off and cache-on arms:

| CUDA devices | Cache off | Cache on | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 19.05 t/s | 22.54 t/s | +18.3% |
| 2 | 18.95 t/s | 26.21 t/s | +38.3% |
| 3 | 18.86 t/s | 27.47 t/s | +45.6% |
| 4 | 18.59 t/s | 27.51 t/s | +48.0% |

Putting all dense weights on the first GPU remained faster than an equal four-device tensor split. A later fixed-budget sweep with that topology reached 23.91, 25.53, 26.45, 26.92, and 27.01 t/s at 4, 8, 12, 16, and 20 GiB per device respectively. The small change above 16 GiB shows that automatic capacity is already near the useful ceiling on this model. Parallel fills were flat after warmup but improved a cold multi-GPU run by about 1.4%, so capable multi-GPU systems use them automatically.

Quality checks used the actual target GGUF, not only synthetic tensors. Perplexity over four 512-token chunks was `2.7996 +/- 0.19833` with the cache off and `2.7987 +/- 0.19824` with it on. On the final accounting code, a 54,044-token retrieval prompt returned all three exact codes placed near the beginning, middle, and end. A same-session follow-up evaluated only 18 new prompt tokens, returned the correct middle code, and remained coherent. These results show statistical quality equivalence on the tested workload, not bit-identical execution.

A target-only workload-shift check used eight unrelated prompts covering algorithms, C++ code, algebra, science, history, SQL, networking, and key rotation. The first cycle generated 1,943 tokens at a weighted 26.425 t/s; the identical prompt sequence generated 1,938 tokens at 26.408 t/s on the second cycle, a 0.06% difference. The first cold request ran at 24.99 t/s, while the remaining first-cycle requests ranged from 25.86 to 27.11 t/s. All responses were coherent, and both rounding-divergent algebra responses independently solved and verified `x = 14`. Teardown reported 85.3% to 86.5% residency-probe hits and zero cache failures. This shows quick convergence under one mixed serial workload, not a universal working-set guarantee.

Measure this model with three separate `llama-bench` arms and otherwise identical placement, context, batch, thread, and warmup settings:

1. `--moe-cache off --repack on`: optimized CPU-expert baseline.
2. `--moe-cache off --repack off`: canonical CPU-expert baseline.
3. `--moe-cache auto --repack off`, or a fixed cache budget: cache arm.

Other programs that use the common argument parser spell the repacking switches as `--repack` and `--no-repack` rather than `--repack on` and `--repack off`.

Comparing arm 1 with arm 3 measures the end-to-end configuration benefit; comparing arm 2 with arm 3 isolates cache execution from repacking. Run `llama-bench` with `-v`; a cache result is valid only when the trace log contains `[moe-cache] enabled`, the expected MXFP4 pools, and nonzero hits in periodic or teardown statistics. Before reporting a speedup, also compare cache off and on for perplexity or logits, coherent generation, and retrieval or prompt-following at increasing context lengths. Token streams need not be identical because CPU and CUDA rounding can change near ties.

### GLM-5.2 validation and production profile

The GLM-5.2 UD-IQ2_M tests used four RTX 3090 GPUs and the same 48-core host. The routed expert set is about 209 GiB, so this model needs a long warmup before its cache reaches steady state. Extending the same fused path from single-token nodes to MTP verification batches improved six exact-output requests from 27.38 to 29.56 t/s, or 7.96%, with statistically similar draft acceptance. A later default-policy validation produced twelve exact `1..200` responses; after the cold request, eleven samples averaged `28.251 +/- 0.527` t/s with 3272 of 3487 draft tokens accepted. An earlier cache-off configuration produced the same exact sequence at 14.46 t/s. That wider comparison is an end-to-end placement result: the off arm preserved stock placement while auto selected canonical CPU experts and retained VRAM for cache pools.

The model contains one embedded next-token prediction layer. The best measured settings remain `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5`. Increasing the draft maximum to five reduced throughput because acceptance fell while draft work increased.

A 58,759-token archival prompt returned all three exact retrieval markers. Its 219-token answer ran at 13.38 t/s with 159 of 173 draft tokens accepted. A same-session follow-up reused 58,769 prompt tokens, correctly classified the early, middle, and late records, and produced 294 coherent tokens at 12.84 t/s with 210 of 230 draft tokens accepted. Perplexity over four 512-token chunks was `2.2090 +/- 0.11977` with the cache off and `2.1960 +/- 0.11996` with it on.

Embedded MTP creates another context, scheduler, and cache session. Sessions retain independent cache state, but their claims are coordinated per physical GPU so target and draft contexts do not each budget the same free memory. Auto-fit measures the MTP layer-split and canonical CPU-expert main-device layouts and adds the target scheduler's compute allocation to the sidecar reservation. Using the per-device maximum prevents the target fit from consuming memory that the MTP context needs. This fixed a reproducible 2340 MiB allocation failure on the first GPU without relying on a heuristic reserve.

On three GPUs at context 65,536, target-only auto-fit settled near 16.8 t/s and the older manual target-only topology settled near 17.7 t/s. Auto-fit with MTP produced the exact expected sequence in all six requests and averaged about 24.5 t/s, approximately 38% faster than the best target-only profile. A final 8192-context three-GPU check produced six exact `1..200` responses; five settled samples averaged `25.472 +/- 0.396` t/s with 1489 of 1592 draft tokens accepted. The planner retained about 32.0 GiB of projected cache capacity at 65,536 context. Physical GPU 3 remained invisible to CUDA and stayed at 1 MiB in both runs.

A 56,045-token retrieval prompt then validated this production layout at long context. After an initial client cancellation, the replacement request reused 8,195 prefix tokens, processed the remaining 47,850 tokens at 40.74 t/s, and returned the exact middle-document key `739184`. The request completed without truncation, OOM, cache trim, or dispatch error. Shutting down the server returned all four physical GPUs to 1 MiB, including the GPU that had remained hidden throughout the run.

The validated three-GPU production profile uses cache-aware fit and embedded MTP:

```sh
CUDA_VISIBLE_DEVICES=0,1,2 \
GGML_CUDA_MOE_CACHE_RESERVE_MB=3072 \
./build/bin/llama-server \
    -m /path/to/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf \
    --fit on --moe-cache auto \
    -c 65536 -np 1 -b 4096 -ub 512 \
    -t 44 -tb 48 -fa on --load-mode mmap --cache-ram 0 \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.5
```

At context 65,536, a 2048-token ubatch required about 3952 MiB for the prompt graph and failed to fit; 512 was stable. Letting the planner choose placement was substantially faster than forcing all dense work onto the first GPU in this MTP configuration. The adaptive overlap, fill, admission, and matvec defaults also outperformed the previous manual overrides, so they remain automatic in the tested configuration.

`--load-mode none` was also tested against mmap with the exact 65k server profile. No-mmap took 4:31 to become ready instead of 3:03, left only about 28 GiB host memory available, increased swap use, and averaged 14.88 t/s over two steady samples versus 14.96 t/s for mmap. Mmap therefore remains the tested default for this profile.

### Broader regression matrix

These matched canonical-weight decode checks force routed experts to CPU memory. Small models used one RTX 3090; models that required or benefited from more capacity used all four. They exercise different expert counts, quantizations, and architectures:

| Model | Cache off | Cache on | Change |
| --- | ---: | ---: | ---: |
| OLMoE-1B-7B Q4_K_M | 200.52 t/s | 254.12 t/s | +26.7% |
| ERNIE-4.5-21B-A3B Q4_K_M | 79.66 t/s | 127.40 t/s | +59.9% |
| Qwen3-30B-A3B Q4_K_XL | 71.93 t/s | 73.43 t/s | +2.1% |
| Qwen3.6-35B-A3B Q4_K_XL | 77.60 t/s | 84.04 t/s | +8.3% |
| DeepSeek-V2-Lite Q4_K_M | 65.04 t/s | 81.61 t/s | +25.5% |
| Llama-4 Scout Q4_K_XL | 25.97 t/s | 46.90 t/s | +80.6% |
| MiniMax M2.7 IQ2_XXS | 37.76 t/s | 47.81 t/s | +26.6% |

The updated hardware-aware threshold made the Qwen3.6 experts eligible on four RTX 3090 devices. Its row uses 512 warmup and 512 measured generation tokens with canonical CPU experts in both arms. A fixed 4096 MiB cache reached 83.89 t/s in the same run. Llama-4 has only 16 experts per tensor, but 48 layers contribute enough entries to its shared-shape pool. Aggregating those entries instead of applying the 64-slot floor to each tensor restored cache eligibility. With 512 warmup and 512 measured generation tokens, five same-binary samples reached `25.966 +/- 0.006` t/s off, `33.541 +/- 0.320` t/s with a fixed 4096 MiB cache, and `46.901 +/- 0.235` t/s with the automatic budget. The literal default `--moe-cache auto` and default repacking reached `46.803 +/- 0.230` t/s over three samples. This exceeds the older branch's 45.03 t/s result without restoring redirect, backfill, or persistent state. This matrix is evidence for the tested hardware, not a guarantee that every eligible GPU and model will improve.

Automatic mode is also supported on one eligible CUDA device. On a single RTX 3090, Qwen3.8
Flash-Next with literal `--fit on --moe-cache auto -ngl auto` and no expert-placement, reserve, or
dedicated-DOWN override selected a 16.5 GiB cache, reached 82.7% hits with zero cache failures, and
averaged 39.500 t/s. The matched automatic-placement cache-off control averaged 28.325 t/s. This
validates automatic policy selection rather than prescribing a fixed cache size; available memory,
context size, model quantization, and active devices still determine the selected capacity.

The real OLMoE model also exercised the available quant families from Q2_K through Q8_0. The matched off versus fixed 4096 MiB results were 251.54 versus 263.34 t/s for Q2_K, 215.12 versus 257.65 t/s for Q3_K_M, 200.12 versus 265.97 t/s for Q4_0, 173.49 versus 256.55 t/s for Q5_K_M, 157.75 versus 236.78 t/s for Q6_K, and 130.60 versus 224.03 t/s for Q8_0. F16 remained dormant because that cache matvec type is unsupported and preserved parity at 74.43 versus 74.78 t/s. A fully resident Qwen3.6-35B control preserved repacking and remained dormant at 144.80 t/s off versus 144.68 t/s auto.

The Ampere admission floor is 512 KiB rather than the earlier permissive 64 KiB. This is below the smallest profitable local experts: OLMoE Q2_K uses 672-880 KiB experts and reached `296.37 +/- 0.08` t/s at a 512 KiB floor versus `246.98 +/- 0.87` t/s when a 1 MiB floor made the cache dormant. Qwen3.6 uses 576-704 KiB experts and reached `92.88 +/- 0.76` versus `81.41 +/- 0.10` t/s in the same boundary test. These measurements cover ordinary quant types; EXL3 uses a separate 128 KiB admission floor because its CPU decoding cost differs. `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB` remains available for explicit experiments.

Automatic policy also requires at least 1 GiB of aggregate slab capacity per device. On OLMoE Q2_K, 160, 256, and 512 MiB caps regressed to 179.66, 203.12, and 235.29 t/s because small pools thrashed. A 640 MiB cap reached parity at 245.25 t/s, 768 MiB reached 254.21 t/s, and 1 GiB reached 268.89 t/s. This device-level floor does not replace the 64-slot shape floor: Llama-4's 22.5 MiB experts require more than 1 GiB to hold 64 slots, and 70 slots per device still improved decode from 25.97 to 31.21 t/s. Fixed modes remain available for deliberate smaller-capacity sweeps.

Prompt processing remained on the stock path. In a reverse-order Qwen3.6 2048-token prompt test, auto reached 589.07 t/s and off reached 589.38 t/s, a 0.05% difference. A dense Qwen3.5-4B control reached 182.05 t/s in auto versus 182.68 t/s off. These small differences are within run variation and show that dormant or bypassed operation does not impose a material throughput cost on the tested system.


## Concurrency, fallback, and lifetime

- **Binding and contention.** The scheduler binds its cache session only while it computes a
  graph. Within one session, per-device scratch and CPU-side dispatch are serialized. A contending
  CPU-side node takes the regular CPU path, counted as `bypass=`. Separate schedulers own separate
  sessions, pools, streams and locks, even on the same physical device.
- **Slot pinning.** Valid slots are pinned for the lifetime of a node. On the CPU-side path, hit
  rows leave the CPU work set only after the GPU dispatch is accepted. A failed dispatch restores
  them, and a failed collect recomputes them on the CPU.
- **Hard failures.** A fatal CUDA cache error trims and disables the affected device. The
  in-kernel waits time out and trap rather than hang: about 30 s for the RAM-tier resolve and
  about 10 s for the host share.
- **Numerics.** CUDA output can differ slightly from CPU output because of activation quantization
  and matvec arithmetic. Do not expect bit-identical logits or token streams.
- **Writes to host weights.** Public writes to a cached host weight buffer invalidate the affected
  range first: overlapping fills are cancelled, active reads are awaited, and slots and demand
  records are removed. The same happens before a host weight allocation is released.
- **Teardown.** Teardown stops admission, cancels queued work, waits for active scopes, joins the
  workers and frees device storage.

## Environment controls

These are implementation controls, not a stable interface. They are read when a scheduler
creates its session.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `GGML_CUDA_MOE_ROUTE` | `1` | Device-routed `MUL_MAT_ID` for pinned or tiered experts at decode sizes |
| `GGML_CUDA_MOE_ROUTE_META` | `1` | Route offloaded experts under tensor split; 0 serves misses on the CPU |
| `GGML_CUDA_MOE_STAGE` | `16` | Routed misses staged into VRAM per launch and matrix (0..256; 0 reads them in place) |
| `GGML_CUDA_MOE_LAND` | auto | Tiered reserve adjusts from 8 to 64; set a fixed size or 0 to disable |
| `GGML_CUDA_MOE_LAND_FLOOR` | `-1` | Use the next victim's count; non-negative values set a fixed admission floor |
| `GGML_CUDA_MOE_VICTIM_SAMPLE` | `16` | Evictable LRU candidates to compare; 0 scans all candidates |
| `GGML_CUDA_MOE_EVICT_RAM` | `1` | Skip tiered victims that have no RAM-tier copy |
| `GGML_CUDA_MOE_CACHE_SEED` | `1` | Warm-start seed of every free slot (pinned or registered sources) |
| `GGML_CUDA_MOE_CACHE_FILL_BATCH` | `16` | Fills per stream sync |
| `GGML_CUDA_MOE_CACHE_REGISTER_FILL` | on under LRU | Register fill sources for direct DMA |
| `GGML_MOE_ZC_SHARE_GB` | max(64, RAM/2) | Locked-RAM budget for registered fill sources |
| `GGML_CUDA_MOE_CACHE_LFU` | off on Linux CUDA | Use the LFU hot-set policy; setting LFU, ADMIT_AFTER or THROTTLE also switches from the LRU default |
| `GGML_CUDA_MOE_CACHE_ADMIT_AFTER` | 1 (LRU) / 2 (LFU) | Misses before first admission; 1 for a pool that covers every entry |
| `GGML_CUDA_MOE_CACHE_THROTTLE` | 1 (LRU) / 8, 40 with EP | Misses before replacing a full-pool entry (unused under LFU) |
| `GGML_CUDA_MOE_CACHE_LFU_WINDOW` | `10` | LFU aging: counts halve every N × pool-slot probes |
| `GGML_CUDA_MOE_CACHE_LFU_CAP` | `15` | LFU count saturation |
| `GGML_CUDA_MOE_CACHE_LFU_MARGIN` | `1` (4 on host-fit fallback) | Admit when freq > margin × victim freq |
| `GGML_CUDA_MOE_CACHE_INSERTS` | `8` (`16` EP) | Admissions per node or drain |
| `GGML_CUDA_MOE_CACHE_QUEUE` / `_QUEUE_MB` | `128` / `512` | Per-device fill queue limits |
| `GGML_CUDA_MOE_CACHE_COOL` | `0` | Slots per drain evicted ahead of demand |
| `GGML_CUDA_MOE_CACHE_LEND_BUDGET` | `1` | Partial pools borrow the scheduler compute buffer (VMM) |
| `GGML_CUDA_MOE_CACHE_RESERVE_MB` | 3% of VRAM, 512–3072 | VRAM left outside the cache per device |
| `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB` | type/hardware | Per-expert size floor |
| `GGML_CUDA_MOE_CACHE_MAX_BATCH` | `10` | Max tokens in a CPU-side node |
| `GGML_CUDA_MOE_CACHE_NDEV` | all | Max devices per session (most free memory kept) |
| `GGML_CUDA_MOE_CACHE_SERIAL_FILL` | hardware | Serialize fills across devices |
| `GGML_CUDA_MOE_CACHE_EXPERT_PARALLEL` | auto | Expert-parallel fanout |
| `GGML_CUDA_MOE_EP_WEIGHTED` | `1` | Weight expert-parallel owners by device budget |
| `GGML_CUDA_MOE_CACHE_WORKER_CPUS` | unset | Pin fill workers to a CPU list |
| `GGML_CUDA_MOE_CACHE_STATS` | `0` | Statistics every N collection calls (0 = teardown only) |
| `GGML_CUDA_MOE_CACHE_OVERLAP_CPU_ROWS` | automatic | CPU-side rows kept on CPU when all resident |
| `GGML_CUDA_MOE_CACHE_DEDICATED_MMV` / `_DOWN_DEDICATED_MMV` | `0` | Force the cache-specific matvec |
| `GGML_CUDA_MOE_CACHE_MIN_CC` | `700` | Minimum compute capability |
| `GGML_CUDA_MOE_PREFETCH_MAX_MIB` | `1024` | Prompt weight-prefetch per-tensor cap |
| `GGML_CUDA_MOE_TIER` | set by fit | RAM tier: `off`, `auto` or a MiB budget per device |
| `GGML_CUDA_MOE_TIER_MARGIN_MB` | `10240` | Host memory left outside the RAM tier (MiB) |
| `GGML_CUDA_MOE_TIER_NUMA` | auto | At arena startup, use mode 1 (local first-touch) with one RAM-tier device and mode 2 (split each slot across nodes) with two or more. Set 0, 1, or 2 to override. No effect on a single-node host. |
| `GGML_CUDA_MOE_TIER_SAVE` / `_SAVE_FROZEN` | `256` / `60` | LRU slots inspected for VRAM-to-RAM saves; minimum percent of VRAM residents without RAM copies. SAVE=0 disables saves. |
| `GGML_CUDA_MOE_TIER_BACKFILL` / `_PROMOTE` | on | Read missing experts into RAM while idle; prioritize demanded reads. Set either to 0 to disable its path. |
| `GGML_CUDA_MOE_TIER_READERS` / `_RING_MB` | `16` / `1024` | Store readers; prefill ring |
| `GGML_CUDA_MOE_TIER_HINT` / `_SIBLINGS` / `_PREFILL` | `1` | Next-layer router hint; sibling resolve; prefill ring |
| `GGML_CUDA_MOE_CPU_SHARE` | adaptive from 0.4 | GPU fraction of routed misses; a value of 1 or more disables CPU sharing |
| `GGML_CUDA_MOE_CPU_SHARE_EXL3` | one routing device | Enable or disable EXL3 CPU sharing explicitly with 1 or 0 |
| `GGML_CUDA_MOE_SHARE_PIN` | `1` | Pin CPU-share workers when sharing is active; 0 leaves them unpinned |
| `GGML_CUDA_MOE_CPU_SHARE_THREADS` | hardware | Host share workers, limited by the process CPU budget |
| `GGML_CUDA_MOE_SHARE_HOIST` | `1` | Host share: hoist past the reduction |
| `GGML_SCHED_OFFLOAD_LOCAL` | local for EXL3 | `MUL_MAT_ID` prefers the device that produced its input |
| `GGML_EXL3_PLANES` | `1` | Group eligible EXL3 planes in one launch; 0 selects per-plane launches |
| `GGML_EXL3_MOE_FUSED` | `1` | Fuse eligible resident EXL3 expert layers. Routed experts always use separate projection launches. |
| `ASYNC_OUT`, `DEFER_OUT`, `MULTI_ASYNC_OUT`, `ZC_OUT`, `ZC_IN`, `DISPATCH_GRAPH`, `DEVICE_CV` (each `GGML_CUDA_MOE_CACHE_*`) | on (CUDA), opt-in (HIP) | Output and dispatch fast paths; `=0` disables |

With speculative decoding, `GGML_DFLASH_DRAFT_OFFRAMP=0` keeps target-only decoding as a
calibration arm, and `GGML_DFLASH_SPOOL=0` disables spooling. `LLAMA_PREFETCH_HINT=0`
disables drafter-time lookup-table hints; `LLAMA_ENGRAM_FEED=0` disables the Engram host feed.

**Fallback testing.** `GGML_CUDA_MOE_CACHE_FAIL=dispatch,collect,insert,slab|all` exercises the
fallback paths (`test-moe-cache`).

## Diagnostics

Pass `-lv 4` to see every backend message.

- **Pool log.** Each pool reports its device, type, expert size, slots, entries, coverage, bytes
  and `borrowed=`. `[moe-cache] enabled` prints after the first pool is allocated; if it is
  absent, the cache never became active.
- **Counters.** The per-device line reports VRAM hits and misses, fills and evictions, plus RAM-tier
  activity when enabled. An expert first landed by the evaluation being counted is a miss, not a hit.
- **Secondary sessions.** With MTP or a draft, that context may print `session dormant`; this does
  not disable the target session.

## Benchmarking

Cache measurements need a decode warmup long enough for the pools to build, the seeds to land and
admission to settle. On large models, use varied requests so the working set matures before you
measure. A one-token warmup measures a cold cache.

Compare arms only with matched placement and repacking. `--moe-cache off` vs `auto` in fit mode is
an end-to-end placement comparison. For an isolated cache comparison, use a fixed budget with
`--no-repack` (`-ncmoe`, `-sm layer -ts 1/0/0`). `-sm none` creates only the main backend and is
not a valid multi-GPU cache comparison.

```sh
CUDA_VISIBLE_DEVICES=0,1,2 ./build/bin/llama-bench \
    -m /path/to/model.gguf -p 0 -n 300 --n-gen-warmup 256 -r 5 \
    -ngl 99 -fitt 1024 -t CPU_THREAD_COUNT -fa on \
    --moe-cache off,auto -v -o json
```

Do not infer a gain from hit rate alone. Activation and result transfers, fill and staging
traffic, GPU speed, the PCIe link and host memory bandwidth all affect the result. Record GPUs,
PCIe topology, CPU, memory, quantization, placement, revision and all environment overrides.

## Current limitations

- **Platforms.** CUDA is the primary backend. HIP builds compile most paths, with the fast paths
  opt-in. The RAM tier is Linux + CUDA only. MUSA, Metal and Vulkan register no implementation.
- **Admission.** Sampled victim selection is approximate; a working-set change takes time to reach
  steady state.
- **Miss cost.** A routed miss always pays a full-expert PCIe transfer (or host compute) in the
  current token. Admission policy affects only future hits.
- **Heat profile.** The profile is approximate and decayed. It reserves no slots.
- **Shared slots.** Every scheduler owns independent residency state. Physical-device coordination
  prevents double-claiming VRAM but does not share slots.
- **No bail-out.** There is no runtime performance bail-out. An eligible but unprofitable cache
  stays active unless it fails, is trimmed or is disabled.
- **Raw pointer writes.** Direct writes through a raw host pointer bypass invalidation.
- **Backend unloading.** Unloading a dynamic CUDA backend while a session created by it is alive
  is unsupported.
- **Performance** depends strongly on model shape, quantization, host memory bandwidth, PCIe link,
  spare VRAM and routing locality.
