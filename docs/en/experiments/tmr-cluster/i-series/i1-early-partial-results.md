# i1: early / partial / PENDING on non-sync-start Shared

Date: 2026-12-07. **Protocol adaptation and this prototype validation are complete. Compiler metadata integration remains incomplete; this is not a default performance optimization release.**

Observed early/partial/PENDING compatibility is established; global enablement is not justified.
Original-hint tail-only reduces time by 0.78–2.56% on three pure C/V graphs but regresses both MIX graphs by 0.57–1.29%.
Span correction is 3.26% faster than erroneous hints, yet only −0.08% versus same-build FIFO (descriptive interval −0.79% to +0.58%): it removes a regression without proving an extra net gain.

## Baseline and scope

Native Shared is clean `hw-native-sys/simpler` commit `b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f` in `/data/i-series/i0-shared`.
i1 uses a separate worktree/venv/PTO checkout/build, `/data/i-series/i1-priority`, branch `i1-early-partial-20261207`.
Changes are local and uncommitted. All new launches have sync_start=false; optional native sync-start code remains.
The pinned API defaults allow_early_resolve to false, so early tests explicitly opt in. No claim that every program defaults to early dispatch.

Physical NPU 6, logical ACL 0, Ascend910B2, 24 C/48 V, CANN 9.0.0. Old card-3 characterization is not pooled.
task-submit is unavailable: runs are serial and unlocked, with actual board/ini/no-visible-competing-NPU-process checks.
The official precheck hardcodes unavailable physical card 0, so the controller performs the equivalent check on physical 6.
This is not proof of a system-wide exclusive lease.

## Decision and protocol

A named immutable 8 B TaskPayload field carries downstream-tail bounds, block-cost bounds, predecessor-delay category and domain.
It is initialized on every reuse, including unknown. Assertions preserve existing payload size/offsets, 40 B descriptor and 64 B slot.
No side allocation, new production environment gate or feature macro. CoreTaskArgs changes still require consistent recompilation;
unchanged payload size is not a promise of old orchestration binary compatibility or zero control overhead.

After native ready/early batch pop, inspect at most eight same-ring/domain/mask candidates before the native range CAS.
Rank is tail interval + ceil(unclaimed/P_ref) × block-cost interval, with fixed topology references 24 C/MIX or 48 V.
Actual legal capacity is a separate admission guard; there is no live queue ETA.
Promote one entry stably only if its lower bound exceeds all crossed upper bounds by more than one quantum,
with a forward local ordinal window of 32. The window alone does not prove starvation freedom.
The tail-only ablation removes own-work cost from priority, never from real computation/admission.

Recompute unclaimed work on each pop; concurrent schedulers still arbitrate through the native CAS.
Never move/revoke claimed, running, pending or staged blocks. Partial claiming is batched block scheduling, not a new block-level dependency-release protocol. Early selection checks captured TaskId and STAGING state,
moves the parallel TaskId snapshot with its entry, and requires a known no-larger predecessor-delay category.
Offline delay is not an observed remaining time: native dependencies/staged masks/doorbells gate actual execution.
MIX capacity counts whole clusters legal for the exact active mask. Preserve native idle/pending buckets,
ready-before-early precedence, cross-shape priority, reservations and early-to-ready handoff.

## Calibration and limitations

The C8/V32 labels denote computation repetitions, not core counts. Each C block processes two 128×128 FP32 matmuls; V adds corresponding tiles.
Nine primitive entries cover C2/C8/C128, V2/V32, and fast/slow 1C1V and 1C2V, in three independent sessions
with three serialized sweeps/session. C/MIX use 24 blocks and V 48. Components in one invocation are not independent trials.
Role-wise component quantiles and full task spans produce empirical planning envelopes; MIX block pairs are not fabricated.
Frozen quantum is 20.48 µs. Unprofiled block counts use a reference-wave approximation: this explicitly relaxes the earlier
exact-shape proposal for a prototype, not production admission. Metadata is handwritten orchestration, not a completed compiler pass.
Communicating MIX joint calibration, multiple cache/concurrency conditions and arbitrary-shape matching remain incomplete.

Native FIFO is the untouched runtime with a no-op hint adapter. i1 FIFO initializes unknown hints; overlap evaluates non-separable
intervals but cannot promote; priority uses full remaining-chain R; tail uses downstream tail only. These controls separate
layout/transport cost, comparison cost and actual policy effects.

## Workload graphs

C(B,r)/V(B,r) denotes B blocks and r repetitions. Four groups are used except bridge (one group).
Ready: C(48,8) leaf competes with C(24,2)→V(24,32).
Early: C(96,128) root→V(48,32) leaf and V(24,2)→C(24,8).
Bridge: C(192,128) root→V(192,32) leaf and V(192,2)→C(192,8).
MIX ready: 1C1V(48,C8/V32) leaf versus 1C1V(24,C2/V2)→V(24,32).
MIX early: C(96,128) root feeds V inputs of 1C2V(48,C8/V32) and 1C2V(24,C2/V2);
the latter's C output feeds V(24,32). Hinted MIX components compute independently; communicating MIX is a separate regression.
Inputs use a fixed random seed; active outputs are NaN-poisoned before every invocation and checked in full.
Competitive X/Y successor tails are handwritten; this is not general DAG-span extraction at the root.

## Correctness and a fixed regression

All seven final diagnostic cases passed full poisoned-output goldens, dependency order, per-core non-overlap,
component counts and complete gap/duplicate-free CAS range conservation. Effective promotion requires a subsequent
claim by the same S thread, rather than just pointer permutation. Counts vary with concurrent scheduling.

| Case | Component records | Realized promotions | Of which partial | Early-to-ready tasks | PENDING promotions |
| --- | ---: | ---: | ---: | ---: | ---: |
| bridge_tail | 768 | 1 | 1 | 3 | 0 |
| early_tail | 480 | 2 | 1 | 5 | 0 |
| mix_early_overlap | 1056 | 0 | 0 | 8 | 0 |
| mix_early_priority | 1056 | 0 | 0 | 7 | 0 |
| mix_early_tail | 1056 | 10 | 8 | 6 | 5 |
| mix_ready_tail | 672 | 8 | 4 | 0 | 4 |
| ready_tail | 384 | 5 | 1 | 0 | 0 |

Native 2/8/12/24/48-block MIX (282 component records) and communicating TPUSH/TPOP attention (24 blocks, 72 records)
passed without sync-start. The latter is a no-hint protocol regression, not a communicating-MIX priority result.
72 MIX admission, 15 dispatch diagnostics and 9 early completion CPU cases passed, plus 100,000 randomized selector scenarios.
ASan was unavailable because libasan is absent; no sanitizer pass is claimed.

A development cache refinement dropped a popped task when the first legal MIX bucket was empty, causing S3 ready-but-all-idle
(1/13 completed). Native control passed; defective i1 failed in isolation; 24 new CPU cases failed before the fix.
Sharing the empty-bucket requeue check across cached/recomputed branches restored all 72 tests and onboard execution.
Both failed board runs and defective source are retained. Detailed range logging is explicitly level-3 DFX only;
replace it with bounded structured collection before broader stress testing. Ordinary performance has no device diagnostics.

## Frozen original-hint six-cycle timing

This matrix retains original hints, including the subsequently identified bridge successor-span underestimate. Corrected hints are evaluated separately below.

Five workloads × native plus four i1 arms × six paired cycles, with two warmups and ten retained invocations/segment:
**1,500 measured invocations plus 300 warmups**, every output checked. Pilot is separate. Alternate process order by cycle,
randomize workloads/variants with fixed seeds, and execute cases sequentially on a reused Worker; no same-card concurrent A/B.
An initial twenty-measurement draft was reduced to ten before formal execution due to large CPU tensor reset/validation costs;
the six independent paired units, model, thresholds, arms and workloads were retained.

Loaded compute-entry FNV hashes match across native/i1/calibration/diagnostics: e6839d7d31eac24e,
e63c148f8207cb7a and 4f04117b9b6fdf73. Match native STRACE by pid/invocation_id.
device_wall is primary; O∪S is an O/S lifetime envelope, not sampled CPU duty time. Startup duration is not device timing.

Cells are mean percentage changes of paired cycle medians, with descriptive cycle-bootstrap 95% intervals.
**Negative means less time, positive means slower.** Native µs is the median of six cycle medians.
Six cycles and multiple comparisons limit inference; intervals are not multiplicity-adjusted or cross-model guarantees.

| Workload | Native median (µs) | i1 FIFO | Overlap/no promotion | Full R | Tail only |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready | 996.11 | +0.60% [+0.27, +1.04] | -1.20% [-2.18, -0.24] | -1.35% [-2.26, -0.21] | -2.56% [-3.60, -1.62] |
| early | 3979.55 | -0.18% [-0.52, +0.15] | -0.05% [-0.47, +0.37] | -0.26% [-0.52, +0.06] | -0.78% [-1.13, -0.45] |
| bridge | 7035.41 | -0.19% [-0.92, +0.50] | -0.16% [-1.48, +1.20] | +3.12% [+2.32, +3.90] | -1.41% [-2.25, -0.58] |
| mix_ready | 1408.78 | -0.24% [-1.10, +0.65] | +0.80% [-0.07, +1.52] | +0.99% [-0.41, +2.36] | +1.29% [+0.52, +2.05] |
| mix_early | 4224.36 | +0.13% [-0.16, +0.44] | +0.02% [-0.38, +0.41] | +0.48% [+0.22, +0.76] | +0.57% [+0.28, +0.97] |

### Effective O∪S versus native

| Workload | Native median (µs) | i1 FIFO | Overlap/no promotion | Full R | Tail only |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready | 630.88 | -1.22% [-3.93, +1.60] | -1.55% [-4.37, +1.68] | -6.20% [-8.33, -4.66] | -8.15% [-10.10, -6.66] |
| early | 3598.86 | -0.08% [-0.46, +0.23] | -0.08% [-0.16, -0.01] | -0.26% [-0.58, +0.05] | -1.19% [-1.43, -0.95] |
| bridge | 6667.95 | -0.22% [-1.10, +0.79] | -0.11% [-1.36, +1.14] | +3.14% [+2.38, +3.87] | -1.41% [-2.39, -0.45] |
| mix_ready | 1033.46 | -0.73% [-1.96, +0.53] | +1.93% [-0.71, +4.54] | +0.69% [-0.49, +1.88] | +0.68% [-0.49, +1.81] |
| mix_early | 3844.30 | +0.06% [-0.32, +0.31] | +0.15% [-0.36, +0.71] | +0.33% [-0.05, +0.68] | +0.32% [+0.04, +0.56] |

### device_wall versus the same-build i1 FIFO control

| Workload | Native median (µs) | i1 FIFO | Overlap/no promotion | Full R | Tail only |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready | 996.11 | +0.00% [+0.00, +0.00] | -1.79% [-2.75, -0.80] | -1.93% [-2.97, -0.57] | -3.14% [-4.30, -2.00] |
| early | 3979.55 | +0.00% [+0.00, +0.00] | +0.13% [-0.30, +0.41] | -0.08% [-0.45, +0.30] | -0.60% [-0.84, -0.42] |
| bridge | 7035.41 | +0.00% [+0.00, +0.00] | +0.03% [-0.89, +0.77] | +3.32% [+2.89, +3.61] | -1.22% [-1.67, -0.94] |
| mix_ready | 1408.78 | +0.00% [+0.00, +0.00] | +1.04% [+0.18, +1.97] | +1.23% [-0.03, +2.64] | +1.54% [+0.85, +2.56] |
| mix_early | 4224.36 | +0.00% [+0.00, +0.00] | -0.11% [-0.31, +0.04] | +0.34% [+0.13, +0.50] | +0.43% [+0.19, +0.64] |

Native µs remains a scale reference in this last table; percentages use same-cycle i1 FIFO.

### device_wall versus the overlap/no-promotion control

| Workload | Native median (µs) | i1 FIFO | Overlap/no promotion | Full R | Tail only |
| --- | ---: | ---: | ---: | ---: | ---: |
| ready | 996.11 | +1.84% [+0.80, +2.83] | +0.00% [+0.00, +0.00] | -0.14% [-1.24, +0.93] | -1.37% [-2.60, -0.20] |
| early | 3979.55 | -0.13% [-0.41, +0.30] | +0.00% [+0.00, +0.00] | -0.20% [-0.48, +0.06] | -0.73% [-0.90, -0.53] |
| bridge | 7035.41 | -0.02% [-0.76, +0.91] | +0.00% [+0.00, +0.00] | +3.29% [+2.61, +3.88] | -1.24% [-1.79, -0.75] |
| mix_ready | 1408.78 | -1.02% [-1.92, -0.17] | +0.00% [+0.00, +0.00] | +0.19% [-1.27, +1.61] | +0.50% [-0.25, +1.27] |
| mix_early | 4224.36 | +0.11% [-0.04, +0.31] | +0.00% [+0.00, +0.00] | +0.45% [+0.18, +0.76] | +0.55% [+0.26, +0.83] |

Percentages use same-cycle i1 overlap. Ready overlap itself is about 1.20% faster than native;
full R's roughly 1.35% native-relative improvement cannot all be attributed to reordering.
Metadata lookup/comparison changes supply/dispatch timing even without promotions.
Attachments retain host wall, O/S, per-segment p95, warmups and every round. Self peak host RSS ranges: native: 2.68–2.70 GiB, i1: 2.68–2.71 GiB.
These are process peaks for the whole workload set, not isolated per-mode peaks. Device peak memory was not sampled continuously.

## Successor-span error and separate correction

Bridge Y_V192→Z_C192 used the calibrated C24 span (51.66–55.02 µs) without expanding the eight successor waves.
This is a metadata-generation error, not merely a limitation of local optimality. Expanding real-unit bounds before quantization
changes Z from [2,3]q to [20,22]q. It remains a wave approximation, not exact-shape C192 calibration.
A new regression fails with original metadata and passes with the corrected producer.
The external i1_span_fixed fixture retains original full R as `original`, corrected full R as `priority`, plus FIFO/overlap/tail;
runtime, compute entries, quantum and primitive cost ranges are frozen.
Six independent i1 processes each retain ten measurements/variant after two warmups, totaling 300 measured calls plus 60 warmups.
Randomized same-process contrasts isolate metadata changes without inventing new native baseline pairs.

| Variant | device_wall（µs） | vs same-session FIFO | vs original full R |
| --- | ---: | ---: | ---: |
| fifo | 7031.82 | +0.00% [+0.00, +0.00] | -3.18% [-3.84, -2.51] |
| overlap | 7021.55 | -0.23% [-0.83, +0.37] | -3.40% [-3.81, -2.95] |
| original | 7270.86 | +3.29% [+2.58, +4.00] | +0.00% [+0.00, +0.00] |
| priority | 7026.04 | -0.08% [-0.79, +0.58] | -3.26% [-3.55, -2.91] |
| tail | 6971.72 | -0.97% [-1.69, -0.31] | -4.12% [-4.25, -4.00] |

Negative means less time; intervals resample the six independent sessions. This cohort is never pooled with the original matrix or pilot.

## Short-producer sensitivity

Long producers occupy 82.0%/86.5%/74.9% of instrumented early/bridge/mix_early graph envelopes.
Those diagnostic fractions are not uninstrumented speedup bounds. A separate cohort substitutes already-calibrated C8 for C128
producer repetitions, keeping DAG, compute entry, block counts, model and policy parameters unchanged.

| Short-producer workload | i1 FIFO | overlap | Full R | tail-only |
| --- | ---: | ---: | ---: | ---: |
| bridge_shortroot | +12.20% | +16.40% | +8.54% | -0.90% |
| early_shortroot | +3.20% | +3.26% | +0.77% | -1.38% |
| mix_early_shortroot | +0.31% | +1.51% | +3.60% | +3.56% |

This separate pilot retains five measured invocations per arm/workload after two warmups. It has no independent-session uncertainty estimate and is not pooled with the six-cycle matrix. Bridge short-root i1 FIFO is itself 12.20% slower than native, so a large tail/FIFO difference cannot establish a native-relative net gain; session noise and prototype overhead remain confounded. An additional short-root MIX diagnostic passed full golden/dependency/range checks with seven realized promotions (five partial), early and PENDING coverage, and three early-to-ready tasks.

## Completion and remaining problems

Protocol adaptation works on observed early/partial/PENDING paths; successful intervention is distinct from a net performance benefit.
Full R is a heuristic that omits shared C/V bottlenecks and marginal complementary-resource release value.
Tail-only also omits own occupancy. Eight-item local visibility and native cross-queue/mask/shape boundaries restrict opportunities.
Coarse quantization, unmeasured block counts and co-run/cache backgrounds limit calibration validity.
Compiler DAG/span extraction, exact parameter/code matching, communicating-MIX joint calibration and production unknown-shape fallback
are still incomplete. No observer/feedback controller or full QKV-model matrix is included in this round.
Use real-model opportunity census and exact calibration before default adoption or adding i2/i3; do not generalize a favorable microbenchmark.

## Reproduction

[Diagnostic summary](../../../../../official-results/i-series-i1-20261207-card6/diagnostic-summary.json), [round CSV](../../../../../official-results/i-series-i1-20261207-card6/performance-rounds.csv),
[paired differences](../../../../../official-results/i-series-i1-20261207-card6/performance-pairs.csv), [full statistics](../../../../../official-results/i-series-i1-20261207-card6/performance-summary.json).
The adjacent patch, new source archive, harness archive, raw-evidence archive, versions, models, fingerprints and SHA256 list
preserve successes and failures without redistributing SDK binaries. See [reproduction](i1-early-partial-reproduce.md).
