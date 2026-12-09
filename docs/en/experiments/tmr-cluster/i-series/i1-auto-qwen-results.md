# i1 automatic hints and Qwen3-14B decode: checkpoint results

Collected 2026-12-07; prototype validation completed 2026-12-08. Physical NPU6 / ACL0,
Ascend910B2, CANN 9.0.0. i1 only. This run closes under the requested stop conditions:
A/B passed and the limited compiler prototype/raw calibration were validated, but full
automatic Qwen hints remain unfinished and E was not run.

## Completed board validation

| Item | Result |
| --- | --- |
| A: fresh b830d664 native Shared | Independent build; full 40-layer golden and all KV writes passed |
| A: ordinary timing | Separate process, 20 rounds, no swimlane/dep-gen |
| A: separate level-3 + dep-gen | Golden passed; 10,604 compute tasks, 19,208 components, 23,605 edges |
| B: 8B ABI/selector port | 96 CPU regressions and 100,000 randomized selector safety checks passed |
| B: MIX | Independent board level-3/dep-gen regression passed |
| B: Qwen hint-off | Full golden and 20 timing rounds passed; all 37 compute hashes match native |
| D: raw collection | Three independent level-1 sessions; identical task set, component counts and compute hashes |

One case ran on the board at a time. `task-submit` is absent: every command records
serial **unlocked** execution, not an exclusive lease. Native attention sync-start
and its internal barrier remain mandatory; all forty attention tasks skip hints.
The old i0/i1 worktrees and `/data/i-series/results/i1-20261207-card6` remain read-only.

Medians excluding the first two ordinary rounds, with **one session per arm, not a paired experiment**:

| Metric | native | hint-off | Descriptive difference |
| --- | ---: | ---: | ---: |
| device wall | 35.770 ms | 35.962 ms | +0.54% |
| effective O∪S range | 35.368 ms | 35.572 ms | +0.58% |
| host wall | 37.062 ms | 37.263 ms | +0.54% |

These observations do not establish a fixed 0.54% hint overhead or any hint-on
net benefit. All twenty raw rounds and both all-round/post-warmup summaries are
retained. The level-3/dep-gen device wall is approximately 2.17 seconds and is
excluded from performance and service-cost calibration.

## Calibration findings

Level-1 captures cover all 10,604 compute tasks and 19,208 components. Kernel
tuple, block count and tensor dtype/shape/strides produce 36 provisional groups.
Each retains all three sessions: `L=min(session P10)`, `M=pooled median`,
`U=max(session P90)`. Attention uses a whole joint task span; no arbitrary C/V
pairing fabricates a cooperative block duration.

Selected costs in microseconds; all 36 groups are in `calibration/empirical-costs.csv`:

| Task | B | Block L / M / U | Joint task span L / M / U |
| --- | ---: | --- | --- |
| q_proj | 50 | 21.54 / 23.58 / 26.12 | 66.88 / 70.97 / 74.35 |
| gate_proj | 6 | 36.88 / 39.09 / 43.84 | 50.11 / 124.45 / 156.45 |
| gate_proj_2 | 6 | 38.04 / 39.99 / 42.81 | 42.88 / 83.62 / 253.77 |
| joint attention | 24 | Not split | 301.50 / 304.73 / 310.95 |
| dcr_xgamma | 5 | 3.30 / 3.62 / 4.02 | 3.76 / 4.06 / 4.32 |

A concentrated block duration does not imply a stable task span. The latter
includes resource waits, partial claims and dispatch gaps after the first
component starts. Treating that contention-dependent span as portable intrinsic
service can absorb load effects twice. These are empirical intervals, not hard
worst-case bounds.

At q=20.48 us, 2,243 tasks (21.15%) encode a zero block lower bound. Encoding
resolution cannot be repaired by narrowing measured uncertainty.

The model is **not frozen or supplied to scheduling**: dep-gen omits scalar
values, so provisional groups can merge scalar variants; shape `[16]` does not
prove `seq_lens` contents are 3500. Exact keys and workload guards remain
unresolved. Observing every tensor signature is not complete usable compiler
calibration. Other batch/sequence configurations remain unknown.

## Offline interval separability

This diagnostic uses the observed WAIT relation graph and provisional empirical
costs. Eighty-one auxiliary IDs referenced by edges have no serialized task
objects, so the analysis adds placeholders. Auxiliary-node service and edge latency are optimistically zero. It is
neither a static compiler proof nor an input to board scheduling.

| q | Encodable non-attention tasks | Same-ring/mask forward W32 pairs | Tail separations | Full separations |
| --- | ---: | ---: | ---: | ---: |
| 20.48 us | 10,564 | 266,629 | 0 | 0 |
| 0.64 us, encoding sensitivity only | 10,564 | 266,629 | 0 | 0 |

The full comparison favors a younger candidate: the head has one remaining block
and the candidate retains all B. Pairs need not be independent, simultaneously
claimable, resource-competing or in one captured batch. These are **not actual
pop opportunities**. Existing DFX does not enumerate complete candidate batches;
actual pop coverage is unmeasured, and scheduler `tasks_processed` is not used as
a fabricated denominator.

The current full-tail interval model shows no usable strict promotion signal in
this sensitivity analysis. This does not prove that every input or other model
cannot benefit, and does not replace hint-on A/B measurement.

## Compiler prototype and proof boundary

The new worktree contains `DeriveTaskPriorityHints`, a PassContext model,
pre-submit assignments on the shared Call/Submit dispatch rail, bindings/stubs
and tests. All 85 targeted regressions and 176 related dependency/scope/codegen
regressions passed. Two additional full default-pipeline integration cases passed,
covering model forwarding and automatic hints in ordinary and IR-dump paths.
The static case's two automatic assignments compile as C++17 against the new i1
runtime headers. Removing those assignments restores exactly the original code.
Its costs are explicitly synthetic unit inputs, not measured Qwen calibration.

With pypto-lib pinned at `45be52c1`, twenty official descriptors supplied meta
tensors for complete forty-layer specialization/lowering and orchestration
codegen. The audit finds 49 task/auxiliary call sites, nine loops, five AUTO sites
and 36 unresolved local-producer dependencies: `closed=0`. Approximately 4.01
seconds is total host specialization/lowering time, not incremental pass cost or
device performance. Structural closure is checked independently of calibration;
adding costs alone cannot make this prototype emit full-chain hints. No real
fixture was allocated and regenerated kernels were not executed.

`rank(v)=joint_span(v)+max(edge+rank(successor))`, but the hint stores successor
tail only because runtime adds remaining-block service. Unknown successors
propagate backwards. Invalid costs, overflow and dynamic keys retain domain
zero. Sync-start and dummy/fence launches skip hints; MIX receives one task hint.

The initial proof engine certifies closed straight-line MANUAL graphs. TaskId
arrays, loop carries, branches and remaining AUTO/TensorMap hazards are not yet
proved. Partial compiler-edge metadata is not a completeness certificate.
`task_priority_proof_summary` inspects this structural boundary without a cost table.

Fully claimed does not prove a producer has started: a producer with its own
predecessor may still be gated. Such release delays remain 255/early FIFO; only
direct root producers use the full joint-span statistical estimate. Existing
partial-claim CAS, fixed reference parallelism and stable rotation remain intact.

The observed graph contains 10,561 MANUAL compute tasks and 43 AUTO compute
tasks; edges comprise 23,521 explicit, 83 creator and one TensorMap edge.
**Every compute task's inclusive downstream closure contains an AUTO compute node.** Thus 99.6% MANUAL
membership does not establish 99.6% complete-tail proof. Full Qwen-chain coverage
is not certified by this initial implementation; a forty-layer affine carry
template is not proved. This is an implementation boundary, not a claim of
theoretical impossibility.

## Unfinished work and stop decision

Route B injection, Route A regenerated-board golden and paired native/off/
tail-only/full/overlap performance remain unperformed. There is no hint-on
dispatch/claim/delay evidence or bootstrap net-benefit conclusion. Historical
i1 probe results or different-toolchain results are not substituted.

Given the proof gaps and zero strict interval promotion signal, further hint-on
board experiments stopped, following
the requested low-proof-coverage/unseparable-interval stop conditions. Provisional
groups are not presented as a frozen model; medians do not replace intervals to
manufacture promotions.

A future effort should first prove TaskId-array/loop carries and AUTO-edge
completeness, bind scalar/content guards, then investigate cancellation of a
proved common downstream suffix within one comparison domain. Arbitrarily
truncating global tails without that proof is invalid. No i2/i3 is added here.

## Evidence and retained failures

Evidence root: `/data/i-series/results/i1-auto-qwen-20261207-card6`.
The repository copy's [checksum manifest](../../../../../official-results/i-series-i1-auto-qwen-20261207-card6/SHA256SUMS)
covers the raw evidence archive, source patches, key summaries and frozen fingerprints.
New source worktrees: `/data/i-series/i1-auto-runtime` and `/data/i-series/i1-auto-compiler`.
Native/hint wheels, installed hashes, commands/board states, goldens, logs,
original traces, three captures, provisional costs and offline analyses remain.

Retained setup/prototype issues include wrong physical-card-0 precheck, initial
missing cloudpickle, incorrect native capture directory (recovered from original
SDK outputs without rewriting old logs), same-version pip wheel skip (forced
installation and three actual artifact identities checked before board B),
DataType cast syntax and dependency-install repairs. None were silently deleted.
See [reproduction](i1-auto-qwen-reproduce.md) for execution and interpretation boundaries.

Final verification matches all 11,243 originally fingerprinted files, with no
content or file-list changes in the protected i0/i1 source set and old results.
