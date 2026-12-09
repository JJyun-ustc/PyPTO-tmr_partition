# i1 detailed proposal: collection, calibration, decisions, and acceptance

Date: 2026-12-07. **The isolated i1 protocol adaptation and this prototype experiment round are complete after the follow-up request. See [early/partial results](i1-early-partial-results.md).**
The full calibration/compiler targets below remain goals; the experiment report records prototype simplifications and incomplete work.
This narrows and specifies i1 in the [overall proposal](plan.md). Existing i0 evidence is unchanged.

## 1. One question

Can precomputed dependency and execution-cost information improve the allocation order among
candidates Shared already pops, with a net benefit after all control overhead?

The compiler extracts structure, offline runs measure costs, O substitutes invocation parameters,
and S compares a few integers. No online observer, queue-depth model, or exact cluster finish-time
prediction. Keep native CoreTracker legality checks.

Start with remaining dependency-chain cost as the only main priority metric. Complementary-resource
release is a separate ablation, admitted only if it helps; do not mix several unvalidated heuristics.

## 2. Establish a useful decision opportunity first

In frozen runtime `b830d6640f2e`, `scheduler_dispatch.cpp:348` pops a batch; `:524` claims block ranges.
Ordinary tasks may share one `flush_publish()`. Source therefore suggests that reordering single-block
work that all fits might change only mapping and tiny launch skew. This remains a measurement question;
a pointer permutation is not evidence of effective intervention.

Prioritize multi-block competition, critical/noncritical producers of the same shape, and MIX with
matching resource contracts. Keep original pop size; no expanded search or held-back task reservoir.
Report coverage lost to paths such as early-dispatch, which bypass ordinary ready-pop.

A diagnostic opportunity census records:

| Data | Purpose |
| --- | --- |
| Invocation/region, S id, local batch id, original order | Identify actual candidates |
| Full TaskId, resource shape/mask, blocks, sync/partial-claim status | Identify legal versus protected work |
| Already computed local dispatchable-resource bitmap | Establish contention without new MMIO reads |
| Successful claimed ranges and publication results | Separate attempted promotion from actual resource assignment |
| DAG edges, kernel windows, O/S spans, output checks | Check dependencies, progress, end-to-end impact |

Existing swimlane may lack batch identity or block_idx. Add missing records only in a separate DFX
collection path/build; ordinary timing retains no such detail. Do not infer batches or per-block MIX
pairings from record order. Development-time collection is distinct from i2's resident observer.
If no recurring opportunities exist, stop the S-ordering approach. O-side legal submission ordering
requires a separate reviewed branch, not silent scope expansion.

## 3. What to collect and when

| Stage | Data | Use | Ordinary dispatch hot path? |
| --- | --- | --- | --- |
| Compilation/artifact generation | Code/toolchain identity, dtype/layout, shape parameters, C/V slots, channels/FIFO depth, block/sync contract | Calibration key and comparable objects | Index only, not duplicated descriptions |
| Compiler analysis | Proven RAW/WAR/WAW/explicit edges, branch/loop templates, common exits, unknown flags | Remaining-chain template | S does not scan DAG |
| Compiler analysis | FLOPs, logical bytes, workspace/reuse | Explain results and select calibration conditions | Not an initial score input |
| Offline diagnostics | Component windows, whole-task span, MIX start/end skew, actual block count | Cost ranges and instability | No |
| Offline plain timing | Device wall, effective O∪S, host wall, O/S spans | Establish real net benefit | Collected for testing, not online learning |
| Invocation/region entry | Actual shapes, blocks, branches, known loop bounds | Select profiles and instantiate templates | Constant integer work in O |
| Before task publication | Hint index, logical submission ordinal, full TaskId | Bind hint to instance | Yes, accounted as overhead |
| Normal S dispatch | Native legality plus at most eight hints | Bounded promotion | Yes; no new clocks, PMU, or cross-S snapshot |

Unknown aliases and data-dependent routing/loops do not become proven facts because one trace looks
regular. A diagnostic DAG checks the compiler analysis; it does not prove all-input dependencies.

## 4. Calibration unit and key

Calibrate the complete logical task under its native contract, not an operator/model name.
Keys include physical-card identity, chip/stepping, driver/CANN/PTO/compiler options, runtime/S configuration, callable/image and
kernel identity, slot combination, dtype/layout/stride, relevant shapes/scalars, and block count.
Initially require exact parameter matches: no interpolation or extrapolation to unseen shapes.
Record power/frequency settings and thermal background without changing system settings; identical
chip names do not justify pooling calibrations from different cards.

- Pure C/V: retain block windows and whole-task span at native parallelism.
- Multi-block: calibrate block counts actually encountered; single-block time times block count is not latency.
- Independent MIX: retain components but prefer measured whole-task span; max(component) is explanatory only.
- Communicating MIX: preserve C/V, FIFO, and signals together; never isolate a TPOP-waiting component.
- Internal channel cost is already in MIX cost; do not add a second estimated communication fee.

Aggregate invocation→session→profile. Sixty-four tasks/blocks in one invocation are not sixty-four
independent experiments. Pair MIX components per block only with reliable block_idx; otherwise use
whole-task span and component distributions.

## 5. Bounded collection protocol

Start with two exact parameter cells participating in real competition. Do not profile every kernel
or form a Cartesian product of all shapes/loads/knobs. Expand only after a benefit signal, initially
capping collection at twelve exact cells and reporting uncovered work.

Each pilot cell: three independent Worker sessions, two warmups plus eight plain timings per session,
then three level-1 diagnostic invocations in the same Worker, each with output checks.
A future collection driver must explicitly configure each invocation. Current SceneTest disables
device diagnostics for `--rounds > 1`; that CLI combination cannot supply multi-round swimlane data.

Match kernel artifacts, shapes, native block contracts, and S configuration across timing/diagnostics.
First profile only that family at native parallelism. For sensitive cells, add only representative C/V
coexecution from the original graph and rotating a larger working set to reduce reuse. Rotation does
not prove completely cold cache; do not reset the board/system to manufacture conditions.

Because i1 does not know actual cache residency, absorb measured condition differences into the range.
If priorities reverse across conditions, downgrade confidence or decline promotion instead of guessing
cache state online. Separate detailed S census, level-1 cost diagnostics, and plain timing calls.
Use PMU only to explain anomalies: PIPE first, MEMORY/L2 if needed. Current source skips PENDING
staging when PMU is active, so PMU latency is not ordinary Shared calibration cost. Without validated
counter units, requests are neither HBM bytes nor GB/s and are not score inputs.

Instrumented durations include probe/dispatch effects and are planning estimates, not pure arithmetic.
If probe effects can reverse ordering, reject the hint; do not subtract an arbitrary constant.
Plain full-call timing is the final criterion.

## 6. Turn samples into profiles

Per session compute median, P10/P90 task span and component distributions. Across sessions and measured
conditions save representative median M, minimum P10 L, and maximum P90 U. **[L,U] is an empirical
planning envelope, not a rigorous prediction interval or 95% confidence interval.**

Task cost D is first kernel start to last component end: it excludes ready wait before first start,
is not host/device wall, and includes inter-wave dispatch gaps in multi-wave tasks.
Save sample count, conditions, dispersion, diagnostic settings, and validity key. Missing records,
golden failure, identity mismatch, or clear drift invalidates a profile. Overlapping ranges retain FIFO;
do not manufacture distinction by forced categorization or unlimited resampling.

Pilot screens candidates only. Formal acceptance uses at least five independent sessions and twenty
post-warmup samples per session with interleaved paired controls and session-level confidence estimates.
If noise obscures benefit, mark unproven and stop at a pre-agreed budget.

Recalibrate when physical card, driver/toolchain, compute code, S configuration, or execution contract
changes: the old key misses and falls back, as do unseen shapes. DAG changes rebuild priority templates;
cost reuse requires the full validity key to remain matched. i1 has no periodic online learning and
cannot automatically detect load drift despite matching versions. Limited offline conditions improve
robustness, not eliminate this limitation; i2/i3 must validate later feedback separately.

## 7. Derive remaining-chain cost

For a proven region with comparable exits:

```text
R(v) = D(v) + max(R(u) for u in successors(v))
Leaf: R(v) = D(v)
```

Propagate L/M/U separately to R_L/R_M/R_U. This is a priority heuristic with planning ranges, not a
globally optimal schedule. Do not multiply by fanout or add all parallel branch durations. Multiply
remaining iterations only for proven serial cross-iteration dependencies. Remove an unknown common
tail only if it is proved identical; different unknown exits are not comparable.

MIX remains one node. Producer stores/consumer loads already measured are not charged again through
logical-byte edge estimates. Explicit communication tasks are nodes; unmodeled waits downgrade hints.
The compiler emits formulas/tables and O substitutes parameters; S never traverses the DAG backwards.

Quantize time using common q, rounding L down and U up; overflow becomes unknown. Choose q from the
largest applicable profile half-width (U-L)/2, convert to recorded device ticks, round up to a power
of two, minimum one tick, and freeze. This deliberately abandons unresolved fine distinctions;
ordinal short=1/medium=2/long=3 labels cannot be added as durations.

Example: remaining ranges [36,42] versus [10,14] µs support a longer-tail priority;
[18,40] versus [22,38] do not distinguish reliably and retain original order.

## 8. Current prototype metadata

The proposed 16 B/slot side table is replaced by a named 8 B `CoreTaskPriorityHint`
in `TaskPayload`, populated through `CoreTaskArgs` / `ArgWithDeps` on every payload
initialization, including unknown values. It carries uint16 downstream-tail bounds,
uint8 block-cost bounds, predecessor-delay category and comparison domain.
Domain zero is unknown; predecessor delay 255 prevents early promotion.

Layout assertions pin hint offset 568, existing predicate 576 and tensors 640,
unchanged payload size, 40 B descriptors and 64 B slot states. This uses a named
member, no raw padding writes and no additional side allocation. Hints are written
before native publication. Early selection checks full captured TaskId and moves
its parallel snapshot together with the captured entry. Submission order uses
monotonic local_id only within the same ring, never physical slot number.

## 9. Current ready/early and partial-work selection

Selection occurs after native batch pop and before native atomic block-range
claim, on both IDLE and PENDING paths. All experiment launches use sync_start=false;
optional sync-start admission is retained. Early dispatch is explicitly exercised.

Examine at most eight already-popped candidates, within the same ring/domain/lane
mask. Unknown or incompatible entries terminate the comparable prefix. Recompute
remaining=logical_block_num-next_block_idx on each pop; the native CAS remains
authoritative. Rank is downstream-tail interval plus ceil(remaining/P_ref) times
block-cost interval. Fixed topology references are 24 C, 48 V and 24 MIX on this
card, with no live queue ETA. A separate tail-only ablation sets the own-work
priority contribution to zero, without changing computation or admission.

Promote at most one candidate stably when its lower bound exceeds all crossed
upper bounds by more than one quantum, with a forward local ordinal limit of 32.
Early candidates additionally require current captured identity, STAGING state,
a known predecessor-delay category no larger than those crossed. This category
is an offline planning estimate, never proof that a producer has completed.
Native release and doorbells remain the execution gate.

Actual capacity is an admission guard, separate from the fixed rank reference.
MIX capacity counts whole clusters legal for the exact active mask. Cached empty
buckets must requeue just like the native uncached path. Already claimed, staged,
running or pending blocks are never moved/revoked. Only unclaimed remainder is
reconsidered; native staged-mask/CAS/release/ready-handoff mechanisms retain ownership.
Ready-before-early precedence, MIX reservations and cross-shape priority remain.
The ordinal window alone is not a starvation-freedom proof.

## 10. Worked example

Hypothetical values, excluding control overhead, not measured predictions. Assume this S has eight
idle C cores, other S threads have no available C, V is available, and the original batch contains:

| Task | Contract/cost assumption | Successor |
| --- | --- | --- |
| X, original head | Eight-block AIC, 12 µs/block | Leaf |
| Y | One-block AIC, 3 µs | V task Z, 30 µs |

FIFO assigns all eight C to X; Y starts around 12 µs, Z around 15 µs, completion around 45 µs.
With reliable longer-tail evidence, i1 starts Y on one C and seven X blocks on the others. At about
3 µs, Z and X's last block start; illustrative completion is around 33 µs. Benefit comes from first-wave
allocation and chain advancement, not exchanging two simultaneously published single-block tasks.
Actual concurrent claims, PENDING, O supply, and control costs must be checked experimentally.

## 11. Acceptance gates and attribution

| Gate | Required evidence |
| --- | --- |
| Opportunity | Recurring capacity competition; coverage and early-dispatch gap |
| Calibration | Stable cost order across sessions/limited conditions; unknown-shape fallback |
| Transport | Hints written/read but FIFO retained, quantifying O/S metadata cost |
| Selection cost | Compute candidate choice but preserve order in a development control |
| Real intervention | Non-FIFO candidate successfully claims/publishes blocks; record head delay |
| Correctness | Goldens, dependencies, complete blocks/components, MIX pairing, retirement, deadlock freedom |
| Net benefit | Plain device wall improves; report O∪S, host wall, memory, fallback regressions |

Match kernels, input, O submission program, blocks, and sync contracts. Verify loaded compute-entry
hashes; unexpected compute changes require a new control/calibration, not reuse of the old table.
Do not attribute an O rewrite's
benefit to S reordering. Development controls can be separate builds, not new permanent production knobs.
Calibrate kernels, choose policy on a selection set, then freeze and validate on held-out DAGs/inputs.
Unseen shapes test fallback first, not simultaneous tuning and claimed generalization.
Invalid metadata should select Shared before the hot task loop where possible; equal outputs alone
are insufficient if fallback retains overhead.

## 12. Proposed files, sequence, and outputs

First validate the complete frontend for the frozen compiler/runtime combination before implementing
compiler hints; i0 handwritten probes do not establish that integration. No runtime is modified here.

1. DFX census in `runtime/scheduler/scheduler_dispatch.cpp:348/524`.
2. New `examples/i1_calibration/` drivers/analysis using native Worker/diagnostic APIs.
3. Compiler `src/ir/transforms/derive_task_priority_hints_pass.cpp` after direction/conservative dependency
   analysis; read proved facts without changing dependencies, AUTO/MANUAL contracts, or kernels.
4. Compiler `src/codegen/orchestration/orchestration_task_dispatch.cpp` instantiates hints; runtime
   `runtime/orchestrator.cpp:709` area publishes them after auditing the complete publication path.
5. New runtime `runtime/scheduler/task_priority_hints.h` plus registration/arena/destruction ownership.
   Synchronize public interface, binding/Python descriptions, and ABI validation; never borrow padding
   from the 40 B TaskDescriptor.
6. Transport-only first, then bounded selection. Unit-check comparisons, barriers, overflow, ordinals,
   identities; board-check multi-block/MIX, over-capacity progress, sync bypass, retirement, full outputs.
7. Freeze calibration/rules before formal paired evaluation.

Deliver provenance, task templates, opportunity JSONL, raw profiles, calibration JSON, priority hints,
paired-results CSV, and all failures/fallbacks. Profiles contain costs; hints contain decisions.
Keep raw diagnostics separate from plain timing. No promised speedup percentage: stop S reordering
and retain Shared if coverage, stability, overhead, or formal net benefit fails.
