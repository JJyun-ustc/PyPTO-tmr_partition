# i-series proposal: task structure first, coarse load feedback second

2026-12-07 update: i1 now adapts early/partial/PENDING on non-sync-start Shared. See [adaptation results](i1-early-partial-results.md) for implementation status; stage goals below are not completion claims.
Date: 2026-12-03. **Proposed design, not an implemented scheduler or a speedup claim.**
See [research.md](research.md) for the frozen baseline, sources, measurements, and limitations.
Previous experimental branches are excluded from the new baseline.

The [detailed i1 proposal](i1-detailed-plan.md) specifies collection, calibration, and bounded selection, narrowing eligibility and separating complementary-release priority as an ablation.

## 1. Objective and scope of decisions

Optimize end-to-end latency including orchestration, scheduling, metadata, and memory overhead.
Queue length, occupancy, and a predicted local optimum are diagnostic quantities, not objectives.

Keep native Shared physical allocation initially. Metadata selects the order of already legally ready
work within an existing claimed batch, rather than choosing a fixed cluster first.
Static ownership can reduce Shared resource utilization, and an S-thread ownership domain is not
necessarily a hardware cache-locality domain. With homogeneous groups and globally accessible data,
task type alone does not identify a better cluster. Optimize ordering and supply before placement
unless measured locality/service asymmetry justifies it. Keep native CoreTracker idle/pairing facts
required for correct dispatch; avoid the additional precise queue-state model.

Include pure AIC, pure AIV, 1C1V/1C2V MIX, ordinary multi-block tasks, and multi-block MIX.
Use a common task-level priority template with different resource contracts:

| Object | Useful structural information | Mandatory contract |
| --- | --- | --- |
| Single/multi-block AIC | Block count, per-block time band, downstream AIV demand | Original dependencies and block-claim protocol |
| Single/multi-block AIV | Vector/data preparation/reduction role, bytes, downstream AIC demand | Original dependencies and shared bandwidth constraints |
| MIX | Component time bands, channels, component release versus task completion | Physical pairing, shared argument ABI, cooperative signals |
| sync-start multi-block | Above plus synchronization requirement | Existing gang admission and barriers; no arbitrary splitting |

Ordinary multi-block work continues to use native range claims and execution waves.
Metadata is shared at task level rather than replicated per block.
Retiling, splitting cooperative MIX, or changing cooperative block count requires compiler-level
correctness and communication analysis; it is not an opportunistic S-thread action.

## 2. Compiler, orchestrator, and scheduler responsibilities

```mermaid
flowchart LR
 C[Compiler: legal dependency templates and resource/traffic formulas] --> O[Orchestrator: actual shapes, branches, instances and readiness]
 P[Offline calibration: component time bands and confidence] --> O
 O --> S[Shared: legal claims, native pairing and completion]
 S --> L[Local observer: progress, idle rounds and retirement pressure]
 L -->|Coarse expiring hint| S
 L -->|Next natural orchestration boundary| O
```

The compiler extracts stable structure; O instantiates invocation-specific parameters; S handles
currently legal work. Prefer parameterized task-family templates where provable, not another full
DAG construction and reverse traversal per invocation. Unknown aliases, branches, and dependencies
retain TensorMap handling with low-confidence hints. No new full-graph scans, coherent cross-S
snapshots, online finish-time simulation, or per-task host round trips.

## 3. Minimum metadata

Reuse func_id, full TaskId with invocation identity, LaunchSpec, argument directions, and tensor regions.
Put new immutable kernel/region summaries in a sidecar indexed through a stable identity; determine
whether a compact wire index is necessary only after the ABI design is reviewed.
Do not silently consume padding. Bind schema version, artifact hash, and lifetime to every summary.
Initial budgets: 32–64 B per kernel variant and, only if a new instance index is necessary, at most
8–16 B per task; prefer no new instance field. Validate hashes at registration, without string lookups
or hash reconstruction on the hot path. These are unverified budgets.
Index by callable/image identity plus func_id, not an assumption of globally unique function numbers.
Retain instance hints until native task retirement, not merely the FIN of one component.

| Information | Compiler | Orchestration | Calibration/runtime use |
| --- | --- | --- | --- |
| Resource/cooperation contract | C/V slots, channels, barriers, workspace | Actual block count and launch attributes | Native protocol remains authoritative |
| Work | FLOPs, logical bytes, tile/shape formulas | Actual dimensions and loop counts | Never equate logical bytes to HBM bytes |
| Component service bands | Kernel family and shape buckets | Select a matching bucket | Same-card short/medium/long ranges, uncertainty, unknown flag |
| Dependency urgency | Proven downstream structure and critical-chain template | Actual branch and instances | Soft priority only |
| Complementary-resource release | Producer/consumer resource roles | Instance-specific consumer category | Prefer predecessors that expose work for the other resource |
| Phase and reuse | Region/phase, producer-consumer relation, reuse group | Actual phase and view | Placement requires measured locality evidence |
| Memory lifetime | Scratch, aliases, retention relations | Actual allocations and retirement | Readiness is distinct from memory release |

Admission tiers: P0 reuses native correctness fields; P1 contains only the time band, criticality band,
complementary role, and confidence actually read by i1. FLOPs, full traffic formulas, reuse groups,
and detailed graph statistics remain P2 offline explanatory/calibration data initially, not duplicated
per task. P3 is per-S i2 observer state. Do not collect unused data per task for hypothetical future use.
If dynamic criticality needs a larger TaskDescriptor, first measure a metadata-transport-only control;
even an 8 B addition has ABI and bandwidth implications.

Exact duration, cache hits, contended HBM traffic, and dynamic routing distributions are not generally
compile-time facts. Start with a small interpretable band model, not the previous QKV neural model
or a large tuning campaign. Keys include chip, toolchain, kernel hash, dtype/layout, and shape bucket;
unmatched keys are unknown. Reuse routing statistics already produced on device; do not add a bulk
routing-table transfer for scheduling hints.

## 4. Priority metric and its rationale

For a proven static dependency template, compute offline or during template construction:

`rank(v) = service_band(v) + max(edge_band(v,u) + rank(u))`.

This borrows HEFT upward rank to recognize long downstream chains, not to predict exact online
completion. Template arithmetic uses representative costs in a common time quantum, not ordinal
short/medium/long category IDs. Lower confidence when uncertainty crosses a tier boundary; S reads
only the final quantized criticality tier. Independent MIX components suggest a maximum rather than a sum; cooperative pipelines
need their legal stage template or a calibrated whole-task range. Multi-block work and parallel span
must remain separate: block count alone is not duration.
Use `max(dependency-chain lower bound, C work/24, V work/48)` as an optimistic sanity bound on this
board; pairing, communication, and orchestration can increase actual time. It is not an exact predictor.

At S, compare only candidates already present in an existing batch and the same native admission tier:

1. Preserve native synchronization, MIX, and resource-admission rules.
2. Give bounded fairness promotion to sufficiently delayed work.
3. Compare critical-chain bands, then early release of complementary-resource consumers.
4. Use original FIFO for ties or insufficient confidence.

Use batch/claim progress for bounded aging where available, not a new timestamp read per task.
Priority applies before any block-range mutation; already claimed ranges cannot be reassigned by a hint.
Full TaskId/invocation identities and sidecar lifetime must survive ring-slot reuse correctly.

i1 changes ordering only inside an existing tier; native cross-shape admission precedence remains.
This limits opportunities but separates protocol risk from priority value. Measure candidate coverage;
do not add multiple-head peeking or hidden queues to increase it. If coverage is poor, separately
compare compiler/O ordering of proven legal chunks/pipeline stages as an alternative i1 implementation;
do not combine it with S reordering before attribution. Kernel fusion/retiling needs a separate compiler study. Very short tasks, unknown templates,
and tiny batches take Shared directly. Evaluate one small integer key per batch, not per block.
Use stable grouping into a fixed small number of buckets, targeting O(n+B) and local stack space,
not comparison sorting or heap allocation. Do not alter already staged early-dispatch work or gating.

Do not add time, queue length, and bytes in an arbitrary mixed-unit score. Bandwidth pressure is at most
a separately validated class hint. Judge measured net benefit: full Shared time minus full new-policy
time, with all control and metadata costs included.

## 5. Observer placement and cost

Accumulate local counts on existing S claim, completion, and no-progress paths.
No extra per-block AIC/AIV GM stores, MMIO polling, cross-S scans, or monitoring thread.
Target single-writer local state around one cache line per S and a compact atomic mailbox in its own
cache line. These are budgets requiring i2 measurement, not established zero-cost properties.

Observe time-band-weighted completed work, rounds with available C/V capacity but no legal work,
claim/no-progress outcomes, and retirement pressure already visible on native paths.
Raw task counts incorrectly equate tiny vector and long matrix work. A running core is not necessarily
a busy execution pipeline; cooperative channel waits are not useful arithmetic.

Sample every K existing events, initially considering K=64/128/256. Include no-progress events:
completion-only sampling becomes blind during stalls. If elapsed time is necessary, read the clock
only at coarse sampling points with bounded idle-path frequency. Phases shorter than the combined
observation and actuation delay remain static.

Mailboxes carry invocation epoch, sequence, pressure class, confidence, and expiry. S uses local
pressure; O reads hints at existing region/batch boundaries for future work. No coherent global
snapshot is required. Overlapping phases must not gain a new barrier for epoch alignment.
Stale, conflicting, or old-invocation hints fall back to static priorities without affecting correctness.

## 6. Feedback states and bounded actions

| State | Required combined evidence | Action |
| --- | --- | --- |
| Normal | No persistent imbalance | i1 priorities |
| CStarved | Idle C/no legal C work plus progress of its predecessor chains | Promote eligible AIV predecessors exposing C consumers |
| VStarved | Symmetric evidence | Promote eligible AIC predecessors exposing V consumers |
| ControlBound | Both supplies insufficient and O/control-progress evidence supports diagnosis | Reduce fragmented submission only where a legal O template allows; otherwise fall back |
| RetirePressure | Persistent existing retirement/capacity constraints | Prefer legal work completing retention chains; avoid expanding live state |
| MemorySuspect, optional | Offline coexecution evidence, matching task classes, sustained degradation | Bounded demotion of high-traffic candidates; disabled without evidence |

If predecessor evidence is unavailable cheaply, emit a low-confidence imbalance hint instead of
claiming causality. Simultaneous C/V starvation can indicate insufficient O supply, an inherently
serial DAG, retirement blockage, or bandwidth; idle counters alone cannot distinguish these.

Enter after H consecutive qualifying windows, exit with a lower threshold, and bound hold time,
action magnitude, and hint lifetime. Select H=2/3, K, and band boundaries using a small independent
calibration grid, then freeze them. Switch finite integer priority tables; no continuous PID tuning,
global token/CAS admission, or hard partitions initially. Enable feedback only for sufficiently long
phases where net benefit exceeds cost and false triggering is controlled.

## 7. Stages and stopping rules

| Version | Deliverable | Gate |
| --- | --- | --- |
| i0 | Clean Shared, frozen provenance, characterization | Correct outputs, unchanged sources; current results in research report |
| i1 | Sidecar and static dependency priority including ordinary multi-block/MIX | ABI, dependencies, pairing, retirement, candidate coverage, net benefit |
| i2 | Observer enabled without changing i1 choices | Target overhead upper confidence bound <0.5%; simplify/stop above 1% or instability |
| i3 | Hysteretic finite-state feedback | Benefit versus i1/i2 under phase changes; no sustained oscillation or starvation |
| i4, optional | Evidence-based data-locality hint | Establish exploitable locality on this chip first; evaluate separately |

Percentages are proposed engineering gates, not measurements; also report absolute microseconds.
The new compiler SHA and newer runtime SHA require full frontend integration validation; handwritten
probe success does not establish it. Freeze each stage separately. No i1–i4 policy is implemented here.

## 8. Full evaluation after review

- Structure: pure C/V, independent work, C→V, V→C, forks/joins, unbalanced MIX, cooperative-channel MIX,
  ordinary multi-block including more blocks than physical groups, barrier/sync-start contracts, dynamic-alias fallback.
- Work: short/medium/long; C:V service ratios 1:8, 1:2, 1:1, 2:1, 8:1; identical DAG with different
  submission orders to distinguish ordering benefits from physical placement.
- Data: footprints inside/outside cache, contiguous/indirect accesses, producer-consumer reuse;
  separate logical traffic from measured HBM traffic, isolated from coexecution calibration.
- Models: QKV projection chains, attention prefill/decode, routing-varying MoE/sparse tasks.
  QKV is one workload, not the metadata interface; hold out models and shapes from tuning.
- Load: steady state, phase transitions, short bursts, sustained skew. External interference requires
  a separate controlled experiment rather than accidental shared-card activity.
- Ablations: Shared, metadata transport only, critical chain only, complementary release, service bands,
  observer only, feedback; compare compiler/O legal ordering against S batch selection.

Require full-output goldens, complete task/block/component accounting, dependency ordering,
MIX pairing, progress beyond physical group count, retirement, and long-run deadlock checks.
Preserve full TaskId/invocation identities and validate fallback for unknown/stale metadata and lost observations.

Separate ordinary timing from diagnostic runs. Initially use at least five independent sessions,
20 post-warmup runs per session, paired randomized order and session-level confidence intervals;
confirm final sample size from variance. Check the noise floor first: inability to resolve the 0.5%
budget means unproven, not a pass from a point estimate. Expand samples only for candidates with a
clear benefit signal instead of indefinitely expanding an inconclusive matrix. Report device wall,
effective O∪S window, host wall, O/S spans,
p50/p95, peak memory, metadata bytes, hot-path instruction/clock-read counts, candidate coverage,
false triggers, and state transitions. Instrumented PMU/swimlane durations are not plain timings.

Match card, toolchain, kernel artifacts, inputs, O settings, and timing definitions across versions.
Do not pool old-card results or omit regressions. Retain Shared and stop adding complexity if there
is no reproducible net benefit.
