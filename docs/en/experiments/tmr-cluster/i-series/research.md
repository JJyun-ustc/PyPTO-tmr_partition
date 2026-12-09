# i-series research: Shared, AIC/AIV/MIX, and scheduling metadata

Date: 2026-12-03. Scope: isolated environment, literature/source research, bounded characterization,
and a proposal for review. **No new scheduling policy or demonstrated policy speedup.**
See [plan.md](plan.md). Old experimental timings are not new-series evidence.

## 1. Frozen baseline and the meaning of non-sync-start

`/data/i-series` has an independent Git clone, venv, PTO-ISA checkout, and locally built artifacts.
Old implementations and existing result files are untouched. Runtime worktree: `/data/i-series/i0-shared`,
branch `i0-shared-20261203`.

| Component | Version/status |
| --- | --- |
| Community upstream runtime | `hw-native-sys/simpler`, `b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f` |
| Community upstream compiler source | `hw-native-sys/pypto`, `1a4dad161ff8b1baf911e09011c9377b0f9ea46c` |
| Compiler runtime gitlink | `459ce7c2f1951d654367ebdd613dd4a19c8b6dce`, different from the runtime above |
| PTO-ISA | `01439aa71c1affc1751d60efa55324978bcfc533` |
| Board | Physical NPU 3 / ACL logical 0, Ascend910B2, 24 AIC and 48 AIV |
| Software | CANN 9.0.0, npu-smi 26.1.1, Python 3.11, independent torch 2.5.1 |
| Platform configuration | `Ascend910B2.ini`: L2 201326592 B (192 MiB), not a private 192 MiB per core group |
| Built/checked | Native TMR a2a3 onboard runtime; unchanged source tree |
| Not validated | Full current-compiler-to-newest-runtime frontend integration; probes use handwritten orchestration |

Original Shared here means the frozen upstream native shared-ready-queue/claim policy without the
previous partition, multi-head comparison, QKV model, or inherited snapshot patches.
It includes subsequent upstream fixes and is not a binary reconstruction of the old historical SHA.
Do not calculate speedups by comparing old tables to this run.
`hw-native-sys` is a community upstream; Huawei/GitCode PyPTO is a separate implementation.

Current Shared **supports optional sync_start**. Ordinary LaunchSpec defaults to false and the
current compiler defaults `pl.spmd(..., sync_start=False)` to false.
The [mixed-kernel pass documentation](https://github.com/hw-native-sys/pypto/blob/1a4dad161ff8b1baf911e09011c9377b0f9ea46c/docs/en/dev/passes/26-expand_mixed_kernel.md)
separates C/V subslots of one task from multi-block synchronous admission.

Thus ordinary non-sync-start work runs directly on the newest native Shared baseline.
No evidence establishes a same-family version that removes the synchronization contract from every
task. Upstream handwritten cooperative Qwen code still explicitly requests it; disabling it would
require a separate correctness argument.
[LaunchSpec source](https://github.com/hw-native-sys/simpler/blob/b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f/src/a2a3/runtime/tensormap_and_ringbuffer/runtime/submit_types.h).

The separate O→S serial-start switch `SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE` is disabled in native logs.
It differs from task-level sync_start and MIX TPUSH/TPOP synchronization. Native Shared already has
resource-shape shared ready queues; this is part of the newly frozen upstream, not an assertion that
its queue topology is byte-identical to historical Shared.

## 2. Execution and interaction characteristics

| Object | Execution behavior | Implication |
| --- | --- | --- |
| AIC | Matrix execution plus data movement, scalar control, local storage | Type alone does not establish compute-bound behavior; tile, dtype, reuse, and duration matter |
| AIV | Elementwise work, reduction, gather, layout conversion; communication in some frameworks | Type alone does not establish bandwidth-bound behavior; indirect access and dependency waits matter |
| MIX | AIC plus one/two AIV instruction streams under a resource/cooperation contract | Model components, pairing, and channels; it is not a third compute engine |
| Multi-block | Task-level work potentially executed in waves | Separate total work from span and ordinary claims from synchronous gang admission |

Distinguish the physical 1C2V group, the groups owned by an S thread, an AICPU CPU cluster,
and a cache/storage domain. No evidence currently establishes that sharing an S ownership domain
necessarily improves L2 reuse.

Inter-task legality follows argument direction, tensor overlap, and explicit TaskId edges.
Priority cannot make an unfinished dependency legal. Inside cooperative MIX, TPUSH publishes data
and TPOP waits/consumes, with release rules depending on interface and architecture.
A2/A3 GM pipes differ from A5 on-chip paths; their costs are not interchangeable.
[PTO TPUSH documentation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TPUSH.md).

Shared distinguishes per-component/core completion from whole-task completion. A component can
release its core while the logical task still waits for the remaining components. Therefore a long-C,
short-V MIX does not necessarily reserve every resource until its last component ends; early V
completion also does not release the whole task's downstream dependencies.
Source: frozen `runtime/scheduler/scheduler_completion.cpp` and `scheduler_dispatch.cpp`.

## 3. Literature and transfer limits

Primary papers, author institutions, and upstream sources are used below. Recent preprints and
workshop work are not treated as established general performance guarantees. Paper speedups are
not estimates for this project.

| Source | Relevant mechanism | Lesson and boundary |
| --- | --- | --- |
| [HyperParallel-MoE, 2026 preprint](https://arxiv.org/html/2605.23764v1) | C/V tile taskflow, static ordering, event synchronization, AIV-driven communication | Compile stable structure; framework-specific A3/MoE results do not solve arbitrary dynamic aliases |
| [AscSpMM, 2026 preprint](https://arxiv.org/html/2611.11823v1) | AIV sparse preparation, AIC regular matrix work, double-slot ring pipeline | Metadata needs roles, sparsity distribution, and channel depth; 910B3 results do not calibrate this board |
| [TileMoE, VISA 2026 workshop](https://visaworkshop.github.io/2026/papers/VISA2026-04-P067-Zhang.pdf) | Stage-adaptive roles, ready/progress-based tile assignment, early accumulation | Supports phase/progress hints; A5 datapaths and EP configuration cannot become a 910B latency model |
| [HEFT/CPOP, 2002](https://ieeexplore.ieee.org/document/993206/) | Upward DAG rank, heterogeneous costs, critical paths | Borrow criticality, not a hot-path exact earliest-finish simulation |
| [PaRSEC, primary project/paper portal](https://icl.utk.edu/parsec/) | Compact parameterized DAG, distributed dependency queries | Templates plus parameters for regular families; unknown dynamic regions fall back |
| [StarPU, 2011](https://onlinelibrary.wiley.com/doi/10.1002/cpe.1631) | Data management and heterogeneous performance models | Models need applicability limits and training cost accounting; complex online choice is not automatically viable for tiny tasks |
| [FlashInfer, 2025](https://arxiv.org/html/2501.01005v1) | plan/run separation, current-length-based load mapping and reuse | Some metadata belongs to O; GPU/CTA costs do not transfer |
| [Roofline, 2009](https://dl.acm.org/doi/10.1145/1498765.1498785) | Arithmetic intensity and compute/bandwidth ceilings | Logical bytes differ from actual hierarchy traffic; not a task completion predictor |
| [Heartbeats control, CDC 2010](https://dspace.mit.edu/entities/publication/ca53469c-5cdd-47c9-bca3-f9f1b9c5111f) | Progress-rate observation and separated sensing/actuation | Coarse bounded feedback, not per-tile NPU control copied from a general model |

Design inference: move dependency, role, time-band, and exchange information to compilation/O where
possible, preserve Shared's dynamic allocation, and use local feedback only for sustained deviations.
Static information reduces decision cost but cannot know actual contention, routing, or every dynamic
dependency. i1–i3 must validate whether the inference produces net benefit.

## 4. Metadata production points

1. `ExpandMixedKernel` establishes C/V functions and shared ABI; explicit AIV splitting determines lanes/channels.
2. `MemoryReuse` / `AllocateMemoryAddr` provide scratch/layout constraints; FLOP and logical-byte formulas still need extraction.
3. `DeriveCallDirections` resolves read/write directions; optional `AutoDeriveTaskDependencies` conservatively derives provable edges.
4. O knows actual shape, loop count, branch, view, and TaskId; TensorMap builds actual edges/readiness.
5. S already owns CoreTracker and claim/completion/retirement facts for correctness. Do not duplicate them in a coherent cross-S snapshot.

The [dependency pass](https://github.com/hw-native-sys/pypto/blob/1a4dad161ff8b1baf911e09011c9377b0f9ea46c/docs/en/dev/passes/47-auto_derive_task_dependencies.md)
falls back for unknown alias/regions/control flow. It does not determine every dynamic DAG statically;
parameterized critical-chain templates in this proposal are not an existing implemented feature.

Missing span means missing the remaining serial dependency-chain work, not another queue-depth
sample or kernel duration. Two equally short ready tasks can lead respectively to a long serial tail
and a leaf; own-duration-only ranking misses the difference. Use coarse template-derived remaining
criticality where proven and unknown elsewhere, avoiding online whole-graph analysis.

## 5. Board characterization and measurement definitions

These are execution-contract observations, **not evaluation of a new policy or full model runs**.
The runtime is unchanged; external handwritten orchestration reuses frozen upstream matrix/vector kernels.
Each main case has 64 work items and 128×128 FP32 tiles. Ordinary probes use sync_start=false;
active outputs are NaN-poisoned and fully compared with a golden.

One GEMM tile has approximately 4.19 MFLOP and 192 KiB logical operand traffic; one add/mul tile
has 16K element operations and the same logical bytes. These are not measured HBM bytes/bandwidth.
Buffers are reused across rounds, allowing hot-cache effects. This study does not systematically sweep inside/outside-cache
footprints and does not cover sparse access or networking.

<!-- RESULTS_BEGIN -->
All nine main cases passed. Nine diagnostic calls validated **1,152 component windows**. Separate plain timing retained **45 samples and 18 warmups**, with output checks each round. Native log dropped/pending counts are zero.

| Case | Logical tasks | Plain device_wall p50 / p95 (µs) | Plain effective O∪S p50 (µs) |
| --- | ---: | ---: | ---: |
| aic_only | 64 | 530.20 / 575.82 | 146.70 |
| aiv_only | 64 | 525.68 / 565.11 | 153.26 |
| independent | 128 | 610.94 / 629.34 | 196.78 |
| dependency_chain | 128 | 606.48 / 620.50 | 186.18 |
| mixed_balanced | 64 | 588.84 / 608.27 | 159.86 |
| mixed_compute_tail | 64 | 587.04 / 606.30 | 183.48 |
| mixed_vector_tail | 64 | 591.60 / 609.93 | 169.24 |
| mixed_three_lanes | 64 | 582.24 / 618.43 | 177.48 |
| mixed_spare_vector | 128 | 619.94 / 629.82 | 205.92 |

Each plain statistic has only five samples from one session. p95 is small-sample linear interpolation,
not a stable tail-latency result. Cases differ in work/dependencies; the table is neither a speed ranking
nor a policy speedup. The probe prepares a uniform view/argument layout including unused branches;
its O overhead must not be generalized to real models.

Instrumented observations:

- Independent work has 128 tasks and no edges; C→V has 128 tasks and 64 TensorMap edges, all respecting
  producer-before-consumer timing. These are 64 independent chains; cross-chain C/V overlap remains possible.
- Equal 4/4 tile counts do not give equal MIX service: median C/V windows are 20.32/14.27 µs.
  Long-C/short-V (8/1) gives 32.24/4.33 µs; short-C/long-V (1/8) gives 6.69/20.01 µs.
  A single MIX label misses tail shape. These are not stable service-model calibrations.
- All 64 added standalone V tasks overlap same-group C using spare V1. No standalone reuse of the
  MIX-participating V0 before its corresponding C ended was observed. Spare-lane use and early-component
  reuse are distinct observations.
- Component end spread includes start skew, not just wasted idle time. Current windows do not isolate
  channel waits, movement, and arithmetic cycles.

### Additional PMU observations

Separate MEMORY(4) and L2_CACHE(8) calls of independent C/V work each saved 128 valid rows and passed
golden. Across 64 C tasks, main_read_req sums to 65888; across 64 V tasks it sums to 65984;
main_write_req is 32768 for each type. L1/UB request patterns differ, but both types issue main-memory
requests. These are native event counts, not bytes. Without verified request units/event coverage,
they cannot establish HBM GB/s. L2 hit/allocation counters are retained too; the two event groups
come from different invocations and cannot form an exact same-run bandwidth/hit-rate measurement.
No saturation, cache-capacity transition, or external-traffic sweep was performed; MemorySuspect
feedback has no admission evidence yet.

### Multi-block and communicating MIX

Upstream `spmd_multiblock_mix::Case1` passed: five tasks with 2/8/12/24/48 blocks, totaling
94 blocks and 282 component windows, with matching counts and golden. A 48-block task progresses
beyond the 24 physical groups. All five declare the same full INOUT tensor, producing four conservative
serial edges; this establishes progress in waves, not performance of concurrent independent large tasks.

Upstream `spmd_paged_attention::SmallCase1` passed too: batch=24, heads=16, context=8192, BF16,
one 24-block 1C2V MIX and 72 component windows, using existing upstream rtol/atol=1e-2.
Its source does not request sync_start. Three depth-two GM FIFO channels carry
`C:QK → V:softmax → C:PV → V:update` through TPUSH/TPOP. The diagnostic kernel window is
216.12 µs, not plain latency or pure arithmetic time.

This is a concrete communicating multi-block MIX that works without whole-task sync-start;
it does not authorize disabling admission synchronization for arbitrary global-barrier kernels.
Only outputs and component completeness were verified; individual channel waits, credits, and movement
cycles were not isolated.
[Frozen upstream example](https://github.com/hw-native-sys/simpler/tree/b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f/tests/st/a2a3/tensormap_and_ringbuffer/spmd_paged_attention).

<!-- RESULTS_END -->

Compile off-device, then invoke cases serially. Diagnostic calls collect level-1 chip swimlane and
DAG edges. Separate plain calls run seven rounds: two retained warmups and five descriptive samples.
No task-submit exists in this container; runs are serial without an allocator lock and record board
process state. This is not a system-wide exclusive allocation guarantee.

Align native device_wall spans by `(pid, invocation_id)`; Python/process elapsed time is not device
latency. The latest runtime deletes its default temporary log spool on exit, so explicitly prebind a
persistent native-host directory and check dropped/pending counts. The first smoke lacks complete
persistent timing and is excluded from timing summaries. Retain failed compilation API/import attempts,
excluded from measurements; these are not numerical board failures.

Swimlane windows are recorded kernel execution intervals, not instruction-pipeline utilization.
Compute cross-resource overlap through interval union/intersection, not summed core durations.
Never mix DFX durations into plain timing; do not convert PMU requests to GB/s without validated units.

## 6. Conclusions and unresolved questions

- A clean ordinary non-sync-start Shared environment is viable while necessary synchronization remains protected.
- Available structural facts justify trying low-cost dependency/role priorities before precise queue-state models.
- Inherited snapshots are unnecessary for this design: native protocols retain correctness; stale hints fall back.
- The value of S ordering depends on existing-batch candidate coverage and measured net benefit.
- Types and idle states alone cannot diagnose bandwidth or establish physical locality; target-machine evidence is needed.
- Proceed through i1 static metadata, i2 observer cost, i3 bounded feedback only after proposal review.

Raw evidence: `/data/i-series/results/i0-characterization-20261203-card3`.
A lightweight review copy and checksums are under repository `official-results/i-series-i0-20261203/`,
without SDK archives or proprietary binary packages.
