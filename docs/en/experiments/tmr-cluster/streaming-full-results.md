# Streaming TMR action scheduling — 2026-11-30

**Status: implementation, native CPU verification, complete-prefix replay and offline training completed. New board validation is blocked before user kernels; no new NPU performance result is claimed.**

Base runtime: `153ba8ae4c35e7748f5671ccbaacd16ad08cb0cf`; branch `experiment/streaming-full-20261130`. Target remains Qwen3-14B decode, batch 16, 40 layers, seq_len 3500, seed 1234; frozen held-out lengths 2250/5000. The full evidence is in `results/streaming-full-20261130`; commands are in its `REPRODUCE.md`.

## Result at a glance

| Evidence | Result |
|---|---|
| Host / AICPU / AICore build | Passed for a2a3; binaries and build configuration fingerprinted |
| Native C++ ownership/resource tests | 60 passed |
| Python reference/native/calibration/timing-label tests | 42 passed |
| Deterministic action fixtures | 6 cases × 6 periods × 20 repeats = 720, plus 36 retained warm-ups |
| Full original Qwen prefix CPU replay | All 11,166 tasks and 17,850 blocks completed under each of six policies; no duplicate block claims, dependency/resource overlap or nonempty exit queues |
| D candidate comparisons / usable joins | 2,995 / 1,441; overrides 0 |
| New Qwen output and all-layer KV golden | **Not run: Shared bootstrap fails before task execution** |
| New Shared/C/D device_wall median, p95, paired change | **Unavailable; n=0 for every policy** |
| Actual AICPU model shadow / real paired gain labels | **n=0 / n=0** |

The CPU replay has one deterministic completion value per policy: A Shared 33025.25 µs; B queue control, C analytical, D visible join, E shadow and F shadow all 32575.45 µs. These are **simulated endpoints, not device_wall samples**, and do not model pending/MMIO/S-service overhead or progress-dependent O submission. B changes queue ordering as well as queue operations; its difference from A cannot isolate queue instruction cost. D does not improve on C in this replay. The final replay derives all 24 physical group-to-side mappings from the recorded trace; earlier assumed-topology and incomplete-join probes are retained and explicitly excluded.

## What is implemented

An S compares actions only when its original CoreTracker exposes a real idle compatible slot. Normal, unclaimed single-block AIC/AIV tasks enter exactly one of three resource-specific logical queues. Producer-side lanes are observational soft hints, not a measured locality benefit or binding. Both sides can legally claim every soft lane. Queue-full fallback uses the neutral queue. Each pass compares at most three published heads, defaults to oldest ready/id, and retains the original queue-position/generation check and block-range claim. Multi-block, MIX, sync, strict placement, DUMMY and staging keep their original execution protocols.

C simulates both actions from one versioned resource snapshot and includes all displaced heads. D adds only successors submitted and completely registered before the captured epoch, with at most 128 predecessors. Unknown, registering, usable and budget/unreliable states are distinct. Committed running/pending work occupies each physical slot once; queued external join predecessors are deduplicated and replayed once through at most eight cohorts, updating calendars independently under each action. Compatible calendars include all 72 physical AIC/AIV slots and actual MIX/sync/pending occupancy. Unknown duration means unavailable capacity, not idle capacity. The local idle slot is confirmed by live execution state; dispatch still checks actual resources.

Resource summaries have version and sample time; missing or older than 5 µs defaults. Runtime spans are keyed by launch signature, side and timestamp family. New idle work uses claim→FIN; running work uses the matching idle-publication, pending-promotion or doorbell proxy→FIN distribution. Conditional remaining time uses only historical spans greater than elapsed time. All FIN values are AICPU-observed; actual device start is unavailable. Locality costs remain neutral until new paired board evidence is available. The 10 µs expiry removes only producer-location hints, never resource comparisons. A common conservative gain gate covers C and D, with ≥30 matched pairs across six periods, Q90 positive optimism error and δ=0.5 µs; a decision over 5 µs defaults. No calibrated board spans/gains are fabricated: the frozen header has zero spans/pairs and dispatch admission false.

Cold diagnostics include submission/registration/release, ready, publication, claim, dispatch, start proxy, observed FIN, physical group, producer/execution side, input-region hash, visible epoch/state, two-action endpoints/gain, feature vector and per-S decision/linear/QKV cost. FIN-edge records use per-thread storage. Hot paths do not print. Detailed trace is off for ordinary timings. Native invocation ids join asynchronous device_wall records to policy labels, avoiding print-order misattribution. Forced a0/a1 collection performs at most one intervention per launch; unmatched visible/resource contexts or lost claims are rejected, not used as causal labels.

## Offline training actually executed

19,200 historical board **span** observations remain separately labelled factual; they are from the old card/run and cannot calibrate the current board. The 9,600 two-action gain labels are explicitly **CPU counterfactuals**, never real board action pairs. A complete synthetic run is the split unit: train 5,760 rows/360 runs, validation 1,600/100, test 2,240/140. Graph template 5 and scale 1.5 are held out. Both actions reschedule releases and join ready from the same prepared state. Both models receive the same 84 values: 12 explicit features, eight 8-value event tokens and eight masks. Linear ridge is compared with a learned single-head, 8-dimensional Q/K/V residual model; one fixed training run, Adam .01, 200 epochs, no weight/grid search.

| Held-out CPU counterfactual metric | D analytical | E linear residual | F QKV residual |
|---|---:|---:|---:|
| Gain MAE (µs) | 2.7759 | 3.9622 | 31.5054 |
| Actual action-loss mean (µs) | 1.4287 | 2.0009 | 2.0316 |
| Actual action-loss p95 (µs) | 7.8615 | 9.2400 | 9.2400 |
| Alternative actions / 2,240 | 192 | 34 | 20 |

Action loss is the time lost relative to the better forced action in the CPU potential-outcome fixture. QKV is worse than linear and D; linear is worse than D. The learned models fail quality admission. Native/Python maximum absolute differences are 2.86e−6 µs (linear) and 2.29e−4 µs (QKV). Host CPU shadow p95 is 0.34/2.21 µs for linear/QKV over 6,720 calls; this **does not establish an AICPU budget**. Weights, normalization, split, predictions and worst cases are delivered. All 502 exported float values match the trained artifact bit-for-bit; SHA-256 `9de023e534993bf0923e00421db3897f2912b4b4b195342da64e11ad235320ab`. A second identical-seed execution reproduced the dataset, split, training history and weights bit-for-bit; it is a reproducibility check, not a model search. E/F stay disabled. A separate CLI accepts genuine matched board pairs with complete-run splitting and held-out seq_len 5000 once those data exist.

## Board blocker and next evidence

The visible board is physical card 1 / ACL logical 0, Ascend910B2, CANN 9.0.0. Previous November 27 results used card 3 and are not pooled. Unchanged original Shared, normalized-CANN retry and the latest binary all fail `worker.init()` with 507018 before the first task. The device loader reports:

`libaicpu_processer.so: undefined symbol: DynTileFwkKernelServerInit`

Raw evidence is retained in `initial-calibration`, `initial-calibration-env-retry` and `final-board-probe`. No driver/system-library mutation was performed. The 4 KiB/64 KiB/1 MiB locality microbenchmarks, handoff decomposition, new on-board diamonds/MIX/sync goldens, real gain calibration, AICPU shadow and the 12×(1+5) formal matrix remain unmeasured. Existing board fixtures and new collection/postprocessing commands are delivered; this is a CPU fallback delivery, not a completed board-performance study.

The highest-value next experiment is a matched, controlled a0/a1 test of a visible high-fanin join after repairing the board AICPU loader. The CPU chain now reaches these joins, but does not yet show C→D action changes on full Qwen. Establish a repeatable net gain there before spending more effort on QKV training.


[Reproduction](streaming-full-reproduce.md) · [Raw archive](../../../../official-results/streaming-full-20261130/raw-evidence.tar.gz) · [Publication manifest](../../../../official-results/streaming-full-20261130/publication-manifest.json)
