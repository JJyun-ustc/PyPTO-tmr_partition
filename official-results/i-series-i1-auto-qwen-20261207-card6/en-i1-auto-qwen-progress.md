# i1 automatic metadata and Qwen3-14B decode

Collected 2026-12-07; prototype validation and stop-condition closeout on 2026-12-08. i1 only.

New worktrees: `/data/i-series/i1-auto-runtime` and `/data/i-series/i1-auto-compiler`.
Evidence: `/data/i-series/results/i1-auto-qwen-20261207-card6`. Existing i0/i1 and old evidence are read-only, with protected content fingerprints saved.

Checkpoint A passed: independently built native runtime, full official 40-layer Qwen golden, twenty ordinary timing rounds and separate level-3 swimlane/dep-gen. The diagnostic contains 10,604 compute tasks and 19,208 components with no lost records. The forty dep-gen extension slots are not dropped records.

Checkpoint B passed: 96 CPU regression cases, 100,000 randomized selector safety checks, board MIX diagnostic and full hint-off Qwen golden. All 37 compute binary hashes match native. Excluding the first two ordinary rounds, native / hint-off median device wall is 35.770 / 35.962 ms (+0.54%). Each is one independent session; these are descriptive figures, not a paired benefit conclusion.

Checkpoint C's limited prototype is validated: 85 targeted and 176 related regressions passed, followed by two new complete default-pipeline/IR-dump integration cases. The static case adds only two automatic assignments and passes C++17 syntax compilation. Full Qwen metadata lowering/codegen succeeds, but 49 task/auxiliary sites, nine loops and 36 unresolved dependencies leave structural closure at `closed=0`; usable full Qwen-chain hints remain unsupported.

D collected three independent level-1 sessions and empirical L/M/U for 36 provisional tensor groups. Scalar/content guards are missing and the model is not frozen. The provisional observed-graph W32 enumeration contains 266,629 pairs and zero strict promotion signals; these are not actual pop opportunities.

This run closes under the requested low-proof-coverage/unseparable-interval stop conditions, preserving Shared. E was not run: no Route B/Route A hint-on board result or paired/bootstrap net-benefit conclusion exists. The complete automatic-hint objective remains unfinished. See [results](i1-auto-qwen-results.md) and [reproduction](i1-auto-qwen-reproduce.md).

Physical NPU6 / ACL0 is Ascend910B2. task-submit is absent: runs are serial and unlocked, not an exclusive-lease claim. Native attention extern sync-start admission remains mandatory and its priority hint will be skipped.
