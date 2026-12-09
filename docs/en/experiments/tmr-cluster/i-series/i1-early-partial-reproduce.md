# Reproducing i1 early / partial adaptation

2026-12-07. See [results](i1-early-partial-results.md) for interpretation.

## Source and environment

Use clean `hw-native-sys/simpler@b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f`, the pinned PTO-ISA,
and Ascend910B2 with CANN 9.0.0 (physical 6 / container ACL 0, 24 C/48 V).
Verify the adjacent official-results/i-series-i1-20261207-card6/SHA256SUMS first.
Extract new-runtime-files.tar.gz into the runtime root, then apply runtime-tracked.patch.
The tracked patch deliberately does not contain untracked new files. Extract harness-sources.tar.gz into
/data/i-series; it contains examples/i1_early_partial and examples/i1_build_support.
SDK binaries are not redistributed. This machine has its private AICPU dependency at /data/i-series/sdk/aicpu-910b.

Keep native /data/i-series/i0-shared pristine and build i1 independently in /data/i-series/i1-priority,
each with a separate system-site-packages venv/PTO checkout/build. Never copy compiled artifacts between versions.
Both pip freeze lists are retained. Apart from editable paths, filelock differs (native 4.3.2 / i1 4.3.3);
all other entries match. filelock protects compilation caches and is outside device scheduling/measured chip.run.

Controllers explicitly bind these paths/card. Change constants and capability checks for another layout/card,
and use a new result root. Existing successes are skipped; existing failures stop execution. Old results are not reruns.

## Build

Create each venv and install the recorded development dependencies. The exact local i1 incremental build is:

```bash
cd /data/i-series/compiler-source
source .claude/skills/testing/load-env.sh
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAX_JOBS=2
export SIMPLER_BUILD_RUNTIMES=tensormap_and_ringbuffer
export PYTHONPATH=/data/i-series/examples/i1_build_support
/data/i-series/i1-priority/.venv/bin/python -m pip install --no-build-isolation \
  -e /data/i-series/i1-priority --config-settings=build.targets=build_package_a2a3
```

Build support limits child compiler CPU affinity/multiprocessing to two; it is not a production behavior gate.
The onboard controller removes that PYTHONPATH. Build native independently in its own worktree/venv.

## Correctness and calibration

Run the CPU MIX admission/dispatch diagnostics/early completion targets and standalone selector.
CMake must explicitly select the i1 venv Python3_EXECUTABLE rather than a system interpreter without simpler.
Exact red/green configure/build/run logs are preserved in raw-evidence.
Compile scene callables with Class.compile_chip_callable('a2a3') before device runs.
run_jobs.py performs real-chip/ini/idle checks, serial execution, per-job CANN/native logs, captures and exit records.
ASCEND_AICPU_PATH points to the private dependency. If task-submit exists, adapt to one case per submission as required;
it is absent here, so every command.json records unlocked execution with no claim of exclusive isolation.

1. run_jobs.py main executes smoke and three serialized calibration_sweep sessions.
2. analyze_calibration.py aggregates planning envelopes; emit_model.py generates calibration.h.
3. Recompile probe orchestration for each runtime (native uses the baseline no-op hint adapter).
4. Execute the seven final diagnostic cases separately with --enable-chip-swimlane 3 --enable-dep-gen.
   analyze_diagnostics.py checks full output, dependency order, actual claims and range conservation, retaining failures separately.
5. Run native TestSpmdMultiblockMix::Case1 and TestPagedAttentionUnrollTpushPop::SmallCase1;
   analyze_upstream.py verifies the no-hint protocol regressions.

Use one round for DFX: the existing framework disables device diagnostics for multiple rounds.
Freeze source/model/binary fingerprints before performance. Earlier calibration/initial/defective-fit-guard fingerprints
remain separate; they are not all the final runtime build.

## Ordinary timing

```bash
cd /data/i-series/compiler-source
source .claude/skills/testing/load-env.sh
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/run_performance.py
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/run_formal.py
/data/i-series/i1-priority/.venv/bin/python /data/i-series/examples/i1_early_partial/analyze_performance.py
```

cycle0 is pilot; cycles1..6 are formal. performance-protocol.json records the frozen matrix.
Each formal segment has twelve calls, the first two explicitly discarded as warmups. Align by pid/invocation_id and
segments.json; retain every value, never select the fastest cycle. A single Worker runs its cases sequentially.
Bootstrap units are independent paired cycles, not the 1,500 individual calls.
run_shortroot.py and analyze_performance.py performance-shortroot run a separate short-producer sensitivity pilot,
substituting already-profiled C8 repetitions without changing runtime/kernel/model. Never pool it with the primary cohort.

write_reports.py checks that all six formal cycles and 1,500 retained measurements exist before writing final bilingual reports.
Raw evidence includes commands, exits, board/ini, captures, logger status, CPU red/green logs, both failed board runs,
defective source and all phase fingerprints. Failed directories are never overwritten by successes.

## Separate successor-span correction cohort

The harness archive also contains examples/i1_span_fixed. It retains primitive costs and adds successor-block-specific
tail bounds in span-correction-model.json. Extra source fingerprints are in span-corrected-source-fingerprints.json;
this fixture is separate from the frozen primary runtime/probe and changes no runtime/compute kernel.
Precompile TestI1.compile_chip_callable('a2a3') from test_span_i1.py and test_span_native.py in their respective venvs.
test_successor_span.cpp fails against the original header and passes against the correction; both logs are retained.
run_span_corrected.py executes two diagnostics and six independent i1 processes. analyze_span_corrected.py compares
corrected versus original/FIFO/overlap/tail within each process (300 retained calls plus 60 warmups).
There is no new native baseline in this cohort; do not label its differences as native-paired gains.
Short-producer sensitivity uses the corrected fixture and adds one short-root MIX level-3 diagnostic after the pilot.
All three cohorts stay separate. The final report also compares active policies with overlap/no-promotion, not just FIFO.
