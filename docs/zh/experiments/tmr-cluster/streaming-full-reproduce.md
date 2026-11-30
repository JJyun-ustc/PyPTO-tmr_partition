The runtime submodule already contains this revision. Apply the archived patch only when starting from the stated base commit.

# Reproduction

Run at the **runtime** root on branch `experiment/streaming-full-20261130`, based on `153ba8ae4c35e7748f5671ccbaacd16ad08cb0cf`. `runtime-and-tests.patch` applies to that base. The publication repository contains this runtime as a submodule; do not build at its parent root.

Original raw inputs are immutable November 27 artifacts: `results/streaming-action-20261127/visibility-v2/shared/full-prefix` and `results/streaming-action-20261127/qwen-core-calibration`. In a clean checkout, obtain `official-results/streaming-action-20261127/raw-evidence.tar.gz` from the publication repository and extract its payload under the runtime `results/streaming-action-20261127`. Inspect the tar member prefix first; do not accidentally create two nested experiment directories. Keep original and new results separate. All output arguments below must point to **new** directories.

## Build and CPU validation

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --no-build-isolation --no-deps -e . --config-settings=build.targets=_task_interface
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
TASK_STREAM_TOOLS=examples/a2a3/tensormap_and_ringbuffer/benchmark_streaming_action
TASK_STREAM_OUT=results/streaming-full-reproduction
mkdir -p "$TASK_STREAM_OUT"
cmake -S tests/ut/cpp -B tests/ut/cpp/build
cmake --build tests/ut/cpp/build --target test_a2a3_tmr_scheduler_state --parallel 2
tests/ut/cpp/build/test_a2a3_tmr_scheduler_state
python -m unittest discover -s "$TASK_STREAM_TOOLS" -p 'test_*.py'
g++ -std=c++17 -O2 -shared -fPIC \
  -I src/a2a3/runtime/tensormap_and_ringbuffer/runtime \
  "$TASK_STREAM_TOOLS/native_policy.cpp" -o "$TASK_STREAM_OUT/native_policy.so"
python "$TASK_STREAM_TOOLS/cpu_cases.py" --library "$TASK_STREAM_OUT/native_policy.so" --output "$TASK_STREAM_OUT/cases"
python "$TASK_STREAM_TOOLS/full_learning.py" \
  --factual results/streaming-action-20261127/qwen-core-calibration \
  --library "$TASK_STREAM_OUT/native_policy.so" --output "$TASK_STREAM_OUT/models"
python "$TASK_STREAM_TOOLS/full_replay.py" \
  --trace results/streaming-action-20261127/visibility-v2/shared/full-prefix \
  --profiles results/streaming-action-20261127/qwen-core-calibration \
  --library "$TASK_STREAM_OUT/native_policy.so" --models "$TASK_STREAM_OUT/models" \
  --output "$TASK_STREAM_OUT/full-prefix"
```

These are CPU correctness/replay/training results. They do not execute Qwen numerical kernels and cannot validate its output/KV cache. `training-summary.json` distinguishes factual spans from counterfactual action gains. Never use CPU durations to admit board dispatch.

## Board pipeline after repairing the loader

The current host exposes physical **card 1 / ACL logical device 0**, Ascend910B2, CANN 9.0.0. It fails in Shared bootstrap with missing `DynTileFwkKernelServerInit` and error 507018. This must be fixed in the driver/device AICPU runtime installation before the following can generate data. No card reset/library replacement is part of this experiment. `environment.json` and `final-board-probe` contain the actual failure and topology evidence.

The runners query the **requested card** and validate its CANN SoC map before launching. The repository shell precheck assumes card 0; do not use its failure on a hidden card as evidence that card 1 is the wrong silicon. Use the `task-submit --device 1 --run '...'` wrapper for **every card-using command** when available; it was absent on this host. Preserve the same CPU affinity and the two-thread limits across policies. Confirm your own physical/ACL mapping before reusing card numbers.

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
# Rebuild host and AICPU together after changing metadata or frozen tables.
python -c 'import multiprocessing,runpy,sys; multiprocessing.cpu_count=lambda:2;sys.argv=["simpler_setup/build_runtimes.py","--platforms","a2a3"];runpy.run_path(sys.argv[0],run_name="__main__")'
python "$TASK_STREAM_TOOLS/board_flow.py" precal --card 1 --output "$TASK_STREAM_OUT/precal"
python "$TASK_STREAM_TOOLS/board_analyze.py" spans --input "$TASK_STREAM_OUT/precal" --output "$TASK_STREAM_OUT/spans.json"
python "$TASK_STREAM_TOOLS/export_full_models.py" --models "$TASK_STREAM_OUT/models" \
  --spans "$TASK_STREAM_OUT/spans.json" \
  --output src/a2a3/runtime/tensormap_and_ringbuffer/runtime/stream_calibration.h
# Rebuild with the command above, then collect forced diagnostic actions.
python "$TASK_STREAM_TOOLS/board_flow.py" pairs --card 1 --output "$TASK_STREAM_OUT/pairs-3500"
python "$TASK_STREAM_TOOLS/board_analyze.py" pairs --input "$TASK_STREAM_OUT/pairs-3500" --output "$TASK_STREAM_OUT/gains-3500.json"
```

`precal` retains six periods of one warm-up and one fully profiled Qwen run each. Span bins require ≥16 observations per launch/side/proxy family; missing bins remain unavailable. `pairs` retains six periods × two actions × (one warm-up + 20 repeats). It forces only the first valid multi-head opportunity in each launch. Matching includes candidate ids, side/S, visible epoch, join and a resource-context fingerprint. Natural runs may yield few matched states; rejected contexts are not causal labels. **If fewer than 30 accepted pairs or fewer than six paired periods exist, calibration stays disabled.** Use the controlled diamond/chain fixtures to establish prepared-state reproducibility rather than relaxing matching. Cross-S clock comparability and proxy causality must be checked on the repaired board before interpreting paired segments; current data cannot establish them.

Existing focused scene runners:

```bash
python "$TASK_STREAM_TOOLS/run_scene.py" "$TASK_STREAM_TOOLS/test_diamond.py" --mode 9 --output "$TASK_STREAM_OUT/diamond"
python "$TASK_STREAM_TOOLS/check_diamond.py" "$TASK_STREAM_OUT/diamond"
python examples/a2a3/tensormap_and_ringbuffer/benchmark_qkv/run_regressions.py \
  --mode 9 --trace 0 --card 1 --output "$TASK_STREAM_OUT/ownership-mix-sync"
python "$TASK_STREAM_TOOLS/run_scene.py" "$TASK_STREAM_TOOLS/test_calibration.py" --mode 0 --output "$TASK_STREAM_OUT/locality"
python "$TASK_STREAM_TOOLS/analyze.py" calibration "$TASK_STREAM_OUT/locality"
```

This revision leaves locality neutral. A custom reuse microbenchmark alone cannot establish Qwen consumer locality; separate control-handoff latency from slot waiting and match physical groups. Actual-start unavailable remains explicitly labelled as a proxy. No current-board locality/handoff cost has been filled from historical or CPU data.

Freeze the accepted factual span/gain tables, then rebuild; diagnostic shadow is separate from ordinary timing:

```bash
python "$TASK_STREAM_TOOLS/export_full_models.py" --models "$TASK_STREAM_OUT/models" \
  --spans "$TASK_STREAM_OUT/spans.json" --gains "$TASK_STREAM_OUT/gains-3500.json" \
  --output src/a2a3/runtime/tensormap_and_ringbuffer/runtime/stream_calibration.h
# Rebuild before running this phase.
python "$TASK_STREAM_TOOLS/board_flow.py" shadow --card 1 --output "$TASK_STREAM_OUT/shadow"
python "$TASK_STREAM_TOOLS/board_analyze.py" shadow --input "$TASK_STREAM_OUT/shadow" --output "$TASK_STREAM_OUT/shadow.json"
```

The exporter requires actual board action labels, held-out quality and matching-weight AICPU incremental p95 ≤1 µs before admitting E/F. The delivered CPU models fail quality, so **do not add E/F to formal dispatch**. For a later genuine-board training run, collect accepted pairs at 2250/3500/5000 (`board_flow.py pairs --seq-len ...`), fit span bins for those launches, then:

```bash
python "$TASK_STREAM_TOOLS/full_learning.py" --paired "$TASK_STREAM_OUT/gains-2250.json" \
  "$TASK_STREAM_OUT/gains-3500.json" "$TASK_STREAM_OUT/gains-5000.json" \
  --library "$TASK_STREAM_OUT/native_policy.so" --output "$TASK_STREAM_OUT/board-models"
```

The board-pair trainer holds out seq_len 5000 plus complete period-5 runs, uses period 4 for validation, and refuses insufficient or duplicated run groups. Re-export weights, rebuild and rerun AICPU shadow with the new weight hash. It must not reuse a shadow receipt for different weights. This future data collection has **not** occurred.

## Golden, pilot and formal A–D

After all calibrations/parameters are frozen, rebuild and run the same binary for A/B/C/D. Golden poisons current output rows, checks model output and both full cache tensors across 40 layers. Kernel fingerprint collection requires all 37 loaded compute entries. Formal refuses failed/stale/missing golden or pilot evidence, differing source/binary fingerprints, card/input mismatch, or uncalibrated C/D. Model policies additionally require a matching `--admission` receipt. Run the following for each of 3500, 2250 and 5000, without changing tables between loads:

```bash
for TASK_STREAM_SEQ in 3500 2250 5000; do
  python "$TASK_STREAM_TOOLS/run_interleaved.py" golden --card 1 --seq-len "$TASK_STREAM_SEQ" --output "$TASK_STREAM_OUT/golden-$TASK_STREAM_SEQ"
  python "$TASK_STREAM_TOOLS/run_interleaved.py" pilot --card 1 --seq-len "$TASK_STREAM_SEQ" --output "$TASK_STREAM_OUT/pilot-$TASK_STREAM_SEQ"
  python "$TASK_STREAM_TOOLS/run_interleaved.py" formal --card 1 --seq-len "$TASK_STREAM_SEQ" \
    --golden-results "$TASK_STREAM_OUT/golden-$TASK_STREAM_SEQ" \
    --pilot-results "$TASK_STREAM_OUT/pilot-$TASK_STREAM_SEQ" \
    --output "$TASK_STREAM_OUT/formal-$TASK_STREAM_SEQ"
  python "$TASK_STREAM_TOOLS/summarize.py" "$TASK_STREAM_OUT/formal-$TASK_STREAM_SEQ"
done
```

The default frozen sample count is 12 interleaved periods × each policy's (one retained warm-up + five ordinary samples), 60 formal samples/policy/load, NumPy linear p95 and 10,000 bootstrap resamples of paired period medians. Do not adjust samples/weights after seeing formal results. Detailed diagnostics/profiling have no place in these samples. `samples.json`, manifests, host/device logs, all first rounds, exit codes, kernel fingerprints and paired intervals are retained. No new formal sample exists in the delivered November 30 result.
