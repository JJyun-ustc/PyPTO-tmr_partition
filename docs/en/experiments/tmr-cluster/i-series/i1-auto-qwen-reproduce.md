# Reproducing the i1 automatic-hint / Qwen checkpoints

Evidence root: `/data/i-series/results/i1-auto-qwen-20261207-card6`.
See [results](i1-auto-qwen-results.md) and [progress](i1-auto-qwen-progress.md).
Unperformed hint-on/Route A stages must not be reported as reproduced.

## Sources and environment

| Item | Location / identity |
| --- | --- |
| Native source | simpler `b830d6640f2ef31b4df3e5931051f7e0eb4a8f1f` |
| New runtime | `/data/i-series/i1-auto-runtime`, branch `i1-auto-runtime-20261207` |
| New compiler | `/data/i-series/i1-auto-compiler`, branch `i1-auto-compiler-20261207` |
| Compiler base | `1a4dad161ff8b1baf911e09011c9377b0f9ea46c` |
| Native SDK | Independent native wheel installed in the new runtime `.venv` |
| Hint SDK | Independent hint wheel installed in `build/hint-venv` |
| Board | Physical6 / ACL0, 910B2, 24 AIC / 48 AIV |
| CANN / npu-smi | 9.0.0 / 26.1.1 |
| Native PTO ISA | `01439aa71c1affc1751d60efa55324978bcfc533` |
| Compiler PTOAS | Fresh 0.79 installation; wheel SHA checked against `toolchain/versions.env` |

The compiler base gitlink is runtime `459ce7c2...`; successful Python imports do
not establish alignment with b830+i1. Route A board execution is unperformed,
and regenerated kernels are not pooled with the original harvest. pypto-lib
was fetched and pinned to harvest source `45be52c1` for the new metadata/compiler
audit, not to reuse historical binaries.

All builds occur in the new worktrees; no old worktree `.so` is copied.
Toolchain paths, installation logs and loaded-module locations remain in
`compile/` and per-case `native/loaded.json`. `simpler==0.1.0` alone does not
distinguish native and hint-capable SDKs.

## Recollecting in the existing environment

Always select a **new** evidence directory, never the frozen run or old i1
directory. Check for board users first. If `task-submit` has since become
available, use its single-case submission procedure. It was absent for this
cohort, so every invocation records unlocked execution. The controller performs
uncached architecture and HBM/process checks before each device case.

```bash
cd /data/i-series/i1-auto-compiler
source .claude/skills/testing/load-env.sh
source /usr/local/Ascend/cann-9.0.0/set_env.sh
export PYTHONDONTWRITEBYTECODE=1
```

Use the two independently built SDKs already preserved. This changes the
experiment destination, not scheduling behavior:

```python
import sys
from pathlib import Path

scripts = Path('/data/i-series/i1-auto-runtime/examples/i1_auto_qwen_calibration')
sys.path.insert(0, str(scripts))
import run_baseline as r

r.ROOT = Path('/data/i-series/results/i1-auto-qwen-reproduce-card6')
assert not r.ROOT.exists()
r.run('baseline/golden', ['--rounds', '1'])
r.run('baseline/timing', ['--rounds', '20', '--skip-golden'])
r.run('diagnostic/native', ['--rounds', '1', '--enable-chip-swimlane', '3', '--enable-dep-gen'])
hint_python = r.RUNTIME / 'build/hint-venv/bin/python'
r.run('baseline/hint-off-golden', ['--rounds', '1'], python=hint_python, stage='hint-off domain0')
r.run('baseline/hint-off-timing', ['--rounds', '20', '--skip-golden'], python=hint_python, stage='hint-off domain0')
for session in range(1, 4):
    r.run(f'calibration/session-{session}',
          ['--rounds', '1', '--skip-golden', '--enable-chip-swimlane', '1'])
```

Each call starts a fresh process and uploads one fixture, retaining its command,
board state, exit code, logs and newly exported outputs. Official defaults are
B16, seq=3500, forty layers, seed=1234. An existing successful `exit.json` causes
a resume skip, not an independent repetition. Failed cases are not automatically
overwritten; use a fresh root and case name for recollection.

Verify actual installed artifacts and all 37 loaded compute hashes. pip can
skip a same-version wheel: this cohort force-reinstalled the hint wheel with
`--force-reinstall --no-deps`, checked actual AICPU/AICore/host identities and
only then ran board checkpoint B.

## Analysis entry points

All scripts live in the new runtime `examples/i1_auto_qwen_calibration/`:

| Script | Purpose |
| --- | --- |
| `run_baseline.py` | Isolated A cases, precheck, commands/logs/capture retention |
| `run_hint_off.py` | B compile/MIX/golden/ordinary timing |
| `run_calibration.py` | Three level-1 captures, gated by A/B checkpoint state |
| `analyze_baseline.py` | STRACE invocation grouping, 37 hashes, twenty-round metrics |
| `analyze_calibration.py` | Task/component/per-core checks and provisional P10/M/P90 |
| `analyze_rank_feasibility.py` | Offline observed-graph sensitivity; not static proof or real pop coverage |
| `audit_compiler_qwen.py` | Meta-tensor compiler audit, without fixture allocation or board execution |
| `validate_compiler_smoke.py` | Synthetic static case: only hint assignments change; C++17 syntax compilation |

For a different root, set `run_baseline.ROOT` in the same process before invoking
analyzers with `runpy`; otherwise they read the default frozen directory.
Diagnostic device wall is not ordinary performance. The cost CSV is only a
readable provisional grouping; exact keys/guards and freeze status govern model use.

## Compiler validation

```bash
cd /data/i-series/i1-auto-compiler
source .claude/skills/testing/load-env.sh
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/cmake --build build --parallel "$PYPTO_BUILD_JOBS"
PYTHONPATH="$PWD/python" .venv/bin/python -m pytest \
  tests/ut/ir/transforms/test_derive_task_priority_hints.py \
  tests/ut/ir/transforms/test_pass_manager.py \
  tests/ut/ir/transforms/test_pass_pipeline.py \
  -n "$PYPTO_TEST_JOBS" -q
```

The new pass follows `LegalizeGraphBoundary` and precedes
`MaterializeRuntimeScopes`, after directions/dependencies. Static call-site
counts are not the 10,604 executed tasks or real pop counts. Cost keys must be
captured at this pass boundary; later lowering options and final kernel hashes
must also bind the calibration manifest.

The full Qwen metadata audit consumes twenty descriptors from
`compile/qwen-input-metadata.json`, derived from this cohort's native SDK
`param_specs()`. Torch meta tensors carry shape/dtype, allocate no real 38 GiB
fixture, and establish neither numerical correctness nor performance.

The successful audit explicitly sets the existing PTO ISA path setting. When it
is empty, upstream can mistake the working directory's `include` for an extern
kernel's relative include. The initial failed audit log is retained.

```bash
export PTO_ISA_ROOT=/data/i-series/i1-auto-runtime/build/pto-isa
PYTHONPATH="$PWD/python" .venv/bin/python \
  /data/i-series/i1-auto-runtime/examples/i1_auto_qwen_calibration/audit_compiler_qwen.py \
  --lib-root "$PWD/build/pypto-lib" \
  --metadata /data/i-series/results/i1-auto-qwen-20261207-card6/compile/qwen-input-metadata.json \
  --output /data/i-series/results/i1-auto-qwen-reproduce-card6/compile/qwen-metadata-audit
```

This produces new specialized/lowered IR, orchestration C++ and a structural
proof summary. These artifacts use compiler `1a4dad16 + this patch`; costs and
performance from the d643 harvest are not transferred.

## Unperformed paths

There is no validated Route B/Route A hint-on reproduction command: these stages
have not completed. Provisional statistics are not injected, the diagnostic graph
is not treated as static proof, and no paired/bootstrap result is fabricated.
A restarted effort must first supply proof and cost guards, freeze matching
artifacts/model/parameters, then open a new paired cohort with one process per
case and diagnostics separated from performance.
