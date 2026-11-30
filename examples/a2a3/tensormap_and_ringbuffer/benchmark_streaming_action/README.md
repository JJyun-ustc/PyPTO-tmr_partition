# Streaming TMR experiments

The current implementation and measured CPU fallback results are documented in [English](../../../../docs/experiments/streaming-full-20261130.en.md) and [中文](../../../../docs/zh-cn/experiments/streaming-full-20261130.md). The November 27 results describe the earlier guarded implementation; they are not measurements of this revision.

Runtime modes: Shared 0; queue structure 7; analytical C 8; visible-join D 9; admitted linear E 10; admitted QKV F 11; one-intervention a0/a1 diagnostics 12/13; model shadow 14. Use `run_interleaved.py` for same-process Qwen policy switching and `summarize.py` for the frozen 12-period matrix. Detailed tracing is separate from ordinary timing.

`native_policy.cpp` builds the same C++ decision/model functions for CPU testing. `full_replay.py` replays the complete recorded Qwen graph through event prefixes; `full_learning.py` trains and evaluates both residual models; `export_full_models.py` freezes parameters with conservative board admission. `board_flow.py` and `board_analyze.py` collect and validate factual spans, matched interventions and AICPU shadow costs. CPU counterfactual labels never become board gain labels.

The reproducible command sequence and retained failure evidence are shipped with `results/streaming-full-20261130/REPRODUCE.md`. Ascend bootstrap currently fails before user tasks; output/KV golden and new device_wall results remain unavailable.
