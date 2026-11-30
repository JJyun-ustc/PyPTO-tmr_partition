#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serial real-board collection for span calibration, one-action interventions and shadow timing."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from run_interleaved import ROOT, cpu_configuration, parse_host, read_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("precal", "pairs", "shadow"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--card", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=3500)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "ascend").mkdir()
    path = ROOT / "examples/a2a3/tensormap_and_ringbuffer/benchmark_qkv/run_study.py"
    spec = importlib.util.spec_from_file_location("board_preflight", path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    before = baseline.fingerprint()
    rows = []
    for period in range(6):
        for repeat in range(2 if args.phase == "precal" else 21):
            modes = (
                ["shared"]
                if args.phase == "precal"
                else (["force_default", "force_alternative"] if args.phase == "pairs" else ["D", "shadow"])
            )
            if period % 2:
                modes = modes[::-1]
            for mode in modes:
                rows.append(
                    {"mode": mode, "period": period, "repeat": repeat, "warmup": repeat == 0, "ordinal": len(rows)}
                )
    manifest = {
        "phase": args.phase,
        "card": args.card,
        "cpu_configuration": cpu_configuration(),
        "seq_len": args.seq_len,
        "schedule": rows,
        "golden_ordinals": [],
        "hardware": baseline.preflight(args.card),
        "fingerprints": before,
    }
    if args.phase == "precal":
        manifest["profile_root"] = str(folder / "core_records")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    env = os.environ.copy()
    env.update(
        SIMPLER_TMR_QKV_TRACE="2" if args.phase != "shadow" else "1",
        ASCEND_PROCESS_LOG_PATH=str(folder / "ascend"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONPATH=f"{ROOT}/python:{ROOT}",
    )
    with (folder / "host.log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("run_interleaved.py")),
                "_worker",
                str(folder / "manifest.json"),
            ],
            env=env,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1800,
            check=False,
        )
    (folder / "exit.json").write_text(json.dumps({"returncode": result.returncode}))
    if result.returncode:
        raise RuntimeError(f"board phase failed; raw log {folder / 'host.log'}")
    if baseline.fingerprint() != before:
        raise ValueError("runtime changed during collection")
    samples = parse_host((folder / "host.log").read_text(), rows, require_timing=args.phase != "precal")
    actual = read_device(folder)
    if len(actual) != len(rows):
        raise ValueError("incomplete device launches")
    (folder / "samples.json").write_text(json.dumps(samples, indent=2))
    print(args.phase, len(samples), "completed")


if __name__ == "__main__":
    main()
