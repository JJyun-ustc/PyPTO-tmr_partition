#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export frozen models and phase-specific spans; never promote CPU labels to board admission."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def literal(value):
    value = float(value)
    if not np.isfinite(value):
        return "INFINITY" if value > 0 else "-INFINITY"
    return f"{value:.9e}f"


def array(values):
    return "{" + ",".join(literal(v) for v in values) + "}"


def export(models, output, span_path=None, gain_path=None, shadow_path=None):
    parameters = np.load(models / "native-weights.npy")
    if parameters.shape != (502,) or not np.isfinite(parameters).all():
        raise ValueError("weights format")
    summary = json.loads((models / "training-summary.json").read_text())
    spans = json.loads(span_path.read_text()) if span_path else {"rows": [], "source_kind": "missing"}
    gains = json.loads(gain_path.read_text()) if gain_path else {}
    shadow = json.loads(shadow_path.read_text()) if shadow_path else {}
    pairs = int(gains.get("valid_pairs", 0))
    periods = int(gains.get("paired_periods", 0))
    calibrated = (
        spans.get("source_kind") == "board_factual_proxy"
        and bool(spans["rows"])
        and gains.get("source_kind") == "board_action_pairs"
        and pairs >= 30
        and periods >= 6
    )
    aicpu = (
        shadow.get("platform") == "AICPU"
        and shadow.get("weights_sha256") == hashlib.sha256(parameters.tobytes()).hexdigest()
    )
    linear_admit = (
        calibrated
        and aicpu
        and summary.get("real_board_gain_labels", 0) > 0
        and summary.get("linear_quality_pass_on_cpu", False)
        and shadow.get("linear_incremental_p95_us", float("inf")) <= 1
    )
    qkv_admit = (
        calibrated
        and aicpu
        and summary.get("real_board_gain_labels", 0) > 0
        and summary.get("qkv_quality_pass_on_cpu", False)
        and shadow.get("qkv_incremental_p95_us", float("inf")) <= 1
    )
    header = (
        Path(__file__).resolve().parents[4] / "src/a2a3/runtime/tensormap_and_ringbuffer/runtime/streaming_action.h"
    )
    text = (
        header.read_text().split("#pragma once")[0]
        + '#pragma once\n#include "stream_policy.h"\nnamespace simpler::tmr {\n'
    )
    rows = sorted(spans["rows"], key=lambda x: (int(x["key"]), x["side"], x["kind"]))
    text += "inline constexpr StreamSpan STREAM_SPANS[]={\n"
    for row in rows:
        samples = np.array(row["samples_us"])
        if len(samples) != 16 or not np.isfinite(samples).all() or np.any(np.diff(samples) < 0):
            raise ValueError("span quantiles")
        text += (
            "{"
            + str(int(row["key"]))
            + "ULL,"
            + str(row["side"])
            + ","
            + str(row["kind"])
            + ","
            + array(samples)
            + "},\n"
        )
    if not rows:
        text += "{0,0,1,{}},\n"
    text += "};\ninline constexpr int STREAM_SPAN_COUNT=" + str(len(rows)) + ";\n"
    text += "inline constexpr int STREAM_GAIN_PAIRS=" + str(pairs) + ";\n"
    for name, value in [
        ("STREAM_OPTIMISM_US", gains.get("optimism_us", float("inf"))),
        ("STREAM_EXTRA_US", gains.get("extra_us", 0)),
    ]:
        text += "inline constexpr double " + name + "=" + literal(value if value is not None else float("inf")) + ";\n"
    text += "inline constexpr bool STREAM_BOARD_CALIBRATED=" + str(calibrated).lower() + ";\n"
    offset = 0
    parts = []
    for count in (84, 84, 84, 8, 8):
        parts.append(array(parameters[offset : offset + count]))
        offset += count
    for count, width in ((96, 12), (64, 8), (64, 8)):
        values = parameters[offset : offset + count].reshape(-1, width)
        offset += count
        parts.append("{" + ",".join(array(row) for row in values) + "}")
    parts.append(array(parameters[offset : offset + 8]))
    offset += 8
    parts.extend(literal(v) for v in parameters[offset : offset + 2])
    offset += 2
    assert offset == 502
    parts.extend((str(linear_admit).lower(), str(qkv_admit).lower()))
    text += (
        'inline constexpr const char STREAM_WEIGHTS_SHA[]="' + hashlib.sha256(parameters.tobytes()).hexdigest() + '";\n'
    )
    text += "inline constexpr StreamWeights STREAM_WEIGHTS={" + ",\n".join(parts) + "};\n} // namespace simpler::tmr\n"
    output.write_text(text)
    formatter = Path(sys.executable).parent / "clang-format"
    if formatter.exists():
        subprocess.run([str(formatter), "-i", str(output)], check=True)
    admission = {
        "source_kind": summary["label_kind"],
        "board_calibrated": calibrated,
        "valid_board_action_pairs": pairs,
        "paired_periods": periods,
        "linear_dispatch": linear_admit,
        "qkv_dispatch": qkv_admit,
        "weights_sha256": hashlib.sha256(parameters.tobytes()).hexdigest(),
        "reason": "CPU counterfactual quality and host shadow timings cannot admit real AICPU dispatch",
        "header_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (models / "export-admission.json").write_text(json.dumps(admission, indent=2))
    return admission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--gains", type=Path)
    parser.add_argument("--shadow", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.models, args.output, args.spans, args.gains, args.shadow), indent=2))


if __name__ == "__main__":
    main()
