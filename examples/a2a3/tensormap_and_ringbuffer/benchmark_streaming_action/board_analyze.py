#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Strict cold-log postprocessing; factual spans, paired gains and AICPU shadow stay separate."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

STAMP = re.compile(r"\d{4}-\d\d-\d\d-\d\d:\d\d:\d\d\.\d+\.\d+")
NUMBER = re.compile(r"(\w+)=([^ ]+)")


def fields(text):
    result = {}
    for key, value in NUMBER.findall(text):
        try:
            result[key] = int(value)
        except ValueError:
            try:
                result[key] = float(value)
            except ValueError:
                result[key] = value
    return result


def decode(folder):  # noqa: PLR0912
    # Device cold-log records are dispatched by their schema markers.
    manifest = json.loads((folder / "manifest.json").read_text())
    records = []
    for path in (folder / "ascend").rglob("*.log"):
        for line in path.read_text(errors="replace").splitlines():
            if "STREAM_" not in line and "QKV_R2_TASKS " not in line:
                continue
            stamp = STAMP.search(line)
            if stamp:
                records.append((stamp[0], line))
    runs, current = [], None
    for _, line in sorted(records):
        if "STREAM_RUN " in line:
            current = {
                "header": fields(line.split("STREAM_RUN ", 1)[1]),
                "tasks": {},
                "meta": {},
                "vis": {},
                "contexts": {},
                "features": {},
                "actions": [],
                "costs": [],
                "model": {},
            }
            runs.append(current)
        if current is None:
            continue
        if "QKV_R2_TASKS " in line:
            for raw in line.split("QKV_R2_TASKS ", 1)[1].strip().split(";"):
                if not raw:
                    continue
                values = raw.split(",")
                if len(values) != 35:
                    raise ValueError("task schema mismatch")
                row = [int(v) if i < 25 else float(v) for i, v in enumerate(values)]
                if row[0] in current["tasks"]:
                    raise ValueError("duplicated task trace")
                current["tasks"][row[0]] = row
        for marker, dest, index in (
            ("STREAM_TASK_META ", "meta", "task"),
            ("STREAM_VIS ", "vis", "task"),
            ("STREAM_ACTION_CONTEXT ", "contexts", "tick"),
        ):
            if marker in line:
                row = fields(line.split(marker, 1)[1])
                current[dest][row[index]] = row
        if "STREAM_FEATURE " in line:
            row = fields(line.split("STREAM_FEATURE ", 1)[1])
            vector = [float(x) for x in row["x"].split(",")]
            if len(vector) != 84 or not np.isfinite(vector).all():
                raise ValueError("feature schema")
            current["features"][row["tick"]] = vector
        for marker, dest in (("STREAM_ACTION ", "actions"), ("STREAM_POLICY_COST ", "costs")):
            if marker in line:
                current[dest].append(fields(line.split(marker, 1)[1]))
        if "STREAM_MODEL_INFO " in line:
            current["model"] = fields(line.split("STREAM_MODEL_INFO ", 1)[1])
    if len(runs) != len(manifest["schedule"]):
        raise ValueError("incomplete or interleaved device run logs")
    for run, schedule in zip(runs, manifest["schedule"]):
        run["schedule"] = schedule
        run["seq_len"] = manifest["seq_len"]
    return runs


def spans(runs):
    pools = defaultdict(list)
    for run in runs:
        if run["schedule"].get("warmup"):
            continue
        for task, row in run["tasks"].items():
            meta = run["meta"].get(task)
            if not meta or row[13] != 1 or row[18] not in (0, 1) or row[19] not in (1, 2, 3):
                continue
            start, fin = row[6], row[8]
            if not start or fin <= start:
                continue
            pools[meta["key"], row[18], row[19]].append((fin - start) / 50)
            # New idle work includes claim-to-doorbell service exactly once.
            claim = run["vis"].get(task, {}).get("claim", 0)
            if row[19] == 1 and claim and claim <= start:
                pools[meta["key"], row[18], 0].append((fin - claim) / 50)
    rows = [
        {
            "key": key,
            "side": side,
            "kind": kind,
            "n": len(values),
            "samples_us": np.quantile(values, np.linspace(0, 1, 16)).tolist(),
        }
        for (key, side, kind), values in sorted(pools.items())
        if len(values) >= 16
    ]
    if not rows:
        raise ValueError("no launch/side/proxy family has 16 factual observations")
    return {
        "source_kind": "board_factual_proxy",
        "tick_mhz": 50,
        "actual_start": "unavailable",
        "phase_kind": {
            "0": "idle claim-to-FIN",
            "1": "idle publication-to-FIN",
            "2": "pending promotion-to-FIN",
            "3": "doorbell-to-FIN",
        },
        "rows": rows,
    }


def intervention(run):
    actions = [a for a in run["actions"] if a["reason"] == 5]
    if len(actions) != 1:
        raise ValueError("expected exactly one forced action per launch")
    a = actions[0]
    context = run["contexts"][a["tick"]]
    ids = [a[k] for k in ("u", "v", "third")][: a["n"]]
    selected = ids[a["chosen"]]
    row, vis = run["tasks"][selected], run["vis"][selected]
    if row[20] != a["t"] or not vis["claim"] or vis["claim"] < a["tick"]:
        raise ValueError("forced candidate was claimed by another scheduler")
    endpoints = []
    if context["join_task"]:
        endpoints.append(run["tasks"][context["join_task"]][2])
    for i, task in enumerate(ids):
        if not (context["dominated"] & (1 << i)):
            endpoints.append(run["tasks"][task][8])
    if not endpoints or not all(endpoints):
        raise ValueError("missing observed action endpoint")
    key = (a["t"], a["side"], a["epoch"], *ids, context["context"], context["join_task"], context["dominated"])
    return key, a, context, (max(endpoints) - a["tick"]) / 50


def pairs(runs):
    grouped = defaultdict(dict)
    errors, labels, rejected = [], [], []
    for run in runs:
        schedule = run["schedule"]
        if schedule.get("warmup"):
            continue
        key = (schedule["period"], schedule["repeat"])
        grouped[key][schedule["mode"]] = run
    for key, modes in grouped.items():
        try:
            left, right = modes["force_default"], modes["force_alternative"]
            ka, a, _, m0 = intervention(left)
            kb, b, _, m1 = intervention(right)
            if ka != kb:
                raise ValueError("visible prepared states differ; not a paired action label")
            if a["chosen"] != 0 or b["chosen"] == 0:
                raise ValueError("forced intervention did not execute")
            observed = m0 - m1
            errors.append(max(0, a["gain"] - observed))
            # A common conservative gate covers both C endpoints and D joins.
            c0 = max(left["tasks"][a[k]][8] for k in ("u", "v", "third")[: a["n"]])
            c1 = max(right["tasks"][b[k]][8] for k in ("u", "v", "third")[: b["n"]])
            observed_c = (c0 - a["tick"] - c1 + b["tick"]) / 50
            ca = left["contexts"][a["tick"]]
            errors[-1] = max(errors[-1], ca["c_gain"] - observed_c)
            labels.append(
                {
                    "source_kind": "board_action_pair",
                    "period": key[0],
                    "repeat": key[1],
                    "run_group": f"period{key[0]}-repeat{key[1]}",
                    "seq_len": left["seq_len"],
                    "state_key": ka,
                    "features": left["features"][a["tick"]],
                    "analytic_gain_us": a["gain"],
                    "observed_gain_us": observed,
                    "residual_us": observed - a["gain"],
                    "a0_endpoint_us": m0,
                    "a1_endpoint_us": m1,
                }
            )
        except (ValueError, KeyError) as error:
            rejected.append({"period": key[0], "repeat": key[1], "reason": str(error)})
    periods = len({r["period"] for r in labels})
    return {
        "source_kind": "board_action_pairs",
        "valid_pairs": len(labels),
        "paired_periods": periods,
        "optimism_us": float(np.quantile(errors, 0.9)) if errors else None,
        "extra_us": 0,
        "extra_cost_scope": "common probe/model costs excluded; no extra commit mechanism",
        "admitted": len(labels) >= 30 and periods >= 6,
        "labels": labels,
        "rejected": rejected,
    }


def shadow(runs):
    samples, hashes = [], set()
    for run in runs:
        if run["schedule"].get("warmup") or run["schedule"]["mode"] != "shadow":
            continue
        hashes.add(str(run["model"].get("weights_sha", "")))
        samples.extend([r for r in run["costs"] if r["linear_ticks"] > 0 and r["qkv_ticks"] > 0])
    if len(hashes) != 1 or len(next(iter(hashes))) != 64 or len(samples) < 1000:
        raise ValueError("need >=1000 genuine AICPU shadow calls with one identified weight set")
    return {
        "platform": "AICPU",
        "weights_sha256": next(iter(hashes)),
        "n": len(samples),
        "linear_incremental_p95_us": float(np.quantile([r["linear_ticks"] / 50 for r in samples], 0.95)),
        "qkv_incremental_p95_us": float(np.quantile([r["qkv_ticks"] / 50 for r in samples], 0.95)),
        "scope": "normalization + inference + uncertainty gate; common feature capture measured in total ticks",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("spans", "pairs", "shadow"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"spans": spans, "pairs": pairs, "shadow": shadow}[args.phase](decode(args.input))
    args.output.write_text(json.dumps(result, indent=2))
    print(args.phase, args.output)


if __name__ == "__main__":
    main()
