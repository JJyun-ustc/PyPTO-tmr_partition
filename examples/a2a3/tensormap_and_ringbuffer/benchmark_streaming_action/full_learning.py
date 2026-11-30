#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU counterfactual gain-residual training with factual span data kept separate."""

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from native import NativePolicy
from torch import nn

SEED = 20261130


def load_factual(folder, output):
    rows = []
    pools = defaultdict(list)
    for path in sorted(folder.glob("period*/labelled.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["warmup"] or row["kernel"] not in (31, 32, 33, 34):
                continue
            if row["proxy_kind"] != 7 or row["blocks"] != 1:
                raise ValueError("factual timing family")
            duration = (row["aicore_end"] - row["aicore_start"]) / 50
            factual = {
                "kind": "board_factual_span",
                "period": row["period"],
                "run": row["ordinal"],
                "layer": row["layer"],
                "kernel": row["kernel"],
                "side": row["actual_side"],
                "duration_us": duration,
            }
            rows.append(factual)
            group = "train" if row["period"] < 4 else ("validation" if row["period"] == 4 else "test")
            pools[group, row["kernel"], row["actual_side"]].append(duration)
    if not rows:
        raise ValueError("factual source missing; do not invent real data")
    (output / "factual-spans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return pools, rows


def generate(native, pools, output):
    rng = np.random.default_rng(SEED)
    base = {}
    cases = []
    features = []
    labels = []
    splits = []
    runs = []
    for kernel in (31, 32, 33, 34):
        for side in (0, 1):
            base[kernel, side] = float(np.median(pools["train", kernel, side]))
    for run in range(600):
        template = run % 6
        split = "test" if template == 5 or run % 10 == 9 else ("validation" if run % 10 in (7, 8) else "train")
        for example in range(16):
            n = 3 if template == 4 else 2
            kernels = rng.choice([31, 32, 33, 34], size=n).tolist()
            tasks = np.array([[-float(rng.uniform(0, 8)), base[k, 0], base[k, 1], 1] for k in kernels])
            # The B default is the oldest published head. Potential outcomes are
            # drawn once from factual duration pools and kept fixed for both actions.
            order = np.argsort(tasks[:, 0], kind="stable")
            tasks = tasks[order]
            kernels = [kernels[i] for i in order]
            scale = 1.5 if template == 5 else 1.0
            tasks[:, 1:3] *= scale
            truth = tasks.copy()
            for i, k in enumerate(kernels):
                for side in (0, 1):
                    truth[i, 1 + side] = rng.choice(pools[split, k, side]) * scale
            peer_kernel = int(rng.choice([31, 32, 33, 34]))
            historical = np.asarray(pools["train", peer_kernel, 0])
            elapsed = float(rng.uniform(0, np.quantile(historical, 0.7)))
            tail = historical[historical > elapsed]
            predicted_remaining = float(np.median(tail - elapsed))
            actual_pool = np.asarray(pools[split, peer_kernel, 0])
            alive = actual_pool[actual_pool > elapsed]
            if not len(alive):
                alive = historical[historical > elapsed]
            actual_remaining = float(rng.choice(alive) - elapsed)
            slots = np.array([[predicted_remaining, 0, 1, 0], [0, 1, 1, 1]], dtype=np.float64)
            true_slots = np.array([[actual_remaining, 0, 1, 0], [0, 1, 1, 1]], dtype=np.float64)
            state = 2 if template in (2, 3, 4, 5) else (1 if template == 1 else 0)
            fanin = 128 if template == 5 else 2
            pred = [1] + [-1] * (fanin - 1) if state == 2 else []
            external = float(rng.uniform(0, 80 if template != 3 else 150))
            committed = [0] + [external] * (fanin - 1) if state == 2 else []
            true_committed = committed.copy()
            if state == 2:
                true_external = max(0, external + float(rng.normal(0, 2)))
                true_committed[1:] = [true_external] * (fanin - 1)
            result, x = native.action(
                tasks, slots, state=state, pred=pred, committed=committed, predecessor_side=(run + example) % 3 - 1
            )
            actual, _ = native.action(truth, true_slots, state=state, pred=pred, committed=true_committed)
            features.append(x)
            labels.append((result[2], actual[2], actual[0], actual[1]))
            splits.append(split)
            runs.append(run)
            cases.append(
                {
                    "kind": "cpu_counterfactual_gain",
                    "run": run,
                    "example": example,
                    "template": template,
                    "split": split,
                    "state": state,
                    "kernels": kernels,
                    "factual_source_partition": split,
                    "a0_terminal_us": actual[0],
                    "a1_terminal_us": actual[1],
                    "base_gain_us": result[2],
                    "actual_gain_us": actual[2],
                    "claim": "simulated potential outcomes; not a board two-action intervention",
                }
            )
    X = np.array(features, dtype=np.float32)
    Y = np.array(labels, dtype=np.float64)
    splits = np.array(splits)
    runs = np.array(runs)
    np.savez_compressed(output / "counterfactual-data.npz", X=X, Y=Y, splits=splits, runs=runs)
    (output / "counterfactual-labels.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    (output / "split.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "unit": "complete synthetic run, never shuffled layers",
                "train_factual_periods": [0, 1, 2, 3],
                "validation_factual_period": 4,
                "test_factual_period": 5,
                "heldout_template": 5,
                "heldout_scale": 1.5,
                "splits": {s: sorted(set(runs[splits == s].tolist())) for s in ("train", "validation", "test")},
            },
            indent=2,
        )
    )
    return X, Y, splits, runs


class SingleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(12, 8, bias=False)
        self.k = nn.Linear(8, 8, bias=False)
        self.v = nn.Linear(8, 8, bias=False)
        self.out = nn.Linear(8, 1)

    def forward(self, f, e, mask):
        q = self.q(f)
        k = self.k(e)
        v = self.v(e)
        logits = (k * q[:, None, :]).sum(-1) / (8**0.5)
        logits = logits.masked_fill(~mask, -1e9)
        z = (logits.softmax(-1)[:, :, None] * v).sum(1)
        return self.out(z).squeeze(-1)


def metrics(gain, prediction, threshold):
    chosen = prediction > threshold + 0.5
    loss = np.where(chosen, np.maximum(-gain, 0), np.maximum(gain, 0))
    return (
        {
            "n": len(gain),
            "mae_us": float(np.mean(np.abs(prediction - gain))),
            "action_loss_mean_us": float(np.mean(loss)),
            "action_loss_p95_us": float(np.quantile(loss, 0.95)),
            "overrides": int(chosen.sum()),
            "optimism_us": float(threshold),
        },
        loss,
        chosen,
    )


def train(native, X, Y, splits, runs, output, label_kind="cpu_counterfactual_gain"):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"
    mean = X[tr].mean(0)
    scale = X[tr].std(0)
    scale[scale < 1e-5] = 1
    xn = (X - mean) / scale
    target = Y[:, 1] - Y[:, 0]
    design = np.c_[xn[tr], np.ones(tr.sum())]
    ridge = np.linalg.solve(design.T @ design + 0.01 * np.eye(85), design.T @ target[tr])
    linear = xn @ ridge[:-1] + ridge[-1]
    ev = X[:, 12:76].reshape(-1, 8, 8)
    mask = X[:, 76:] > 0
    event_mean = ev[tr][mask[tr]].mean(0)
    event_scale = ev[tr][mask[tr]].std(0)
    event_scale[event_scale < 1e-5] = 1
    f = torch.from_numpy(xn[:, :12])
    e = torch.from_numpy((ev - event_mean) / event_scale)
    m = torch.from_numpy(mask)
    net = SingleHead()
    optim = torch.optim.Adam(net.parameters(), lr=0.01)
    target_tensor = torch.tensor(target, dtype=torch.float32)
    indices = np.flatnonzero(tr)
    rng = np.random.default_rng(SEED)
    history = []
    for epoch in range(200):
        shuffled = rng.permutation(indices)
        total = 0
        for start in range(0, len(shuffled), 512):
            ix = shuffled[start : start + 512]
            optim.zero_grad()
            predicted = net(f[ix], e[ix], m[ix])
            loss = (predicted - target_tensor[ix]).square().mean()
            loss.backward()
            optim.step()
            total += float(loss.detach()) * len(ix)
        history.append(total / len(indices))
    with torch.no_grad():
        qkv = net(f, e, m).numpy()
    predictions = {"D": Y[:, 0], "E_linear": Y[:, 0] + linear, "F_qkv": Y[:, 0] + qkv}
    summary = {
        "label_kind": label_kind,
        "real_board_gain_labels": len(X) if label_kind == "board_action_pairs" else 0,
        "epochs": 200,
        "optimizer": "Adam lr .01, one run, no search",
        "models": {},
    }
    choices = {}
    losses = {}
    for name, pred in predictions.items():
        # Calibrate on complete validation runs, then use the same rule for all models.
        optimism = [
            float(np.quantile(np.maximum(pred[va & (runs == run)] - Y[va & (runs == run), 1], 0), 0.9))
            for run in sorted(set(runs[va]))
        ]
        threshold = float(np.quantile(optimism, 0.9))
        row, loss, chosen = metrics(Y[te, 1], pred[te], threshold)
        row["validation_runs"] = len(optimism)
        summary["models"][name] = row
        choices[name] = chosen
        losses[name] = loss
    q = summary["models"]["F_qkv"]
    lin = summary["models"]["E_linear"]
    summary["qkv_quality_pass_on_cpu"] = (
        q["action_loss_mean_us"] < lin["action_loss_mean_us"] and q["action_loss_p95_us"] <= lin["action_loss_p95_us"]
    )
    summary["linear_quality_pass_on_cpu"] = lin["action_loss_mean_us"] < summary["models"]["D"]["action_loss_mean_us"]
    parameters = np.r_[
        mean,
        scale,
        ridge[:-1],
        event_mean,
        event_scale,
        net.q.weight.detach().numpy().ravel(),
        net.k.weight.detach().numpy().ravel(),
        net.v.weight.detach().numpy().ravel(),
        net.out.weight.detach().numpy().ravel(),
        net.out.bias.detach().numpy(),
        ridge[-1],
    ].astype(np.float32)
    assert len(parameters) == 502
    np.save(output / "native-weights.npy", parameters)
    np.savez_compressed(
        output / "normalization.npz",
        feature_mean=mean,
        feature_scale=scale,
        event_mean=event_mean,
        event_scale=event_scale,
    )
    torch.save(net.state_dict(), output / "qkv-weights.pt")
    np.save(output / "linear-weights.npy", ridge)
    native_pred = np.array([native.forward(row, parameters) for row in X[te]])
    linear_error = float(np.max(np.abs(native_pred[:, 0] - linear[te])))
    qkv_error = float(np.max(np.abs(native_pred[:, 1] - qkv[te])))
    if linear_error > 1e-3 or qkv_error > 1e-3:
        raise AssertionError((linear_error, qkv_error))
    times = native.benchmark(np.ascontiguousarray(np.tile(X[te], (3, 1))[:10000]), parameters)
    summary["native_equivalence_max_abs_us"] = {"linear": linear_error, "qkv": qkv_error}
    summary["shadow"] = {
        "platform": "host CPU " + platform.machine(),
        "n": len(times),
        "p95_us": {
            "feature_copy": float(np.quantile(times[:, 0], 0.95)),
            "linear": float(np.quantile(times[:, 1], 0.95)),
            "qkv": float(np.quantile(times[:, 2], 0.95)),
        },
        "aicpu_budget_pass": False,
        "reason": "host timings are not AICPU timings; bootstrap prevents required board shadow measurement",
    }
    summary["dispatch_admitted"] = {"E_linear": False, "F_qkv": False}
    summary["board_blocker"] = "Shared bootstrap fails 507018 before task execution: DynTileFwkKernelServerInit missing"
    np.savez_compressed(
        output / "holdout-predictions.npz",
        true_gain=Y[te, 1],
        D=predictions["D"][te],
        E=predictions["E_linear"][te],
        F=predictions["F_qkv"][te],
        native=native_pred,
    )
    (output / "training-history.json").write_text(json.dumps(history))
    failures = []
    test_indices = np.flatnonzero(te)
    for name, loss in losses.items():
        for index in np.argsort(loss)[-10:][::-1]:
            original = int(test_indices[index])
            failures.append(
                {
                    "model": name,
                    "row": original,
                    "run": int(runs[original]),
                    "loss_us": float(loss[index]),
                    "true_gain_us": float(Y[original, 1]),
                    "predicted_gain_us": float(predictions[name][original]),
                    "chosen_alternative": bool(choices[name][index]),
                }
            )
    (output / "failures.json").write_text(json.dumps(failures, indent=2))
    (output / "training-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return parameters, summary


def load_pairs(paths, output):
    rows = []
    for path in paths:
        data = json.loads(path.read_text())
        if data["source_kind"] != "board_action_pairs":
            raise ValueError("do not mix counterfactual and board action supervision")
        rows.extend(data["labels"])
    if not rows or 5000 not in {r["seq_len"] for r in rows}:
        raise ValueError("paired training requires the frozen held-out seq_len=5000 load")
    X = np.array([r["features"] for r in rows], dtype=np.float32)
    Y = np.array([[r["analytic_gain_us"], r["observed_gain_us"]] for r in rows])
    splits = np.array(
        [
            "test" if r["seq_len"] == 5000 or r["period"] == 5 else ("validation" if r["period"] == 4 else "train")
            for r in rows
        ]
    )
    groups = [(r["seq_len"], r["period"], r["repeat"]) for r in rows]
    if len(set(groups)) != len(groups):
        raise ValueError("duplicate paired run labels")
    runs = np.arange(len(rows))
    if X.shape[1:] != (84,) or not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("paired feature/label schema")
    if any(np.sum(splits == part) < 30 for part in ("train", "validation", "test")):
        raise ValueError("insufficient independent paired runs for each split")
    np.savez_compressed(output / "board-pair-data.npz", X=X, Y=Y, splits=splits, runs=runs)
    (output / "split.json").write_text(
        json.dumps(
            {"source_kind": "board_action_pairs", "heldout_seq_len": 5000, "groups": groups, "splits": splits.tolist()},
            indent=2,
        )
    )
    return X, Y, splits, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--factual", type=Path)
    source.add_argument("--paired", type=Path, nargs="+")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    native = NativePolicy(args.library)
    if args.paired:
        X, Y, splits, runs = load_pairs(args.paired, args.output)
        train(native, X, Y, splits, runs, args.output, "board_action_pairs")
    else:
        pools, factual = load_factual(args.factual, args.output)
        X, Y, splits, runs = generate(native, pools, args.output)
        train(native, X, Y, splits, runs, args.output)


if __name__ == "__main__":
    main()
