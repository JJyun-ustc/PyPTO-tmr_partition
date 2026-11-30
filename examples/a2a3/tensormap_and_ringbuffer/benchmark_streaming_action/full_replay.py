#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fixed-submit-prefix CPU replay of the complete Qwen graph; no device-wall claims."""

import argparse
import heapq
import json
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from analyze import read_trace
from native import NativePolicy


def load_graph(trace, profiles):
    rows = read_trace(trace)
    nodes = {r["task"]: dict(r) for r in rows}
    edges = []
    for path in (trace / "ascend").rglob("*.log"):
        for line in path.read_text(errors="replace").splitlines():
            if "QKV_R2_EDGES " in line:
                for pair in line.split("QKV_R2_EDGES ", 1)[1].split(";")[:-1]:
                    edges.append(tuple(map(int, pair.split(","))))
    if len(edges) != len(set(edges)):
        raise ValueError("duplicate dependency edge")
    before = defaultdict(list)
    after = defaultdict(list)
    for p, c in edges:
        if p not in nodes or c not in nodes:
            raise ValueError("dangling endpoint")
        before[c].append(p)
        after[p].append(c)
    measured = defaultdict(list)
    for period in range(4):
        data = json.loads((profiles / f"period{period}/core_records/run0000/chip_swimlane_records.json").read_text())
        for core, token, reg, start, end, receive, epoch in data["aicore_tasks"]:
            if token not in nodes:
                raise ValueError("profile task absent from complete graph")
            n = nodes[token]
            key = (n["k0"], n["k1"], n["k2"], n["shape"], n["mask"])
            measured[key].append((end - start) / 50)
    t0 = min(n["created"] for n in nodes.values())
    for tid, n in nodes.items():
        n["preds"] = before[tid]
        n["successors"] = after[tid]
        n["submit_us"] = (n["created"] - t0) / 50
        registered = n["visibility"]["registered"]
        n["registered_us"] = max(n["submit_us"], (registered - t0) / 50) if registered else n["submit_us"]
        key = (n["k0"], n["k1"], n["k2"], n["shape"], n["mask"])
        n["duration_us"] = (
            float(np.median(measured[key])) if measured[key] else max(0.01, (n["dummy_end"] - n["dummy_begin"]) / 50)
        )
    topology = {}
    for n in nodes.values():
        physical = n["visibility"]["physical_group"]
        side = n["actual_side"]
        if n["blocks"] == 1 and n["shape"] < 2 and physical >= 0 and side in (0, 1):
            if physical in topology and topology[physical] != side:
                raise ValueError("physical group has conflicting side observations")
            topology[physical] = side
    if len(topology) != 24:
        raise ValueError("full replay needs all 24 observed physical group mappings")
    return nodes, len(edges), topology


class Replay:
    def __init__(self, nodes, native, mode, parameters=None, threshold=0, topology=None):
        if not topology or len(topology) != 24:
            raise ValueError("provide the observed physical group-to-side map")
        self.group_ids = sorted(topology)
        self.group_sides = [topology[g] for g in self.group_ids]
        self.definitions = nodes
        self.native = native
        self.mode = mode
        self.parameters = parameters
        self.threshold = threshold
        self.visible = {}
        self.registered = set()
        self.completed = {}
        self.ready = {}
        self.remaining = {}
        self.claimed = {}
        self.lanes = {r: [deque(), deque(), deque()] for r in (0, 1)}
        self.special = deque()
        self.slots = np.zeros((24, 3))
        self.running = {}
        self.future = []
        self.serial = 0
        self.claim_count = 0
        self.block_claims = set()
        self.overrides = 0
        self.comparisons = 0
        self.joins = 0
        self.expired = 0
        self.fallback = defaultdict(int)
        self.trace = []
        self.now = 0.0
        self.epoch = 0
        self.visible_successors = defaultdict(list)
        for tid, n in nodes.items():
            self.event(n["submit_us"], "submit", tid)
            self.event(n["registered_us"], "registered", tid)

    def event(self, when, kind, value):
        heapq.heappush(self.future, (when, self.serial, kind, value))
        self.serial += 1

    def publish(self, tid):
        if tid in self.ready or tid in self.completed or tid not in self.registered:
            return
        n = self.visible[tid]
        if not all(p in self.completed for p in n["preds"]):
            return
        self.ready[tid] = self.now
        self.remaining[tid] = n["blocks"]
        self.claimed[tid] = []
        if n["shape"] > 1 or n["sync"]:
            self.special.append(tid)
            return
        lane = 0
        if self.mode != "A" and self.eligible(n):
            known = [
                self.completed[p][1]
                for p in n["preds"]
                if p in self.visible and self.eligible(self.visible[p]) and self.completed[p][1] >= 0
            ]
            if known:
                lane = known[0] + 1
        if len(self.lanes[n["shape"]][lane]) >= 64 and lane:
            lane = 0
            self.fallback["lane_full"] += 1
        self.lanes[n["shape"]][lane].append(tid)

    @staticmethod
    def eligible(n):
        return n["shape"] < 2 and n["blocks"] == 1 and not n["sync"]

    def side(self, group):
        return self.group_sides[group]

    def compatible(self, n, group):
        mask = n["mask"]
        if n["shape"] == 0:
            mask = 1
        if n["shape"] == 1:
            for lane in (1, 2):
                if self.slots[group, lane] <= self.now:
                    return [lane]
            return None
        used = [lane for lane in range(3) if mask & (1 << lane)]
        return used if all(self.slots[group, lane] <= self.now for lane in used) else None

    def place(self, tid, placements):
        n = self.visible[tid]
        done = len(self.claimed[tid])
        for offset, (group, lanes) in enumerate(placements):
            block = done + offset
            if (tid, block) in self.block_claims:
                raise AssertionError("duplicate block claim")
            self.block_claims.add((tid, block))
            self.claim_count += 1
            finish = self.now + n["duration_us"]
            side = self.side(group)
            self.claimed[tid].append(side)
            for lane in lanes:
                if self.slots[group, lane] > self.now:
                    raise AssertionError("resource overlap")
                self.slots[group, lane] = finish
                self.running[group, lane] = (tid, self.now)
            self.event(finish, "fin", (tid, group, tuple(lanes)))
        self.remaining[tid] -= len(placements)

    def finish_event(self, value):
        tid, group, lanes = value
        for lane in lanes:
            self.running.pop((group, lane))
        n = self.visible[tid]
        n["done_blocks"] += 1
        if n["done_blocks"] == n["blocks"]:
            where = set(self.claimed[tid])
            side = next(iter(where)) if len(where) == 1 else -1
            self.completed[tid] = (self.now, side)
            for c in self.visible_successors[tid]:
                self.publish(c)

    def choose(self, heads, resource, group, lane):  # noqa: PLR0912
        default = heads[0][2]
        if self.mode in ("A", "B") or len(heads) < 2 or not self.eligible(self.visible[default]):
            return heads[0]
        if any(not self.eligible(self.visible[h[2]]) for h in heads):
            return heads[0]
        if self.now - self.ready[default] >= 10:
            self.expired += 1
        ids = [h[2] for h in heads]
        tasks = [
            [self.ready[tid], self.visible[tid]["duration_us"], self.visible[tid]["duration_us"], resource]
            for tid in ids
        ]
        slots = []
        local = -1
        for g in range(24):
            for subslot in (0, 1, 2):
                if (g, subslot) == (group, lane):
                    local = len(slots)
                free = self.now
                if (g, subslot) in self.running:
                    tid, start = self.running[g, subslot]
                    d = self.visible[tid]["duration_us"]
                    if self.now - start >= d:
                        free = float("inf")
                    else:
                        free = start + d
                slots.append([free, self.side(g), 0 if subslot == 0 else 1, g * 3 + subslot])
        state = 0
        queued = []
        pred = []
        committed = []
        if self.mode not in ("C",):
            candidates = set(j for tid in ids for j in self.visible_successors[tid])
            for j in sorted(candidates):
                if j not in self.registered:
                    state = max(state, 1)
                    continue
                definition = self.visible[j]
                if len(definition["preds"]) > 128:
                    self.fallback["join_budget"] += 1
                    continue
                pp = []
                ff = []
                queue_groups = []
                valid = True
                for p in definition["preds"]:
                    if p in ids:
                        pp.append(ids.index(p))
                        ff.append(0.0)
                    elif p in self.completed:
                        pp.append(-1)
                        ff.append(self.completed[p][0])
                    else:
                        held = [
                            start + self.visible[p]["duration_us"]
                            for (g, subslot), (tid, start) in self.running.items()
                            if tid == p
                        ]
                        if not held:
                            task = self.visible.get(p)
                            if not task or p not in self.ready or not self.eligible(task) or self.claimed.get(p):
                                valid = False
                                break
                            duration = task["duration_us"]
                            category = task["shape"]
                            group = next(
                                (k for k, w in enumerate(queue_groups) if w[1] == duration and w[3] == category), -1
                            )
                            if group < 0:
                                if len(queue_groups) == 8:
                                    valid = False
                                    break
                                group = len(queue_groups)
                                queue_groups.append([self.ready[p], duration, duration, category, 0, 0])
                            queue_groups[group][4] += 1
                            pp.append(-2 - group)
                            ff.append(0)
                        else:
                            pp.append(-1)
                            ff.append(max(held))
                if valid:
                    state = 2
                    pred = pp
                    committed = ff
                    queued = queue_groups
                    break
        self.comparisons += 1
        self.joins += state == 2
        best = 0
        top = -float("inf")
        best_gain = 0
        for a in range(1, len(ids)):
            producer_sides = [
                self.completed[p][1]
                for p in self.visible[ids[a]]["preds"]
                if p in self.completed and self.eligible(self.visible[p]) and self.completed[p][1] >= 0
            ]
            out, x = self.native.action(
                tasks,
                slots,
                local=local,
                now=self.now,
                state=state,
                pred=pred,
                committed=committed,
                alt=a,
                queued=queued,
                predecessor_side=producer_sides[0] if producer_sides else -1,
            )
            gain = out[2]
            if (
                self.mode in ("E_shadow", "F_shadow")
                and not queued
                and self.now - self.ready[default] < 10
                and all(self.visible[i]["k1"] in (31, 32, 33, 34) for i in ids)
            ):
                residual = self.native.forward(x, self.parameters)[self.mode == "F_shadow"]
                gain += residual
            if gain > top:
                top = gain
                best = a
                best_gain = out[2]
        picked = best if top > self.threshold + 0.5 else 0
        self.overrides += picked != 0
        if len(self.trace) < 4096:
            self.trace.append(
                {
                    "tick": self.now,
                    "epoch": self.epoch,
                    "heads": ids,
                    "join_state": state,
                    "chosen": ids[picked],
                    "base_gain": best_gain,
                    "predicted_gain": top,
                    "kind": "cpu_fixed_submit_replay",
                }
            )
        return heads[picked]

    def run(self):  # noqa: PLR0912
        started = time.monotonic()
        iterations = 0
        for n in self.definitions.values():
            n["done_blocks"] = 0
        while self.future:
            self.now = self.future[0][0]
            while self.future and self.future[0][0] == self.now:
                _, _, kind, value = heapq.heappop(self.future)
                if kind == "submit":
                    self.visible[value] = self.definitions[value]
                    self.epoch += 1
                    for p in self.visible[value]["preds"]:
                        self.visible_successors[p].append(value)
                elif kind == "registered":
                    if value not in self.visible:
                        raise AssertionError("registration before submit")
                    self.registered.add(value)
                    self.epoch += 1
                    self.publish(value)
                else:
                    self.finish_event(value)
            progress = True
            while progress:
                progress = False
                # Sync cohorts retain their all-or-nothing resource acquisition.
                for tid in list(self.special):
                    n = self.visible[tid]
                    if n["shape"] == 3:
                        self.special.remove(tid)
                        self.place(tid, [(0, [])])
                        progress = True
                        break
                    fits = [(g, self.compatible(n, g)) for g in range(24)]
                    fits = [x for x in fits if x[1] is not None]
                    need = self.remaining[tid]
                    if n["sync"] and len(fits) < need:
                        continue
                    if fits:
                        self.place(tid, fits[:need])
                        if self.remaining[tid] == 0:
                            self.special.remove(tid)
                        progress = True
                        break
                if progress:
                    continue
                if any(self.visible[t]["sync"] or self.visible[t]["shape"] == 2 for t in self.special):
                    break
                for resource in (0, 1):
                    heads = [(self.ready[q[0]], i, q[0]) for i, q in enumerate(self.lanes[resource]) if q]
                    if not heads:
                        continue
                    heads.sort(key=lambda x: (x[0], x[2]))
                    chosen_group = None
                    for g in range(24):
                        for subslot in [0] if resource == 0 else [1, 2]:
                            if self.slots[g, subslot] <= self.now:
                                chosen_group = (g, subslot)
                                break
                        if chosen_group:
                            break
                    if not chosen_group:
                        continue
                    g, subslot = chosen_group
                    _, queue_index, tid = self.choose(heads, resource, g, subslot)
                    queue = self.lanes[resource][queue_index]
                    if queue.popleft() != tid:
                        raise AssertionError("non-head claim")
                    self.place(tid, [(g, [subslot])])
                    if self.remaining[tid]:
                        queue.append(tid)
                    progress = True
                    break
            iterations += 1
            if iterations > 1000000:
                raise RuntimeError("replay progress budget")
        if len(self.completed) != len(self.definitions):
            raise AssertionError(f"unfinished tasks {len(self.completed)}/{len(self.definitions)}")
        if self.special or any(q for lanes in self.lanes.values() for q in lanes) or self.running:
            raise AssertionError("queue not drained")
        if len(self.block_claims) != sum(n["blocks"] for n in self.definitions.values()):
            raise AssertionError("missing blocks")
        return {
            "policy": self.mode,
            "simulated_completion_us": self.now,
            "host_compute_seconds": time.monotonic() - started,
            "submitted": len(self.visible),
            "completed": len(self.completed),
            "blocks": len(self.block_claims),
            "comparisons": self.comparisons,
            "overrides": self.overrides,
            "joins_used": self.joins,
            "expired_default": self.expired,
            "fallbacks": dict(self.fallback),
            "trace": self.trace,
            "scope": (
                "CPU fixed original submission trajectory; no pending/MMIO service model; "
                "not device_wall or a net NPU benefit estimate"
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    nodes, edges, topology = load_graph(args.trace, args.profiles)
    native = NativePolicy(args.library)
    parameters = np.load(args.models / "native-weights.npy")
    training = json.loads((args.models / "training-summary.json").read_text())
    results = []
    for mode in ("A", "B", "C", "D", "E_shadow", "F_shadow"):
        threshold = training["models"][
            {"A": "D", "B": "D", "C": "D", "D": "D", "E_shadow": "E_linear", "F_shadow": "F_qkv"}[mode]
        ]["optimism_us"]
        result = Replay(nodes, native, mode, parameters, threshold, topology).run()
        (args.output / f"{mode}.json").write_text(json.dumps(result, indent=2))
        results.append({k: v for k, v in result.items() if k != "trace"})
        print(json.dumps(results[-1]), flush=True)
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "edges": edges,
                "physical_group_to_side": topology,
                "source_kind": "CPU replay with factual old-board spans; all gains counterfactual",
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
