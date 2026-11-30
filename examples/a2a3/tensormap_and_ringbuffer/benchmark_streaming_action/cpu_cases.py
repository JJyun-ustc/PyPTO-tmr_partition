#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Six blocked deterministic CPU action fixtures; these are correctness cases, not board timings."""

import argparse
import json
from pathlib import Path

import numpy as np
from native import NativePolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    native = NativePolicy(args.library)
    tasks, slots = [[0, 6, 10, 1], [0, 8, 14, 1]], [[10, 0, 1, 0], [0, 1, 1, 1]]
    cases = [
        ("unknown_future_slow", tasks, slots, dict(state=0, pred=[1, -1], committed=[0, 20]), [18, 16, 2]),
        ("unknown_future_fast", tasks, slots, dict(state=0, pred=[1, -1], committed=[0, 12]), [18, 16, 2]),
        ("diamond_early_slow", tasks, slots, dict(state=2, pred=[1, -1], committed=[0, 20]), [20, 20, 0]),
        ("diamond_early_fast", tasks, slots, dict(state=2, pred=[1, -1], committed=[0, 12]), [18, 16, 2]),
        ("fanin128_last", tasks, slots, dict(state=2, pred=[1] + [-1] * 127, committed=[0] * 127 + [25]), [25, 25, 0]),
        (
            "fanout_queued_join",
            [[0, 2, 10, 1], [0, 4, 14, 1]],
            [[14, 0, 1, 0], [0, 1, 1, 1]],
            dict(state=2, pred=[1] + [-2] * 5, committed=[0] * 6, queued=[[0, 4, 4, 1, 5, 0]]),
            [30, 26, 4],
        ),
    ]
    rows = []
    for period in range(6):
        order = cases if period % 2 == 0 else cases[::-1]
        for repeat in range(21):
            for name, t, s, kw, expected in order:
                result, _ = native.action(t, s, **kw)
                np.testing.assert_allclose(result[:3], expected)
                rows.append(
                    dict(
                        period=period,
                        repeat=repeat,
                        warmup=repeat == 0,
                        case=name,
                        a0_M_us=result[0],
                        a1_M_us=result[1],
                        gain_us=result[2],
                        override=native.admitted(result[2]),
                        source_kind="CPU deterministic fixture",
                    )
                )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = dict(
        platform="CPU",
        periods=6,
        retained_warmups=36,
        formal_fixture_evaluations=720,
        device_wall_samples=0,
        numerical_cases={c[0]: c[-1] for c in cases},
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
