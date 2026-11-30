#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calibration rejects unmatched interventions and incompatible timestamp families."""

import copy
import unittest

from board_analyze import pairs, shadow, spans


class CalibrationTest(unittest.TestCase):
    def run_fixture(self, mode, chosen, shift=0):
        action = dict(reason=5, tick=1000 + shift, epoch=4, t=0, side=1, n=2, u=1, v=2, third=0, chosen=chosen, gain=2)
        tasks = {}
        for task, finish in ((1, 1800 if chosen == 0 else 1800), (2, 1900 if chosen == 0 else 1800), (3, 2000)):
            row = [0] * 35
            row[0], row[2], row[8], row[20] = task, 1700 + shift, finish + shift, 0
            tasks[task] = row
        return dict(
            schedule=dict(mode=mode, warmup=False, period=0, repeat=1),
            seq_len=3500,
            tasks=tasks,
            vis={1: dict(claim=1010 + shift), 2: dict(claim=1010 + shift)},
            contexts={1000 + shift: dict(context=7, join_task=0, dominated=0, c_gain=2)},
            features={1000 + shift: [0.0] * 84},
            actions=[action],
        )

    def test_paired_endpoints_use_relative_time_and_displaced_work(self):
        result = pairs([self.run_fixture("force_default", 0), self.run_fixture("force_alternative", 1, 5000)])
        self.assertEqual(result["valid_pairs"], 1)
        self.assertEqual(result["labels"][0]["observed_gain_us"], 2)
        self.assertFalse(result["admitted"])

    def test_different_prepared_resource_states_are_not_real_action_labels(self):
        left, right = self.run_fixture("force_default", 0), self.run_fixture("force_alternative", 1)
        right["contexts"][1000]["context"] = 8
        result = pairs([left, right])
        self.assertEqual(result["valid_pairs"], 0)
        self.assertIn("prepared", result["rejected"][0]["reason"])

    def test_lost_original_claim_is_not_a_successful_intervention(self):
        left, right = self.run_fixture("force_default", 0), self.run_fixture("force_alternative", 1)
        right["tasks"][2][20] = 1
        self.assertEqual(pairs([left, right])["valid_pairs"], 0)

    def test_proxy_families_never_pool_and_new_work_includes_claim_service(self):
        run = dict(schedule=dict(warmup=False), tasks={}, vis={}, meta={})
        for task in range(32):
            row = [0] * 35
            kind = 1 if task < 16 else 2
            row[6], row[8], row[13], row[18], row[19] = 1000, 1500, 1, 0, kind
            run["tasks"][task] = row
            run["vis"][task] = dict(claim=900)
            run["meta"][task] = dict(key=123)
        result = spans([run])
        table = {r["kind"]: r for r in result["rows"]}
        self.assertEqual(set(table), {0, 1, 2})
        self.assertEqual(table[0]["samples_us"][0], 12)
        self.assertEqual(table[1]["samples_us"][0], 10)
        self.assertEqual(table[2]["n"], 16)

    def test_shadow_requires_identified_weights_and_enough_real_calls(self):
        run = dict(
            schedule=dict(mode="shadow", warmup=False),
            model=dict(weights_sha="a" * 64),
            costs=[dict(linear_ticks=10, qkv_ticks=100)] * 1000,
        )
        self.assertEqual(shadow([run])["qkv_incremental_p95_us"], 2)
        short = copy.deepcopy(run)
        short["costs"] = short["costs"][:999]
        with self.assertRaises(ValueError):
            shadow([short])


if __name__ == "__main__":
    unittest.main()
