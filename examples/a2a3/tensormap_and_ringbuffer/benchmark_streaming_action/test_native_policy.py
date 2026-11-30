#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native implementation checks at the streaming boundary, independent of CANN."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from native import NativePolicy

ROOT = Path(__file__).resolve().parents[4]


class NativePolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        library = Path(cls.tmp.name) / "native.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-I",
                str(ROOT / "src/a2a3/runtime/tensormap_and_ringbuffer/runtime"),
                str(Path(__file__).with_name("native_policy.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        cls.native = NativePolicy(library)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fixture(self):
        return [[0, 6, 10, 1], [0, 8, 14, 1]], [[10, 0, 1, 0], [0, 1, 1, 1]]

    def test_native_dispatch_gate_changes_action_and_rejects_uncalibrated_or_overbudget(self):
        self.assertEqual(self.native.admitted(2), 1)
        self.assertEqual(self.native.admitted(2, calibrated=False), 0)
        self.assertEqual(self.native.admitted(2, cost_us=5.1), 0)
        self.assertEqual(self.native.admitted(2, pairs=29), 0)
        self.assertEqual(self.native.admitted(0), 0)

    def test_parent_event_expires_without_disabling_analytical_gain(self):
        tasks, slots = self.fixture()
        out, x = self.native.action(tasks, slots, predecessor_side=0)
        self.assertEqual(out[2], 2)
        self.assertEqual(x[82], 1)
        self.assertEqual(x[10], 0)
        tasks[0][0] = tasks[1][0] = -20
        out, x = self.native.action(tasks, slots, predecessor_side=0)
        self.assertEqual(out[2], 2)
        self.assertEqual(x[82], 0)
        self.assertEqual(x[10], -1)

    def test_two_actions_charge_the_displaced_task(self):
        tasks, slots = self.fixture()
        out, _ = self.native.action(tasks, slots)
        np.testing.assert_allclose(out[:3], [18, 16, 2])

    def test_registered_join_changes_the_action_gain(self):
        tasks, slots = self.fixture()
        slow, _ = self.native.action(tasks, slots, state=2, pred=[1, -1], committed=[0, 20])
        fast, _ = self.native.action(tasks, slots, state=2, pred=[1, -1], committed=[0, 12])
        np.testing.assert_allclose(slow[:3], [20, 20, 0])
        np.testing.assert_allclose(fast[:3], [18, 16, 2])

    def test_same_visible_prefix_hides_different_future_joins(self):
        tasks, slots = self.fixture()
        a, xa = self.native.action(tasks, slots, state=0, pred=[1, -1], committed=[0, 20])
        b, xb = self.native.action(tasks, slots, state=0, pred=[1, -1], committed=[0, 200])
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(xa, xb)

    def test_registration_pending_is_a_distinct_missing_state(self):
        tasks, slots = self.fixture()
        _, unknown = self.native.action(tasks, slots, state=0)
        out, pending = self.native.action(tasks, slots, state=1)
        np.testing.assert_allclose(out[:3], [18, 16, 2])
        self.assertEqual(unknown[8], 0)
        self.assertEqual(pending[8], 0.5)
        self.assertEqual(unknown[83], 0)
        self.assertEqual(pending[83], 0)

    def test_fanin_128_preserves_the_last_predecessor(self):
        tasks, slots = self.fixture()
        pred = [1] + [-1] * 127
        committed = [0] * 127 + [25]
        out, _ = self.native.action(tasks, slots, state=2, pred=pred, committed=committed)
        self.assertEqual(out[2], 0)

    def test_queued_join_predecessors_are_booked_once_under_each_action(self):
        tasks = [[0, 2, 10, 1], [0, 4, 14, 1]]
        slots = [[14, 0, 1, 0], [0, 1, 1, 1]]
        out, _ = self.native.action(
            tasks, slots, state=2, pred=[1] + [-2] * 5, committed=[0] * 6, queued=[[0, 4, 4, 1, 5, 0]]
        )
        np.testing.assert_allclose(out[:3], [30, 26, 4])

    def test_no_real_idle_slot_is_rejected(self):
        tasks, slots = self.fixture()
        slots[1][0] = 1
        with self.assertRaises(ValueError):
            self.native.action(tasks, slots)

    def test_incompatible_slot_is_rejected(self):
        tasks, slots = self.fixture()
        slots[1][2] = 0
        with self.assertRaises(ValueError):
            self.native.action(tasks, slots)


if __name__ == "__main__":
    unittest.main()
