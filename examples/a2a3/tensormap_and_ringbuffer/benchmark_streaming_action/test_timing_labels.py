#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native invocation ids identify asynchronous wall records, independent of print order."""

import json
import unittest

from run_interleaved import parse_host


class TimingLabelsTest(unittest.TestCase):
    def fixture(self):
        rows = [dict(mode="shared", ordinal=0), dict(mode="D", ordinal=1)]
        text = "\n".join(
            "STREAM_SAMPLE_BEGIN " + json.dumps(r) + "\nSTREAM_SAMPLE_END " + str(i) for i, r in enumerate(rows)
        )
        return rows, text

    def test_async_native_wall_output_joins_by_invocation_id(self):
        rows, text = self.fixture()
        text += "\nname=chip.run.runner_run.device_wall inv=2 dur=7000000\n"
        text += "name=chip.run.runner_run.device_wall inv=1 dur=3000000\n"
        actual = parse_host(text, rows)
        self.assertEqual([r["device_wall_ms"] for r in actual], [3, 7])

    def test_missing_native_wall_record_is_not_a_zero_sample(self):
        rows, text = self.fixture()
        with self.assertRaises(ValueError):
            parse_host(text, rows)
        self.assertIsNone(parse_host(text, rows, require_timing=False)[0]["device_wall_ms"])

    def test_duplicate_native_invocations_are_rejected(self):
        rows, text = self.fixture()
        text += "\nname=chip.run.runner_run.device_wall inv=1 dur=3000000\n" * 2
        with self.assertRaises(ValueError):
            parse_host(text, rows)


if __name__ == "__main__":
    unittest.main()
