#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""ctypes access to the same analytical and model functions used by AICPU dispatch."""

import ctypes
from pathlib import Path

import numpy as np


class NativePolicy:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(Path(library).resolve()))
        array64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        array32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        arrayint = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.lib.stream_native_action.argtypes = [
            array64,
            ctypes.c_int,
            array64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            arrayint,
            array64,
            ctypes.c_int,
            ctypes.c_int,
            array64,
            array32,
        ]
        self.lib.stream_native_action.restype = ctypes.c_int
        self.lib.stream_native_action_queued.argtypes = self.lib.stream_native_action.argtypes + [array64, ctypes.c_int]
        self.lib.stream_native_action_queued.restype = ctypes.c_int
        self.lib.stream_native_parent.argtypes = [array32, ctypes.c_int, ctypes.c_int, ctypes.c_double]
        self.lib.stream_native_parent.restype = None
        self.lib.stream_native_choose.argtypes = [
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self.lib.stream_native_choose.restype = ctypes.c_int
        self.lib.stream_native_forward.argtypes = [array32, array32, array64]
        self.lib.stream_native_benchmark.argtypes = [array32, ctypes.c_int, array32, array64]

    def action(
        self, tasks, slots, local=1, now=0.0, state=0, pred=(), committed=(), alt=1, predecessor_side=-1, queued=()
    ):
        tasks = np.ascontiguousarray(tasks, dtype=np.float64)
        slots = np.ascontiguousarray(slots, dtype=np.float64)
        pred = np.ascontiguousarray(pred, dtype=np.int32)
        committed = np.ascontiguousarray(committed, dtype=np.float64)
        if len(pred) != len(committed):
            raise ValueError("join arrays")
        out = np.zeros(4, dtype=np.float64)
        features = np.zeros(84, dtype=np.float32)
        work = np.ascontiguousarray(queued, dtype=np.float64)
        function = self.lib.stream_native_action_queued if len(work) else self.lib.stream_native_action
        extra = (work, len(work)) if len(work) else ()
        code = function(
            tasks,
            len(tasks),
            slots,
            len(slots),
            local,
            now,
            state,
            pred,
            committed,
            len(pred),
            alt,
            out,
            features,
            *extra,
        )
        if code:
            raise ValueError(f"invalid native action {code}")
        self.lib.stream_native_parent(features, predecessor_side, int(tasks[alt, 3]), max(0.0, now - tasks[alt, 0]))
        return out, features

    def admitted(self, gain, alternative=1, cost_us=0, calibrated=True, pairs=30, optimism=0, extra=0):
        return self.lib.stream_native_choose(gain, alternative, cost_us, int(calibrated), pairs, optimism, extra)

    def forward(self, x, parameters):
        out = np.zeros(2, dtype=np.float64)
        self.lib.stream_native_forward(
            np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(parameters, dtype=np.float32), out
        )
        return out

    def benchmark(self, x, parameters):
        x = np.ascontiguousarray(x, dtype=np.float32)
        times = np.zeros((len(x), 3), dtype=np.float64)
        self.lib.stream_native_benchmark(x, len(x), np.ascontiguousarray(parameters, dtype=np.float32), times)
        return times
