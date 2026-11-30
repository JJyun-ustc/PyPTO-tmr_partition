/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#include "stream_policy.h"
#include "stream_calibration.h"
#include <chrono>
#include <cstddef>
#include <cstring>
using namespace simpler::tmr;
static int stream_native_impl(
    const double *task_data, int n, const double *slot_data, int count, int local, double now, int complete,
    const int *pred, const double *committed, int fanin, int alt, double *out, float *features,
    const double *queued_data, int queued_count
) {
    if (n < 2 || n > 3 || count < 1 || count > 72 || local < 0 || local >= count || fanin < 0 || fanin > 128) return -1;
    StreamCandidate tasks[3];
    StreamSlot slots[72];
    StreamJoin join;
    for (int i = 0; i < n; ++i)
        tasks[i] = {
            uint64_t(i), task_data[4 * i], {task_data[4 * i + 1], task_data[4 * i + 2]}, int(task_data[4 * i + 3])
        };
    for (int i = 0; i < count; ++i)
        slots[i] = {slot_data[4 * i], int(slot_data[4 * i + 1]), int(slot_data[4 * i + 2]), int(slot_data[4 * i + 3])};
    join.complete = complete == 2;
    join.count = fanin;
    if (queued_count < 0 || queued_count > 8) return -1;
    join.queued_count = queued_count;
    for (int q = 0; q < queued_count; ++q) {
        const double *row = queued_data + q * 6;
        join.queued[q].task = {uint64_t(q), row[0], {row[1], row[2]}, int(row[3])};
        join.queued[q].count = int(row[4]);
    }

    for (int i = 0; i < fanin; ++i) {
        join.candidate[i] = pred[i];
        join.committed_finish_us[i] = committed[i];
    }
    auto result = stream_compare(tasks, n, alt, slots, count, local, now, join);
    out[0] = result.default_end;
    out[1] = result.alternative_end;
    out[2] = result.gain;
    out[3] = result.used_join;
    auto x = stream_features(tasks, n, alt, slots, count, local, now, join, result);
    x.features[8] = complete / 2.0f;
    for (int i = 0; i < 12; ++i)
        features[i] = x.features[i];
    for (int i = 0; i < 64; ++i)
        features[12 + i] = x.events[i / 8][i % 8];
    for (int i = 0; i < 8; ++i)
        features[76 + i] = x.mask[i];
    return result.valid ? 0 : 1;
}
extern "C" int stream_native_action(
    const double *task_data, int n, const double *slot_data, int count, int local, double now, int complete,
    const int *pred, const double *committed, int fanin, int alt, double *out, float *features
) {
    return stream_native_impl(
        task_data, n, slot_data, count, local, now, complete, pred, committed, fanin, alt, out, features, nullptr, 0
    );
}
extern "C" int stream_native_action_queued(
    const double *task_data, int n, const double *slot_data, int count, int local, double now, int complete,
    const int *pred, const double *committed, int fanin, int alt, double *out, float *features,
    const double *queued_data, int queued_count
) {
    return stream_native_impl(
        task_data, n, slot_data, count, local, now, complete, pred, committed, fanin, alt, out, features, queued_data,
        queued_count
    );
}
extern "C" int stream_native_forward(const float *input, const float *parameters, double *output) {
    StreamWeights w{};
    static_assert(offsetof(StreamWeights, linear_admitted) == 502 * sizeof(float));
    std::memcpy(&w, parameters, 502 * sizeof(float));
    StreamInput x;
    for (int i = 0; i < 12; ++i)
        x.features[i] = input[i];
    for (int i = 0; i < 64; ++i)
        x.events[i / 8][i % 8] = input[12 + i];
    for (int i = 0; i < 8; ++i)
        x.mask[i] = input[76 + i] != 0;
    output[0] = stream_linear(x, w);
    output[1] = stream_qkv(x, w);
    return 0;
}
extern "C" void stream_native_benchmark(const float *inputs, int n, const float *parameters, double *times) {
    StreamWeights w{};
    std::memcpy(&w, parameters, 502 * sizeof(float));
    volatile double sink = 0;
    for (int i = 0; i < n; ++i) {
        StreamInput x;
        const auto *row = inputs + i * 84;
        auto a = std::chrono::steady_clock::now();
        for (int k = 0; k < 12; ++k)
            x.features[k] = row[k];
        for (int k = 0; k < 64; ++k)
            x.events[k / 8][k % 8] = row[12 + k];
        for (int k = 0; k < 8; ++k)
            x.mask[k] = row[76 + k] != 0;
        auto b = std::chrono::steady_clock::now();
        sink += stream_linear(x, w);
        auto c = std::chrono::steady_clock::now();
        sink += stream_qkv(x, w);
        auto d = std::chrono::steady_clock::now();
        times[i * 3] = std::chrono::duration<double, std::micro>(b - a).count();
        times[i * 3 + 1] = std::chrono::duration<double, std::micro>(c - b).count();
        times[i * 3 + 2] = std::chrono::duration<double, std::micro>(d - c).count();
    }
    (void)sink;
}

extern "C" void stream_native_parent(float *features, int side, int resource, double age) {
    StreamInput x;
    for (int i = 0; i < 12; ++i)
        x.features[i] = features[i];
    for (int i = 0; i < 64; ++i)
        x.events[i / 8][i % 8] = features[12 + i];
    for (int i = 0; i < 8; ++i)
        x.mask[i] = features[76 + i] != 0;
    stream_parent(x, side, resource, age);
    for (int i = 0; i < 12; ++i)
        features[i] = x.features[i];
    for (int i = 0; i < 64; ++i)
        features[12 + i] = x.events[i / 8][i % 8];
    for (int i = 0; i < 8; ++i)
        features[76 + i] = x.mask[i];
}

extern "C" int stream_native_choose(
    double gain, int alternative, double cost_us, int calibrated, int pairs, double optimism, double extra
) {
    return stream_admitted_choice(gain, alternative, cost_us, calibrated, pairs, optimism, extra);
}

extern "C" void stream_native_frozen_weights(float *out) { std::memcpy(out, &STREAM_WEIGHTS, 502 * sizeof(float)); }
extern "C" const char *stream_native_frozen_sha() { return STREAM_WEIGHTS_SHA; }
