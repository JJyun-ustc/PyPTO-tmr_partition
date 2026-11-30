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
#pragma once
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "streaming_action.h"

namespace simpler::tmr {
constexpr int STREAM_FANIN = 128;
constexpr int STREAM_EVENTS = 8;
constexpr int STREAM_DIM = 8;
constexpr int STREAM_FEATURES = 12;
constexpr double STREAM_MAX_AGE_US = 5.0;
constexpr double STREAM_EXPIRY_US = 10.0;
struct StreamSpan {
    uint64_t key;
    int side;
    int kind;
    float samples[16];
};
struct StreamWeights {
    float mean[84], scale[84], linear[84];
    float event_mean[8], event_scale[8];
    float wq[8][12], wk[8][8], wv[8][8], output[8], bias, linear_bias;
    bool linear_admitted, qkv_admitted;
};
struct StreamInput {
    float features[12]{}, events[8][8]{};
    bool mask[8]{};
};
inline double stream_linear(const StreamInput &x, const StreamWeights &w) {
    double y = w.linear_bias;
    for (int i = 0; i < 84; ++i) {
        float value = i < 12 ? x.features[i] : (i < 76 ? x.events[(i - 12) / 8][(i - 12) % 8] : float(x.mask[i - 76]));
        y += (value - w.mean[i]) / (w.scale[i] > 0 ? w.scale[i] : 1) * w.linear[i];
    }
    return y;
}
inline double stream_qkv(const StreamInput &x, const StreamWeights &w) {
    float q[8]{}, z[8]{}, v[8][8]{}, logits[8]{}, top = -INFINITY;
    for (int d = 0; d < 8; ++d)
        for (int f = 0; f < 12; ++f)
            q[d] += (x.features[f] - w.mean[f]) / (w.scale[f] > 0 ? w.scale[f] : 1) * w.wq[d][f];
    for (int j = 0; j < 8; ++j) {
        if (!x.mask[j]) continue;
        float k[8]{};
        for (int d = 0; d < 8; ++d)
            for (int f = 0; f < 8; ++f) {
                float a = (x.events[j][f] - w.event_mean[f]) / (w.event_scale[f] > 0 ? w.event_scale[f] : 1);
                k[d] += a * w.wk[d][f];
                v[j][d] += a * w.wv[d][f];
            }
        for (int d = 0; d < 8; ++d)
            logits[j] += q[d] * k[d] / std::sqrt(8.0f);
        top = std::max(top, logits[j]);
    }
    if (!std::isfinite(top)) return w.bias;
    float denominator = 0;
    for (int j = 0; j < 8; ++j)
        if (x.mask[j]) {
            float a = std::exp(logits[j] - top);
            denominator += a;
            for (int d = 0; d < 8; ++d)
                z[d] += a * v[j][d];
        }
    double y = w.bias;
    for (int d = 0; d < 8; ++d)
        y += w.output[d] * z[d] / denominator;
    return y;
}
inline double
stream_remaining(const StreamSpan *table, int count, uint64_t key, int side, double elapsed = 0, int kind = 1) {
    // Quantile samples are sorted; only the surviving tail conditions on elapsed.
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (table[mid].key < key ||
            (table[mid].key == key && (table[mid].side < side || (table[mid].side == side && table[mid].kind < kind))))
            lo = mid + 1;
        else hi = mid;
    }
    if (lo == count || table[lo].key != key || table[lo].side != side || table[lo].kind != kind) return INFINITY;
    const auto &row = table[lo];
    int first = 0;
    while (first < 16 && row.samples[first] <= elapsed)
        ++first;
    if (first == 16) return INFINITY;
    int a = first + (16 - first - 1) / 2, b = first + (16 - first) / 2;
    return (row.samples[a] + row.samples[b]) / 2 - elapsed;
}
inline void stream_parent(StreamInput &x, int side, int resource, double age) {
    if (age >= STREAM_EXPIRY_US) side = -1;
    x.features[10] = side;
    x.mask[6] = false;
    for (auto &v : x.events[6])
        v = 0;
    if (side >= 0) {
        x.mask[6] = true;
        x.events[6][0] = 3;
        x.events[6][1] = side;
        x.events[6][2] = resource;
        x.events[6][3] = age / 100;
    }
}
inline StreamInput stream_features(
    const StreamCandidate *t, int n, int alt, const StreamSlot *slots, int count, int local, double now,
    const StreamJoin &join, const StreamPairResult &base, int predecessor_side = -1
) {
    if (now - t[alt].ready_us >= STREAM_EXPIRY_US) predecessor_side = -1;
    StreamInput x;
    int side = slots[local].side;
    double peer = INFINITY;
    for (int i = 0; i < count; ++i)
        if (slots[i].side != side && slots[i].resource == t[alt].resource) peer = std::min(peer, slots[i].available_us);
    x.features[0] = base.gain / 100;
    x.features[1] = t[0].span_us[side] / 100;
    x.features[2] = t[alt].span_us[side] / 100;
    x.features[3] = t[0].span_us[1 - side] / 100;
    x.features[4] = t[alt].span_us[1 - side] / 100;
    x.features[5] = std::isfinite(peer) ? std::max(0.0, peer - now) / 100 : 10;
    x.features[6] = std::max(0.0, now - t[alt].ready_us) / 100;
    x.features[7] = side;
    x.features[8] = base.used_join;
    x.features[9] = t[alt].resource;
    x.features[10] = predecessor_side;
    x.features[11] = 1;
    int e = 0;
    for (int i = 0; i < n && e < 8; ++i, ++e) {
        x.mask[e] = true;
        x.events[e][0] = 0;
        x.events[e][1] = i == alt;
        x.events[e][2] = t[i].resource;
        x.events[e][3] = t[i].span_us[0] / 100;
        x.events[e][4] = t[i].span_us[1] / 100;
        x.events[e][5] = std::max(0.0, now - t[i].ready_us) / 100;
    }
    for (int i = 0; i < count && e < 6; ++i, ++e) {
        if (slots[i].resource != t[alt].resource) {
            --e;
            continue;
        }
        x.mask[e] = std::isfinite(slots[i].available_us);
        x.events[e][0] = 1;
        x.events[e][1] = slots[i].side;
        x.events[e][2] = slots[i].resource;
        x.events[e][3] = std::isfinite(slots[i].available_us) ? std::max(0.0, slots[i].available_us - now) / 100 : 10;
    }
    stream_parent(x, predecessor_side, t[alt].resource, std::max(0.0, now - t[alt].ready_us));
    // Unknown joins have a missing mask, never the same encoding as a known empty join.
    if (join.complete && base.used_join) {
        x.mask[7] = true;
        x.events[7][0] = 2;
        x.events[7][1] = join.count;
        for (int q = 0; q < join.queued_count; ++q) {
            x.events[7][4] += join.queued[q].count;
            x.events[7][5] +=
                join.queued[q].count * (join.queued[q].task.span_us[0] + join.queued[q].task.span_us[1]) / 200;
        }
        for (int i = 0; i < join.count; ++i)
            if (join.candidate[i] < 0)
                x.events[7][3] =
                    std::max(x.events[7][3], float(std::max(0.0, join.committed_finish_us[i] - now) / 100));
    }
    return x;
}
inline int stream_admitted_choice(
    double gain, int alternative, double cost_us, bool calibrated, int pairs, double optimism, double extra
) {
    return cost_us <= 5 && calibrated && stream_admit(gain, optimism, pairs, extra) ? alternative : 0;
}
struct alignas(64) StreamResourceSummary {
    std::atomic<uint64_t> version{0}, stamp{0}, slots[2][48]{};
    std::atomic<uint32_t> count[2]{};
    void reset() {
        version.store(0);
        stamp.store(0);
        for (auto &c : count)
            c.store(0);
        for (auto &r : slots)
            for (auto &s : r)
                s.store(0);
    }
};
struct StreamDecisionTrace {
    uint64_t tick{0}, epoch{0}, task[3]{}, context_hash{0}, join_task{0};
    uint32_t dominated{0};
    double gains[3]{}, ends[2]{}, cost_us{0}, age_us{0}, c_gain{0};
    int n{0}, side{0}, chosen{0}, join_state{0}, reason{0};
    StreamInput input;
};
struct StreamEdgeRelease {
    uint64_t producer, consumer, tick;
};
struct alignas(64) StreamPolicyThread {
    volatile double shadow_sink{0};
    volatile int shadow_choice{0};
    uint64_t edge_count{0}, edge_dropped{0};
    StreamEdgeRelease edges[8192];
    StreamResourceSummary summary;
    uint64_t snapshots{0}, stale{0}, uninitialized{0}, missing_span{0}, no_slot{0}, no_gain_calibration{0};
    uint64_t policy_calls{0}, join_usable{0}, join_missing{0}, join_budget{0}, budget{0}, lane_full{0};
    uint64_t forced{0}, decisions_count{0}, cost_count{0}, cost_ticks[2048]{}, linear_ticks[2048]{}, qkv_ticks[2048]{};
    StreamDecisionTrace decisions[1024];
    void reset() {
        summary.reset();
        edge_count = edge_dropped = 0;
        snapshots = stale = uninitialized = missing_span = no_slot = no_gain_calibration = 0;
        policy_calls = join_usable = join_missing = join_budget = budget = lane_full = 0;
        forced = decisions_count = cost_count = 0;
    }
};
struct StreamPolicyState {
    std::atomic<int> forced_owner{-1};
    StreamPolicyThread threads[6];
    void reset() {
        forced_owner.store(-1);
        for (auto &t : threads)
            t.reset();
    }
};
}  // namespace simpler::tmr
