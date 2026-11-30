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
#include "scheduler_context.h"
#include "stream_calibration.h"

#include <algorithm>
#include <cinttypes>
#include <limits>

#include "common.h"  // debug_assert

#include "common/unified_log.h"
#include "aicpu/aicpu_device_config.h"
#include "aicpu/device_time.h"
#include "aicpu/platform_regs.h"
#include "callable.h"
#include "common/chip_swimlane_profiling.h"
#include "common/memory_barrier.h"
#include "common/platform_config.h"
#include "runtime_core.h"
#include "runtime.h"
#include "spin_hint.h"

// Performance profiling headers
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/pmu_collector_aicpu.h"
#include "aicpu/args_dump_aicpu.h"

#ifndef unlikely
#define unlikely(x) __builtin_expect(!!(x), 0)
#endif

// AICore materializes args[] from src_payload on the gated path using the
// byte offsets in dispatch_payload.h (the AICore .o cannot see TaskPayload).
// Pin those constants to the real layout here, where the struct is fully visible.
static_assert(offsetof(TaskPayload, tensor_count) == TASKPAYLOAD_TENSOR_COUNT_OFFSET);
static_assert(offsetof(TaskPayload, scalar_count) == TASKPAYLOAD_SCALAR_COUNT_OFFSET);
static_assert(offsetof(TaskPayload, tensors) == TASKPAYLOAD_TENSORS_OFFSET);
static_assert(offsetof(TaskPayload, scalars) == TASKPAYLOAD_SCALARS_OFFSET);
static_assert(sizeof(simpler::tmr::Tensor) == TASKPAYLOAD_TENSOR_STRIDE);

// =============================================================================
// Dispatch helpers
// =============================================================================

namespace {
inline constexpr int32_t DEFERRED_RELEASE_CAP = 256;
}

// The early-dispatch core bitmask (EARLY_DISPATCH_CORE_MASK_WORDS * 64 bits) must cover
// every global core_id, and the per-core doorbell table is sized to match.
static_assert(
    RUNTIME_MAX_WORKER <= EARLY_DISPATCH_CORE_MASK_WORDS * 64, "staged_core_mask too small for RUNTIME_MAX_WORKER cores"
);

const char *SchedulerContext::shape_name(ResourceShape shape) {
    switch (shape) {
    case ResourceShape::AIC:
        return "AIC";
    case ResourceShape::AIV:
        return "AIV";
    case ResourceShape::MIX:
        return "MIX";
    case ResourceShape::DUMMY:
        return "DUMMY";
    }
    return "UNKNOWN";
}

bool SchedulerContext::has_idle_in_other_threads(int32_t self_thread_idx, ResourceShape shape) const {
    // Cross-thread read of peer trackers without explicit synchronization. The
    // backing `core_states_` is a naturally aligned uint64_t; aarch64 guarantees
    // single-copy atomicity for an 8-byte aligned load, so no torn read. The
    // value is consumed only as a scheduling *hint* — a stale read at worst
    // causes one missed/extra pending dispatch, corrected on the next iteration.
    // Drain-mode cross-thread writes are serialized by handle_drain_mode's ack
    // barrier (all peers spin out of the dispatch path before any tracker
    // mutation), so this routine is never racing the drain worker.
    for (int32_t t = 0; t < active_sched_threads_; t++) {
        if (t == self_thread_idx) continue;
        if (core_trackers_[t].get_idle_core_offset_states(shape).has_value()) {
            return true;
        }
    }
    return false;
}

int SchedulerContext::pop_ready_tasks_batch(
    ChipReadyQueue *queues, ResourceShape shape, int32_t thread_idx, ChipTaskSlotState **out, int max_count,
    bool immediate
) {
    if (sched_->qkv.mode >= 7 && sched_->qkv.mode <= 15 && queues == sched_->ready_queues &&
        static_cast<int>(shape) < 2) {
        auto &stats = sched_->qkv.trace.streaming[thread_idx];
        int count = 0;
        bool sample = sched_->qkv.trace.level && (stats.pops & 31) == 0;
        uint64_t begin = sample ? get_sys_cnt_aicpu() : 0;
        ++stats.pops;
        ChipReadyQueue *lanes[3] = {
            &sched_->streaming_lane(shape, 0), &sched_->streaming_lane(shape, 1), &sched_->streaming_lane(shape, 2)
        };
        for (int bi = 0; bi < max_count; ++bi) {
            ChipReadyQueue::HeadToken heads[3];
            int best = -1, visible = 0;
            uint64_t oldest = UINT64_MAX, oldest_id = UINT64_MAX;
            for (int q = 0; q < 3; ++q) {
                if (!lanes[q]->observe_head(heads[q])) continue;
                ++visible;
                uint64_t ready = 0;
                if (heads[q].record && heads[q].record <= simpler::tmr::QKV_TRACE_TASKS)
                    ready = sched_->qkv.trace.tasks[heads[q].record - 1].ready.load(std::memory_order_acquire);
                uint64_t id = heads[q].record && heads[q].record <= simpler::tmr::QKV_TRACE_TASKS ?
                                  sched_->qkv.trace.tasks[heads[q].record - 1].task :
                                  0;
                if (best < 0 || ready < oldest || (ready == oldest && id < oldest_id)) {
                    best = q;
                    oldest = ready;
                    oldest_id = id;
                }
            }
            stats.heads += visible;
            if (best < 0) {
                ++stats.empty;
                break;
            }
            if (visible == 1) ++stats.single;
            else {
                ++stats.multiple;
                if (sched_->qkv.mode != 7 && !simpler::tmr::STREAM_BOARD_CALIBRATED) ++stats.no_calibration;
            }
            int default_lane = best;
            if (visible > 1 && sched_->qkv.mode != 7) {
                uint64_t indices[3]{};
                int map[3]{}, n = 0;
                map[n] = best;
                indices[n++] = heads[best].record;
                for (int q = 0; q < 3; ++q)
                    if (q != best && heads[q].record) {
                        map[n] = q;
                        indices[n++] = heads[q].record;
                    }
                if (n > 1) best = map[choose_stream_head(thread_idx, shape, indices, n, immediate)];
            }
            auto *owned = lanes[best]->consume_exact(heads[best]);
            if (!owned) {
                ++stats.race;
                break;
            }
            if (heads[best].record && heads[best].record <= simpler::tmr::QKV_TRACE_TASKS) {
                const auto &record = sched_->qkv.trace.tasks[heads[best].record - 1];
                always_assert(record.task == TaskId::to_uint64(owned->task->task_id));
                always_assert(owned->payload->placement.group == heads[best].record);
            }
            if (auto *record = sched_->qkv_record(*owned)) record->stream_override = best != default_lane;
            out[count++] = owned;
            ++stats.claimed;
        }
        if (sample && stats.sample_count < 2048) stats.samples[stats.sample_count++] = get_sys_cnt_aicpu() - begin;
        return count;
    }
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#if SIMPLER_SCHED_PROFILING
    extern uint64_t g_sched_pop_atomic_count[], g_sched_pop_wait_cycle[];
    uint64_t t_pop_start = get_sys_cnt_aicpu();
    int count = sched_->get_ready_tasks_batch(
        queues, shape, out, max_count, g_sched_pop_atomic_count[thread_idx], g_sched_pop_wait_cycle[thread_idx]
    );
    chip_swimlane.sched_dispatch_pop_cycle += (get_sys_cnt_aicpu() - t_pop_start);
#else
    int count = sched_->get_ready_tasks_batch(queues, shape, out, max_count);
#endif
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        if (count > 0) {
            chip_swimlane.pop_hit += count;
        } else {
            chip_swimlane.pop_miss++;
        }
    }
#else
    (void)thread_idx;
    int count = sched_->get_ready_tasks_batch(queues, shape, out, max_count);
#endif
    if (sched_->qkv.trace.level == 2 && queues == sched_->ready_queues && static_cast<int>(shape) < 2) {
        for (int i = 0; i < count; ++i) {
            auto &task = *out[i];
            if (task.logical_block_num != 1 || task.task_attrs.requires_sync_start() ||
                task.task_attrs.has_predicate() || task.task->target_aicpu_cluster >= 0)
                continue;
            auto *record = sched_->qkv_record(task);
            if (record == nullptr || record->observation_ts) continue;
            record->observation_ts = get_sys_cnt_aicpu();
            record->captured_epoch = sched_->qkv.trace.published_epoch.load(std::memory_order_acquire);
            uint64_t overflow_epoch = record->successor_overflow.load(std::memory_order_acquire);
            if (overflow_epoch && overflow_epoch <= record->captured_epoch) record->visibility_state = 3;
            else
                for (int k = 0; k < 2; ++k) {
                    uint32_t index = record->successors[k].load(std::memory_order_acquire);
                    if (!index || index > simpler::tmr::QKV_TRACE_TASKS) continue;
                    const auto &join = sched_->qkv.trace.tasks[index - 1];
                    // The successor index may publish before submission metadata commits.
                    if (join.submit_epoch > record->captured_epoch) continue;
                    uint64_t registered = join.registered_epoch.load(std::memory_order_acquire);
                    record->observed_successor[k] = index;
                    record->observed_registration[k] = registered <= record->captured_epoch ? registered : 0;
                    if (!registered || registered > record->captured_epoch) {
                        record->visibility_state = record->visibility_state ? record->visibility_state : 1;
                        continue;
                    }
                    record->observed_successor[k] = index;
                    record->observed_registration[k] = registered;
                    if (join.predecessor_count <= 128) {
                        record->visibility_state = 2;
                        record->visible_join = index;
                        break;
                    }
                    record->visibility_state = 4;  // complete but exceeds the explicit fanin budget
                }
        }
    }
    return count;
}

void SchedulerContext::init_qkv(Runtime *runtime, SchedulerState *state) {
    auto &q = state->qkv;
    q.mode = runtime->dev.qkv_batch;
    q.enabled = q.mode > 0 && q.mode < 7;
    for (int r = 0; r < 2; ++r) {
        state->ready_queues[r].observe_metadata = q.mode >= 7 && q.mode <= 15;
        for (int c = 0; c < 2; ++c)
            state->streaming_preference_queues[c][r].observe_metadata = q.mode >= 7 && q.mode <= 15;
    }
    q.trace.level = runtime->dev.qkv_trace_level;
    q.schedulers = sched_thread_num_;
    if (!q.enabled && !q.trace.level && q.mode < 7) return;
    always_assert(q.schedulers <= simpler::tmr::QKV_THREADS);
    for (int t = 0; t < q.schedulers; ++t) {
        int c = aicpu_cluster_ids_[t];
        q.side[t] = c;
        always_assert(c >= 0 && c < 2);
        // O may run before S has handshaked and initialized its CoreTracker.
        // Derive the static assignment from the same round-robin contract as
        // assign_own_clusters; dynamic words remain unavailable until S writes.
        uint32_t clusters = 0;
        for (int ci = t; ci < cores_total_num_ / PLATFORM_CORES_PER_BLOCKDIM; ci += active_sched_threads_)
            ++clusters;
        q.capacity[c][0] += clusters;
        q.capacity[c][1] += 2 * clusters;
        for (int channel = 2; channel < simpler::tmr::QKV_CHANNELS; ++channel)
            q.capacity[c][channel] += clusters;
    }
}

void SchedulerContext::publish_partition_resources(int32_t thread_idx) {
    bool tracing = false;
#if SIMPLER_DFX
    tracing = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
#endif
    uint64_t begin = tracing ? get_sys_cnt_aicpu() : 0;
    auto &feedback = sched_->placement_feedback.threads[thread_idx];
    auto &tracker = core_trackers_[thread_idx];
    const int side = aicpu_cluster_ids_[thread_idx];
    feedback.cluster.store(side, std::memory_order_relaxed);
    bool leader = true;
    for (int t = 0; t < thread_idx; ++t)
        if (aicpu_cluster_ids_[t] == side) leader = false;
    for (int i = 0; i < simpler::tmr::PARTITION_SHAPES; ++i) {
        ResourceShape shape = static_cast<ResourceShape>(i);
        uint64_t capacity = tracker.resource_capacity(shape);
        uint64_t idle = shape == ResourceShape::DUMMY ?
                            1 :
                            tracker.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::IDLE).count();
        uint64_t pending = shape == ResourceShape::DUMMY ?
                               0 :
                               tracker.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::PENDING).count();
        feedback.summary[i].resources.store(
            capacity | ((idle + pending) << 8) | (idle << 16), std::memory_order_relaxed
        );
        if (leader) {
            uint64_t depth = shape == ResourceShape::DUMMY ? sched_->cluster_dummy_queues[side].size() :
                                                             sched_->cluster_ready_queues[side][i].size() +
                                                                 sched_->auto_ready_queues[side][i].size();
            uint64_t common =
                shape == ResourceShape::DUMMY ? sched_->dummy_ready_queue.size() : sched_->ready_queues[i].size();
            int total = sched_->placement_feedback.schedulers[0] + sched_->placement_feedback.schedulers[1];
            if (total) depth += common * sched_->placement_feedback.schedulers[side] / total;
            sched_->placement_feedback.side_queue[side][i].store(
                depth | (uint64_t(idle != 0) << 32), std::memory_order_relaxed
            );
        }
    }
    if (tracing) {
        feedback.trace.ticks[0] += get_sys_cnt_aicpu() - begin;
        ++feedback.trace.calls[0];
    }
}

uint64_t SchedulerContext::observe_partition_task(int32_t thread_idx, ChipTaskSlotState &slot_state, bool to_pending) {
    bool tracing = false;
#if SIMPLER_DFX
    tracing = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
#endif
    uint64_t begin = tracing ? get_sys_cnt_aicpu() : 0;
    auto observe = [&]() -> uint64_t {
        auto &metadata = slot_state.payload->placement;
        bool adaptive = metadata.scope != 0;
        bool sample = adaptive && !sched_->placement_feedback.calibration_done.load(std::memory_order_acquire);
        bool record = sample;
#if SIMPLER_DFX
        record = record || chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
#endif
        // Actual first pickup is independent of the original placement preference.
        // Single-block tasks have one execution side; multi-block stay bound.
        if (adaptive || sched_->placement_feedback.enabled.load(std::memory_order_acquire)) {
            int expected = -1;
            metadata.dispatch_cluster.compare_exchange_strong(
                expected, aicpu_cluster_ids_[thread_idx], std::memory_order_release
            );
        }
        if (!record) return 0;
        uint64_t ready = slot_state.payload->ready_queue_timestamp.exchange(0, std::memory_order_relaxed);
        if (!ready) return 0;
        uint64_t now = get_sys_cnt_aicpu();
        if (sample && !(metadata.reserved & simpler::tmr::PARTITION_OBSERVED)) {
            metadata.reserved |= simpler::tmr::PARTITION_OBSERVED;
            int cluster = aicpu_cluster_ids_[thread_idx];
            uint64_t n = static_cast<uint64_t>(sched_->placement_feedback.schedulers[cluster]);
            if (n == 0) n = 1;
            uint64_t wait_ns = sys_cnt_ticks_to_ns(now - ready, get_sys_cnt_aicpu_frequency_hz());
            int metric = -1;
            uint64_t cost = 0;
            if (metadata.ready_depth > 0) {
                metric = 0;
                cost = wait_ns * n / (n + metadata.ready_depth);
            } else if ((metadata.reserved & simpler::tmr::PARTITION_IDLE_AT_PUBLISH) && !to_pending &&
                       wait_ns <= 5000 && metadata.release_tick && ready >= metadata.release_tick &&
                       metadata.release_cluster >= 0 && metadata.release_cluster < 2) {
                uint64_t preparation =
                    sys_cnt_ticks_to_ns(ready - metadata.release_tick, get_sys_cnt_aicpu_frequency_hz());
                if (preparation <= 20000) {
                    metric = ((metadata.reserved & simpler::tmr::PARTITION_FROM_O) ? 1 : 3) + metadata.release_cluster;
                    cost = preparation + wait_ns;
                }
            }
            auto &bucket = sched_->placement_feedback.threads[thread_idx]
                               .samples[static_cast<int>(slot_state.active_mask.to_shape())];
            bucket.add(metric, cost);
            if (metric >= 1 && metric <= 4) bucket.add(5, wait_ns, false);
        }
#if SIMPLER_DFX
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
            chip_swimlane_aicpu_record_task_phase(
                thread_idx, SchedPhaseKind::ReadyWait, ready, now, 0, slot_state.task->task_id
            );
        }
#endif
        return ready;
    };
    uint64_t result = observe();
    if (tracing) {
        auto &trace = sched_->placement_feedback.threads[thread_idx].trace;
        trace.ticks[1] += get_sys_cnt_aicpu() - begin;
        ++trace.calls[1];
    }
    return result;
}

void SchedulerContext::build_payload(
    DispatchPayload &dispatch_payload, ChipTaskSlotState &slot_state, SubtaskSlot subslot, int32_t block_idx,
    bool force_gate
) {
    int32_t slot_idx = static_cast<int32_t>(subslot);
    uint64_t callable_addr = get_function_bin_addr(slot_state.task->kernel_id[slot_idx]);
    const CoreCallable *callable = reinterpret_cast<const CoreCallable *>(callable_addr);
    dispatch_payload.function_bin_addr = callable->resolved_addr();
    auto &payload = *slot_state.payload;
    // A claimed early-stage range stays gated even if producer completion flips
    // the shared state before this payload is built. All other dispatches run on
    // pickup.
    if (SchedulerState::should_gate_early_dispatch(
            force_gate, payload.early_dispatch_state.load(std::memory_order_relaxed)
        )) {
        // Gated task: hand the idle AICore the source payload (non-zero = gate) and
        // let it fill args[0..num_args) itself during its doorbell wait, instead of
        // paying the arg-vector write on this scheduler thread.
        dispatch_payload.src_payload = reinterpret_cast<uint64_t>(&payload);
    } else {
        // Ready task: fill args here; src_payload = 0 signals AICore to run on pickup.
        dispatch_payload.src_payload = 0;
        int n = 0;
        for (int32_t i = 0; i < payload.tensor_count; i++) {
            dispatch_payload.args[n++] = reinterpret_cast<uint64_t>(&payload.tensors[i]);
        }
        for (int32_t i = 0; i < payload.scalar_count; i++) {
            dispatch_payload.args[n++] = payload.scalars[i];
        }
    }
    dispatch_payload.local_context.block_idx = block_idx;
    dispatch_payload.local_context.block_num = slot_state.logical_block_num;
    // AsyncCtx's slab pointers + capacity are prefilled once per (core, buf_idx)
    // in init(); only task_token varies per dispatch. deferred_slab is never null
    // on this path, so task_token is always the live task id (matches the old
    // AsyncCtx::make(non-null) result). args[PAYLOAD_LOCAL_CONTEXT_INDEX] /
    // [PAYLOAD_GLOBAL_CONTEXT_INDEX] are per-(core, buf_idx) constants, also
    // prefilled in init().
    dispatch_payload.local_context.async_ctx.task_token = slot_state.task->task_id;
}

SchedulerContext::PublishHandle SchedulerContext::prepare_subtask_to_core(
    int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, SubtaskSlot subslot, bool to_pending,
    int32_t block_idx, bool force_gate
) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    auto core_id = tracker.get_core_id_by_offset(core_offset);
    auto *qkv_record = sched_->qkv_record(slot_state);
    if (qkv_record && slot_state.logical_block_num == 1 && qkv_record->shape < 2) {
        int group_aic = tracker.get_core_id_by_offset((core_offset / 3) * 3);
#if SIMPLER_DFX
        int physical = physical_core_ids_[group_aic];
#else
        int physical = core_exec_states_[group_aic].physical_core_id;
#endif
        qkv_record->physical_group.store(physical);
    }
    if (qkv_record && sched_->qkv.trace.level == 3 && qkv_record->shape < 2) {
        auto shape = static_cast<ResourceShape>(qkv_record->shape);
        qkv_record->features[0][0] = tracker.resource_capacity(shape);
        qkv_record->features[0][1] = tracker.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::IDLE).count();
        qkv_record->features[0][2] = tracker.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::PENDING).count();
        qkv_record->features[0][3] = to_pending;
        qkv_record->features[0][4] = static_cast<int>(subslot);
        uint64_t oldest = get_sys_cnt_aicpu();
        bool valid = true;
        for (int t = 0; t < sched_->qkv.schedulers; ++t) {
            auto &row = sched_->qkv.threads[t];
            uint64_t stamp = row.stamp.load(std::memory_order_acquire);
            int side = sched_->qkv.side[t];
            for (int resource = 0; resource < 2; ++resource) {
                uint64_t word = row.resources[resource].load(std::memory_order_acquire);
                qkv_record->features[1][resource * 2 + side] += (word >> 16) & 255;
                if (!stamp || !word) valid = false;
            }
            if (stamp < oldest) oldest = stamp;
        }
        qkv_record->summary_age = get_sys_cnt_aicpu() - oldest;
        qkv_record->features[1][4] = valid;
    }
    bool qkv_start_now =
        !to_pending && !force_gate &&
        slot_state.payload->early_dispatch_state.load(std::memory_order_relaxed) != EARLY_DISPATCH_STAGING;
    (void)observe_partition_task(thread_idx, slot_state, to_pending);
    CoreExecState &core_exec_state = core_exec_states_[core_id];

    core_exec_state.dispatch_seq++;
    uint32_t reg_task_id = core_exec_state.dispatch_seq & TASK_ID_MASK;
    static_assert(
        (TASK_ID_MASK - AICORE_EXIT_SIGNAL + 1) % 2 == 0, "Sentinel skip must be even to preserve dual-buffer parity"
    );
    if (reg_task_id >= AICORE_EXIT_SIGNAL) {
        core_exec_state.dispatch_seq += (TASK_ID_MASK - reg_task_id + 1);
        reg_task_id = core_exec_state.dispatch_seq & TASK_ID_MASK;
    }

    uint32_t buf_idx = reg_task_id & 1u;
    DispatchPayload &payload = payload_per_core_[core_id][buf_idx];
    // The deferred_slab is NOT reset here: it is init-cleared once and the
    // completion path re-clears count only after a task actually recorded a
    // deferred completion (count > 0), which is rare. A non-deferred task never
    // touches count/error_code, so the slab stays clean without a per-dispatch
    // write — keeping this cold per-core line off the dispatch path.
    build_payload(payload, slot_state, subslot, block_idx, force_gate);

    if (to_pending) {
        core_exec_state.pending_subslot = subslot;
        core_exec_state.pending_slot_state = &slot_state;
        core_exec_state.pending_reg_task_id = static_cast<int32_t>(reg_task_id);
    } else {
        core_exec_state.running_subslot = subslot;
        core_exec_state.running_slot_state = &slot_state;
        core_exec_state.running_reg_task_id = static_cast<int32_t>(reg_task_id);
        tracker.change_core_state(core_offset);
    }
    tracker.set_pending_occupied(core_offset);

    LOG_DEBUG(
        "Thread %d: Dispatched %s %s task 0x%" PRIx64 " kernel_id=[%d,%d,%d] block_idx=%d/total_blocks=%d to"
        " core_offset=%d core_id=%d reg_task_id=%u",
        thread_idx, to_pending ? "pending" : "idle", subslot_name(subslot), TaskId::to_uint64(slot_state.task->task_id),
        slot_state.task->kernel_id[0], slot_state.task->kernel_id[1], slot_state.task->kernel_id[2], block_idx,
        slot_state.logical_block_num, core_offset, core_id, reg_task_id
    );

    // AICore buffer rotation lives on the dispatch path: count this dispatch
    // and rotate before write_reg when we're about to cross a BUFFER_SIZE
    // boundary. The just-filled buffer is not handed to the host here — it is
    // released once AICore ACKs this boundary dispatch (see the ACK hook in
    // check_running_cores_for_completion), because FIN precedes the swimlane
    // record on this runtime. `reg_task_id` is passed as that ACK gate. Gated on
    // the same enable bit as flush so level=1 (TASK_TIMING-only) participates.
#if SIMPLER_DFX
    if (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED) {
        chip_swimlane_aicpu_on_aicore_dispatch(core_id, thread_idx, reg_task_id);
    }
#endif

    uint64_t *dispatch_timestamp_slot = nullptr;
#if SIMPLER_DFX
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
        dispatch_timestamp_slot =
            to_pending ? &core_exec_state.pending_dispatch_timestamp : &core_exec_state.running_dispatch_timestamp;
    }
#endif

    return PublishHandle{
        core_exec_state.reg_addr,
        reg_task_id,
        core_offset,
        dispatch_timestamp_slot,
        slot_state.task_attrs.timing_slot(),
        qkv_record,
        qkv_start_now,
        aicpu_cluster_ids_[thread_idx]
    };
}

int SchedulerContext::prepare_block_for_dispatch(
    int32_t thread_idx, int32_t core_offset, ChipTaskSlotState &slot_state, ResourceShape shape, bool to_pending,
    int32_t block_idx, PublishHandle *out_handles, bool force_gate
) {
#if SIMPLER_DFX
    if (is_dump_args_enabled()) {
        dump_args_for_task<SUBTASK_SLOT_COUNT>(
            thread_idx, *slot_state.task, *slot_state.payload, slot_state.active_mask, ArgsDumpStage::BEFORE_DISPATCH,
            [](ActiveMask active_mask, int raw_subtask_id) {
                return active_mask.subtask_active(static_cast<SubtaskSlot>(raw_subtask_id));
            },
            [this](int32_t func_id) {
                return get_function_bin_addr(func_id);
            }
        );
    }
#endif
    CoreTracker &tracker = core_trackers_[thread_idx];
    if (shape == ResourceShape::MIX) {
        uint8_t cmask = slot_state.active_mask.core_mask();
        int n = 0;
        // Per-core slot placement (#1308): an idle used core takes its running slot
        // (tracked by the completion poller), a busy used core takes its gated pending slot
        // (promoted on completion). Gated sync_start staging relies on this — it passes
        // to_pending=true so every busy core opts into a pending slot; the non-zero
        // src_payload gate keeps the whole cohort waiting for the rendezvous.
        if (cmask & SUBTASK_MASK_AIC) {
            bool p = to_pending && !tracker.is_aic_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aic_core_offset(core_offset), slot_state, SubtaskSlot::AIC, p, block_idx,
                force_gate
            );
        }
        if (cmask & SUBTASK_MASK_AIV0) {
            bool p = to_pending && !tracker.is_aiv0_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aiv0_core_offset(core_offset), slot_state, SubtaskSlot::AIV0, p, block_idx,
                force_gate
            );
        }
        if (cmask & SUBTASK_MASK_AIV1) {
            bool p = to_pending && !tracker.is_aiv1_core_idle(core_offset);
            out_handles[n++] = prepare_subtask_to_core(
                thread_idx, tracker.get_aiv1_core_offset(core_offset), slot_state, SubtaskSlot::AIV1, p, block_idx,
                force_gate
            );
        }
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += __builtin_popcount(cmask);
#endif
        return n;
    } else if (shape == ResourceShape::AIC) {
        out_handles[0] = prepare_subtask_to_core(
            thread_idx, core_offset, slot_state, SubtaskSlot::AIC, to_pending, block_idx, force_gate
        );
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += 1;
#endif
        return 1;
    } else {
        out_handles[0] = prepare_subtask_to_core(
            thread_idx, core_offset, slot_state, SubtaskSlot::AIV0, to_pending, block_idx, force_gate
        );
#if SIMPLER_DFX
        sched_chip_swimlane_[thread_idx].phase_dispatch_count += 1;
#endif
        return 1;
    }
}

void SchedulerContext::dispatch_shape(
    int32_t thread_idx, ChipReadyQueue *disp_queues, ResourceShape shape, CoreTracker::DispatchPhase phase,
    CoreTracker &tracker, bool &entered_drain, bool &made_progress, bool &try_pushed, bool remote
) {
#if SIMPLER_SCHED_PROFILING
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
#endif
    if (entered_drain) return;

    bool is_pending = (phase == CoreTracker::DispatchPhase::PENDING);
    bool is_mix = (shape == ResourceShape::MIX);
    auto cores = is_mix ? tracker.get_cluster_offset_states() : tracker.get_dispatchable_cores(shape, phase);
    if (!cores.has_value()) return;

    while (cores.has_value() && !entered_drain) {
        int want = (remote || (sched_->qkv.mode >= 7 && sched_->qkv.mode <= 15 && disp_queues == sched_->ready_queues &&
                               !is_mix)) ?
                       1 :
                       cores.count();
        ChipTaskSlotState *batch[CoreTracker::MAX_CLUSTERS * 3];
        int got = pop_ready_tasks_batch(disp_queues, shape, thread_idx, batch, want, !is_pending && !remote);
        if (got == 0) break;

        // sync_start exclusion gate.
        //
        // When the popped batch contains a sync_start task we MUST publish each
        // prior task with its own wmb so AICore receives them with time
        // separation. The drain coordinator's `count_global_available()` check
        // reads the per-thread CoreTracker, and although `prepare_block_for_dispatch`
        // marks cores occupied synchronously, the head-start between successive
        // tasks is what lets the surrounding completion loop catch up on FINs in
        // the retry window when the sync_start task hits insufficient resources.
        // Bursting all prior tasks at the end of the pop (cross-task batching)
        // collapses that head-start and causes spmd_sync_start_stress to time
        // out via 507018 on ~40% of runs — see
        // docs/investigations/2026-06-cross-task-batched-publish.md.
        //
        // When the batch carries no sync_start task, no drain entry can happen
        // in this pop, so we hoist `handles[]`, `wmb()`, and the publish loop
        // out of the per-task body. One wmb amortizes across all tasks and one
        // dispatch_ts is shared, which restores ~60 ns first-to-last AICore
        // start span for single-block decode kernels (out_proj, q_proj, ...).
        // Detection is a single mask check per task — cheap relative to even
        // one register write.
        bool any_sync_start = false;
        for (int bi = 0; bi < got; bi++) {
            if (batch[bi]->task_attrs.requires_sync_start()) {
                any_sync_start = true;
                break;
            }
        }

        // handles[] is sized for the MIX worst case: total claims across the
        // pop bounded by `cores.count() ≤ MAX_CLUSTERS`, and each block
        // contributes ≤ 3 subtasks for MIX.
        PublishHandle handles[CoreTracker::MAX_CLUSTERS * 3];
        int handle_count = 0;
        bool dispatched_any = false;
        // Logical block ranges published by this pop. AIV can pop two entries per
        // cluster, so this ledger has the same worst-case bound as handles[].
        ChipTaskSlotState *published_list[CoreTracker::MAX_CLUSTERS * 3];
        int16_t published_counts[CoreTracker::MAX_CLUSTERS * 3];
        int published_n = 0;
#if SIMPLER_SCHED_PROFILING
        uint64_t t_setup_start = get_sys_cnt_aicpu();
#endif

        // Flush prepared-but-unpublished handles. Required before
        // `enter_drain_mode` so the drain coordinator sees cores as occupied,
        // and at the per-task boundary when `any_sync_start` is true.
        auto flush_publish = [&]() {
            if (handle_count == 0) return;
            wmb();
            uint64_t dispatch_ts = 0;
#if SIMPLER_DFX
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHEDULE_TIMING) {
                dispatch_ts = get_sys_cnt_aicpu();
            }
#endif
            for (int i = 0; i < handle_count; i++) {
                publish_subtask_to_core(handles[i], dispatch_ts, thread_idx);
            }
            handle_count = 0;
            made_progress = true;
        };

        for (int bi = 0; bi < got; bi++) {
            ChipTaskSlotState *slot_state = batch[bi];
            if (slot_state->task->target_aicpu_cluster >= 0 && !slot_state->payload->placement.scope &&
                slot_state->payload->placement.reserved != 2) {
                LOG_DEBUG(
                    "AICPU_PLACEMENT task=%llu target=%d actual=%d scheduler=%d",
                    static_cast<unsigned long long>(TaskId::to_uint64(slot_state->task->task_id)),
                    slot_state->task->target_aicpu_cluster, aicpu_cluster_ids_[thread_idx], thread_idx
                );
            }
            CoreTracker::BitStates selected_mix_clusters(0ULL);

            if (is_mix) {
                auto candidates = cores;
                uint8_t cmask = slot_state->active_mask.core_mask();
                auto wanted = is_pending ? CoreTracker::MixPlacement::PENDING : CoreTracker::MixPlacement::RUNNING;
                while (candidates.has_value()) {
                    int32_t cluster_offset = candidates.pop_first();
                    if (tracker.classify_mix_cluster(cluster_offset, cmask) == wanted) {
                        selected_mix_clusters |= CoreTracker::BitStates(1ULL << cluster_offset);
                    }
                }
                if (!selected_mix_clusters.has_value()) {
                    disp_queues[static_cast<int32_t>(shape)].push(slot_state);
                    continue;
                }
            }

            // (Early-dispatch pre-staged tasks never reach this ready-pop: they are
            // released by their doorbell in release_fanin_and_check_ready the
            // instant their last producer completes — see try_early_dispatch_release.)

            if (slot_state->task_attrs.requires_sync_start()) {
                if (is_pending) {
                    disp_queues[static_cast<int32_t>(shape)].push(slot_state);
                    continue;
                }
                int32_t available = is_mix ? selected_mix_clusters.count() : cores.count();
                if (available < slot_state->logical_block_num) {
                    flush_publish();
                    if (!enter_drain_mode(slot_state, slot_state->logical_block_num)) {
                        disp_queues[static_cast<int32_t>(shape)].push(slot_state);
                    }
                    for (int rem = bi + 1; rem < got; rem++) {
                        disp_queues[static_cast<int32_t>(shape)].push(batch[rem]);
                    }
                    entered_drain = true;
                    break;
                }
            }

            if (!cores.has_value()) {
                flush_publish();
                // These came off this queue and no other owner holds them, so a
                // drop would lose them: retry until the space they vacated is
                // free again.
                while (!disp_queues[static_cast<int32_t>(shape)].push_batch(&batch[bi], got - bi)) {}
                break;
            }

            // Claim a contiguous range of blocks, hand the slot back to the
            // ready queue immediately, then perform the expensive dispatches.
            // This lets other schedulers concurrently claim and dispatch the
            // remaining blocks of the same SPMD task instead of spinning while
            // this thread fills all its own cores. Only local `start + b` is
            // read after the push — `next_block_idx` may already be advanced
            // by another scheduler that popped the slot.
            int32_t available = is_mix ? selected_mix_clusters.count() : cores.count();
            int32_t start = 0;
            int32_t claim = slot_state->claim_block_range(slot_state->logical_block_num, available, start);
            if (claim == 0) continue;
            if (sched_->qkv.mode >= 7 && sched_->qkv.mode <= 15 && static_cast<int>(shape) < 2 &&
                slot_state->logical_block_num == 1 && !slot_state->task_attrs.requires_sync_start() &&
                !slot_state->task_attrs.has_predicate() && slot_state->task->target_aicpu_cluster < 0 &&
                !slot_state->payload->placement.scope)
                ++sched_->qkv.trace.streaming[thread_idx].eligible_claimed;
            if (auto *record = sched_->qkv_record(*slot_state)) {
                simpler::tmr::QkvTaskTrace::first(record->claim, get_sys_cnt_aicpu());
                if (record->stream_override) ++sched_->qkv.trace.streaming[thread_idx].overrides;
            }
            if (slot_state->payload->placement.reserved == 2) {
                auto &row = sched_->qkv.threads[thread_idx];
                int side = slot_state->task->target_aicpu_cluster;
                always_assert(side == aicpu_cluster_ids_[thread_idx]);
                auto &taken =
                    row.taken[side]
                             [simpler::tmr::qkv_channel(static_cast<int>(shape), slot_state->active_mask.core_mask())];
                taken.store(taken.load(std::memory_order_relaxed) + claim, std::memory_order_relaxed);
                ++row.dispatched[side];
            }
            if (slot_state->payload->placement.reserved == 3) {
                auto &counter = sched_->qkv.threads[thread_idx].shared_taken[simpler::tmr::qkv_channel(
                    static_cast<int>(shape), slot_state->active_mask.core_mask()
                )];
                counter.store(counter.load(std::memory_order_relaxed) + claim, std::memory_order_relaxed);
            }
            dispatched_any = true;
            try_pushed = true;

            published_list[published_n] = slot_state;
            published_counts[published_n] = static_cast<int16_t>(claim);
            published_n++;

            if (start + claim < slot_state->logical_block_num) {
                disp_queues[static_cast<int32_t>(shape)].push(slot_state);
            }

            for (int32_t b = 0; b < claim; b++) {
                auto core_offset = is_mix ? selected_mix_clusters.pop_first() : cores.pop_first();
                if (is_mix) {
                    cores.clear_bit(core_offset);
                }
                handle_count += prepare_block_for_dispatch(
                    thread_idx, core_offset, *slot_state, shape, is_pending, start + b, &handles[handle_count]
                );
            }

            // Sync_start exclusion: flush per task so prior tasks have head-
            // start time before any sync_start drain check. Normal batches
            // fall through and accumulate for one cross-task flush at the
            // end of the pop.
            if (any_sync_start) {
                flush_publish();
            }
        }

        flush_publish();
        for (int i = 0; i < published_n; i++) {
            if (published_list[i]->payload->placement.scope) {
                auto &thread = sched_->placement_feedback.threads[thread_idx];
                int index = static_cast<int>(shape);
                simpler::tmr::PartitionSummary::add(thread.started[index], published_counts[i]);
                int queue_side = published_list[i]->task->target_aicpu_cluster;
                if (queue_side != aicpu_cluster_ids_[thread_idx]) thread.remote_blocks += published_counts[i];
                thread.summary[index].begin_write();
                simpler::tmr::PartitionSummary::add(thread.summary[index].taken[queue_side], published_counts[i]);
                thread.summary[index].end_write();
            }
            sched_->record_published_blocks(*published_list[i], published_counts[i]);
            sched_->propagate_dispatch_fanin(*published_list[i]);
        }
#if SIMPLER_SCHED_PROFILING
        chip_swimlane.sched_dispatch_setup_cycle += (get_sys_cnt_aicpu() - t_setup_start);
#endif

        if (!dispatched_any || remote) break;

        if (!cores.has_value()) {
            cores = is_mix ? tracker.get_cluster_offset_states() : tracker.get_dispatchable_cores(shape, phase);
        }
    }
}

template <typename StageFn, typename ResidualMixFn>
void SchedulerContext::run_staging_order(
    int32_t thread_idx, bool pmu_active, StageFn &&stage, ResidualMixFn &&residual_mix
) {
    using Phase = CoreTracker::DispatchPhase;

    // MIX is handled explicitly at the top of each stage; only AIC/AIV cycle
    // through this 2-elem array, with order toggled by thread parity for
    // shape-level load balancing across threads.
    static constexpr ResourceShape kAicAivOrder[2][2] = {
        {ResourceShape::AIC, ResourceShape::AIV},
        {ResourceShape::AIV, ResourceShape::AIC},
    };
    const ResourceShape *aic_aiv = kAicAivOrder[thread_idx & 1];

    // ===== IDLE stage =====
    if (stage(ResourceShape::MIX, Phase::IDLE)) return;

    // MIX-IDLE residual: AIC/AIV (both IDLE and PENDING) yield for this pass.
    // MIX-PENDING below still runs — that is the core of "mix strict priority":
    // pending slots are spent on mix before AIC/AIV get any chance.
    bool skip_aic_aiv = residual_mix();

    if (!skip_aic_aiv) {
        for (int i = 0; i < 2; i++) {
            if (stage(aic_aiv[i], Phase::IDLE)) return;
        }
    }

    if (pmu_active) return;

    // ===== PENDING stage =====
    // MIX-PENDING gate: skip when a peer has an idle MIX-capable cluster — that
    // peer's next IDLE-MIX iteration will pull the mix task from the global
    // queue at lower latency than us pre-loading a pending slot here. Forward
    // progress for MIX is preserved: at least one thread will run MIX-IDLE next
    // pass and consume the residual.
    //
    // The gate is NOT subject to skip_aic_aiv — residual mix continues to drain
    // via pending slots on this thread when no peer is idle.
    if (!has_idle_in_other_threads(thread_idx, ResourceShape::MIX)) {
        if (stage(ResourceShape::MIX, Phase::PENDING)) return;
    }

    // Re-check after MIX-PENDING. If MIX-IDLE already set skip_aic_aiv, leave
    // it set; otherwise, escalate iff PENDING-MIX left residual.
    if (!skip_aic_aiv && residual_mix()) {
        skip_aic_aiv = true;
    }

    if (skip_aic_aiv) return;

    // AIC/AIV-PENDING gate: a peer-idle skip is a delay, not a loss — the peer
    // will pull from the global queue on its next IDLE pass.
    for (int i = 0; i < 2; i++) {
        ResourceShape s = aic_aiv[i];
        if (has_idle_in_other_threads(thread_idx, s)) continue;
        if (stage(s, Phase::PENDING)) return;
    }
}

void SchedulerContext::dispatch_ready_tasks(
    int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
) {
    // Normal ready dispatch (is_ready): dispatch_shape places each block on pickup and
    // signals a stop by setting entered_drain when it enters a sync_start drain.
    bool entered_drain = false;
    const int32_t cluster = aicpu_cluster_ids_[thread_idx];
    bool tracing = false;
#if SIMPLER_DFX
    tracing = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
#endif
    uint64_t trace_start = tracing ? get_sys_cnt_aicpu() : 0;
    auto trace_stage = [&](int stage) {
        if (!tracing) return;
        uint64_t now = get_sys_cnt_aicpu();
        auto &trace = sched_->placement_feedback.threads[thread_idx].trace;
        trace.ticks[stage] += now - trace_start;
        ++trace.calls[stage];
        trace_start = now;
    };

    // Tier 0: ready sync_start cohorts take cores before any regular ready task
    // (sync_start > MIX > C/V within the normal source). Same order and machinery,
    // fed from ready_sync_queues; an oversized cohort arms the stop-the-world drain
    // (entered_drain), which also short-circuits the regular tier below.
    run_staging_order(
        thread_idx, pmu_active,
        [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
            dispatch_shape(
                thread_idx, sched_->ready_sync_queues, shape, phase, tracker, entered_drain, made_progress, try_pushed
            );
            return entered_drain;
        },
        [&] {
            return has_residual_sync_mix();
        }
    );
    trace_stage(5);
    if (entered_drain) return;

    auto has_work = [](ChipReadyQueue *queues) {
        return queues[static_cast<int>(ResourceShape::AIC)].size() ||
               queues[static_cast<int>(ResourceShape::AIV)].size() ||
               queues[static_cast<int>(ResourceShape::MIX)].size();
    };
    bool adaptive = sched_->placement_feedback.enabled.load(std::memory_order_acquire);
    // An empty snapshot can defer a concurrent arrival until the next loop.
    // Tier 1: regular ready work.
    if (sched_->has_cluster_targets.load(std::memory_order_acquire)) {
        if (has_work(sched_->cluster_ready_queues[cluster])) {
            run_staging_order(
                thread_idx, pmu_active,
                [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
                    dispatch_shape(
                        thread_idx, sched_->cluster_ready_queues[cluster], shape, phase, tracker, entered_drain,
                        made_progress, try_pushed
                    );
                    return entered_drain;
                },
                [&] {
                    return sched_->cluster_ready_queues[cluster][static_cast<int32_t>(ResourceShape::MIX)].size() > 0;
                }
            );
        }
        trace_stage(3);
        if (entered_drain) return;
    }

    if (adaptive && has_work(sched_->auto_ready_queues[cluster])) {
        run_staging_order(
            thread_idx, pmu_active,
            [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
                dispatch_shape(
                    thread_idx, sched_->auto_ready_queues[cluster], shape, phase, tracker, entered_drain, made_progress,
                    try_pushed
                );
                return entered_drain;
            },
            [&] {
                return sched_->auto_ready_queues[cluster][static_cast<int>(ResourceShape::MIX)].size() > 0;
            }
        );
    }
    trace_stage(2);
    if (entered_drain) return;

    if (!adaptive || has_work(sched_->ready_queues)) {
        run_staging_order(
            thread_idx, pmu_active,
            [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
                dispatch_shape(
                    thread_idx, sched_->ready_queues, shape, phase, tracker, entered_drain, made_progress, try_pushed
                );
                return entered_drain;
            },
            [&] {
                return has_residual_mix();
            }
        );
    }
    trace_stage(4);
}

// Stage the ALREADY-CLAIMED range [start, start+count) of consumer `c` onto
// thread_idx's idle then pending cores. The caller has atomically advanced
// next_block_idx by `count` AND re-pushed `c` for peers
// BEFORE calling this — so this, the expensive prepare+publish, runs CONCURRENTLY
// with peers staging other ranges of the same consumer. This mirrors the normal
// SPMD dispatch path (claim range -> re-push -> dispatch).
// `idle`/`pend` are this thread's free-core sets, sized so idle.count+pend.count >=
// count (the caller clamped the claim to them), so all `count` blocks get a core.
//
// Rule 1: idle cores -> gated task in the RUNNING slot. Rule 2: PENDING slot of
// cores running a real task -> promoted in when that task FINs (gated-pending Case
// 3.3 in decide_slot_transition completes the running FIN + promotes instead of
// waiting for an ack the gated task never sends). Each staged core stays
// pending_occupied while gated, so no second gated block stacks on it.
//
// Doorbell ownership: release flips STAGING->DISPATCHED and exchanges the shared
// mask to claim its bits. A late stager ORs its bits, then fetch-and-clears only
// those release did not take and rings them from its immutable local handles.
// The seq_cst order guarantees every gated core has exactly one writer.
int32_t SchedulerContext::stage_consumer_blocks(
    int32_t thread_idx, ChipTaskSlotState *c, ResourceShape shape, int32_t start, int32_t count,
    CoreTracker::BitStates &idle, CoreTracker::BitStates &pend
) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    // Stamp the real pre-stage time (NOT 0) so the swimlane shows these blocks
    // dispatched during the producer's run, not at trace start.
    uint64_t early_dispatch_ts = get_sys_cnt_aicpu();
    uint64_t my_cores[EARLY_DISPATCH_CORE_MASK_WORDS] = {0};  // cores gated by this staging pass
    int32_t staged = 0;
    int32_t block = start;
    // Mirror the normal flush_publish (scheduler_dispatch.cpp wmb()+publish loop):
    // prepare ALL claimed blocks' payloads (idle bucket -> running slot, pend bucket
    // -> gated pending), then ONE wmb(), then publish. The wmb guarantees the
    // src_payload gate + source args are globally visible before any DATA_MAIN_BASE token —
    // without it a gated core can pick up the token and dcci a stale payload. The
    // shared `count` budget bounds total blocks <= free clusters/cores, so both
    // buckets fit one handles[] buffer.
    PublishHandle handles[CoreTracker::MAX_CLUSTERS * 3];
    int n = 0;
    auto prepare_from = [&](CoreTracker::BitStates &avail, bool to_pending) {
        while (count > 0 && avail.has_value()) {
            int32_t core_offset = avail.pop_first();
            n += prepare_block_for_dispatch(
                thread_idx, core_offset, *c, shape, to_pending, block, &handles[n], /*force_gate=*/true
            );
            block++;
            count--;
            staged++;
        }
    };
    if (idle.has_value()) prepare_from(idle, /*to_pending=*/false);
    if (pend.has_value()) prepare_from(pend, /*to_pending=*/true);
    if (n > 0) {
        wmb();
        for (int i = 0; i < n; i++) {
            publish_subtask_to_core(handles[i], early_dispatch_ts, thread_idx);
            int32_t cid = tracker.get_core_id_by_offset(handles[i].core_offset);
            sched_->early_dispatch_doorbell_table[cid].addr = handles[i].reg_addr;
            sched_->early_dispatch_doorbell_table[cid].token = handles[i].reg_task_id;
            my_cores[cid >> 6] |= (1ULL << (cid & 63));
        }
    }
    // Publish all this thread's gated cores into the shared mask in one OR per word
    // (vs one per subtask) so release sees them; seq_cst keeps the self-ring order.
    for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++)
        if (my_cores[w] != 0) c->payload->staged_core_mask[w].fetch_or(my_cores[w], std::memory_order_seq_cst);

    // Full publication and release are independent events. The seq_cst
    // state/launch/count operations form a two-sided handshake. A released
    // block must ring before contributing to the publication count.
    bool released =
        staged > 0 && c->payload->early_dispatch_state.load(std::memory_order_seq_cst) == EARLY_DISPATCH_DISPATCHED;

    // Claim only bits the release path did not take. Local handles remain valid
    // even if the shared per-core table is reused before this thread resumes.
    if (released) {
        uint64_t owned[EARLY_DISPATCH_CORE_MASK_WORDS] = {0};
        for (int w = 0; w < EARLY_DISPATCH_CORE_MASK_WORDS; w++) {
            if (my_cores[w] != 0) {
                owned[w] =
                    SchedulerState::claim_late_staged_doorbell_bits(c->payload->staged_core_mask[w], my_cores[w]);
            }
        }
        for (int i = 0; i < n; i++) {
            int32_t cid = tracker.get_core_id_by_offset(handles[i].core_offset);
            SchedulerState::ring_claimed_local_doorbell(
                owned[cid >> 6], cid, handles[i].reg_addr, handles[i].reg_task_id
            );
        }
        wmb();
    }
    sched_->record_published_blocks(*c, staged);
    // Retry unconditionally after publication. The guards are cheap, and a
    // pre-ring state read can become stale if release completes before this
    // count update.
    sched_->propagate_dispatch_fanin(*c);
    return staged;
}

// Early-dispatch analog of dispatch_shape: drain early_dispatch_queues[shape] and
// pre-stage claimed block ranges onto this thread's `shape` cores for `phase`. IDLE
// stages onto idle cores (RUNNING slot, gated); PENDING stages onto a running core's
// gated pending slot. Producer propagation and late wiring push candidates to the
// shape's queue when dispatch_fanin becomes complete, so the shape is the queue
// index (no per-consumer to_shape()). Returns the number of blocks staged.
int32_t
SchedulerContext::early_dispatch_shape(int32_t thread_idx, ResourceShape shape, CoreTracker::DispatchPhase phase) {
    CoreTracker &tracker = core_trackers_[thread_idx];
    int32_t s = static_cast<int32_t>(shape);
    bool is_mix = (shape == ResourceShape::MIX);
    bool is_idle = (phase == CoreTracker::DispatchPhase::IDLE);

    // Size the pop exactly as dispatch_shape does: MIX to the cluster count, else the
    // phase's dispatchable-core count. Skip the queue entirely when no core is free
    // for this shape+phase (avoids a pointless pop + immediate push-back).
    CoreTracker::BitStates cores =
        is_mix ? tracker.get_cluster_offset_states() : tracker.get_dispatchable_cores(shape, phase);
    if (!cores.has_value()) return 0;

    int32_t total_staged = 0;
    EarlyStagingScratch &scratch = early_staging_[thread_idx];
    ChipTaskSlotState **batch = scratch.batch;
    TaskId *task_id_snapshots = scratch.task_id_snapshots;
    // Batch-pop in one queue op (fewer CAS than one pop per consumer); the pop is
    // bounded by the shape's capacity so the scratch above always holds it. Then for
    // each consumer: CLAIM a range sized to THIS thread's free cores by advancing
    // next_block_idx with a CAS (atomic — next_block_idx is shared with normal
    // dispatch, which also claims it if release routes the consumer to the ready
    // queue, so a plain store could double-dispatch), RE-PUSH it for peers, THEN do
    // the expensive prepare+publish. Re-pushing before staging lets peers claim the
    // next range and stage CONCURRENTLY — a wide consumer (online_softmax, 48 blocks)
    // is filled by all idle threads in parallel. When cores run out mid-batch the
    // unprocessed remainder is pushed back for peers (mirrors normal's push_batch of
    // the unconsumed tail).
    int got = sched_->early_dispatch_queues[s].pop_batch_tagged(batch, task_id_snapshots, cores.count());
    for (int bi = 0; bi < got; bi++) {
        ChipTaskSlotState *c = batch[bi];
        if (c->task->task_id != task_id_snapshots[bi]) continue;
        if (c->payload->early_dispatch_state.load(std::memory_order_acquire) != EARLY_DISPATCH_STAGING)
            continue;  // released

        // The single free-core bucket for this phase. For MIX, an active-mask-aware
        // whole-cluster scan keeps only the clusters whose placement matches the phase
        // (RUNNING placement for IDLE, PENDING placement for PENDING), matching normal
        // dispatch's classify_mix_cluster — unused cores in the cluster are ignored, so
        // a MIX whose unused AIV is busy is not stranded. For AIC/AIV it is just the
        // phase's dispatchable cores.
        CoreTracker::BitStates bucket;
        if (is_mix) {
            auto wanted = is_idle ? CoreTracker::MixPlacement::RUNNING : CoreTracker::MixPlacement::PENDING;
            uint8_t cmask = c->active_mask.core_mask();
            CoreTracker::BitStates candidates = tracker.get_cluster_offset_states();
            while (candidates.has_value()) {
                int32_t cluster_offset = candidates.pop_first();
                if (tracker.classify_mix_cluster(cluster_offset, cmask) == wanted) {
                    bucket |= CoreTracker::BitStates(1ULL << cluster_offset);
                }
            }
        } else {
            bucket = tracker.get_dispatchable_cores(shape, phase);
        }
        int32_t freecores = bucket.has_value() ? bucket.count() : 0;
        if (freecores == 0) {  // no cores for this shape+phase — give this + the unprocessed rest back
            // A dropped candidate keeps its STAGING claim and is recovered by the
            // producer release: try_early_dispatch_release rings whatever is staged
            // and routes the unstaged remainder to the ready queue, because it
            // returns on next_block_idx rather than on the claim state.
            if (!sched_->early_dispatch_queues[s].push_batch_tagged(&batch[bi], &task_id_snapshots[bi], got - bi))
                LOG_DEBUG(
                    "[EARLY_DISPATCH] queue full on batch re-push, dropping %d candidate(s) to normal dispatch",
                    got - bi
                );
            break;
        }
        int32_t start = 0;
        int32_t claim = c->claim_block_range(c->logical_block_num, freecores, start);
        if (claim == 0) continue;  // nothing left to claim -> drop (no re-push)
        // Re-push for concurrent peers BEFORE the expensive staging.
        if (start + claim < c->logical_block_num) {
            if (!sched_->early_dispatch_queues[s].push_tagged(c, task_id_snapshots[bi]))
                LOG_DEBUG(
                    "[EARLY_DISPATCH] queue full on re-push, consumer=0x%" PRIx64, TaskId::to_uint64(c->task->task_id)
                );
        }
        // stage_consumer_blocks fills the idle bucket (RUNNING slot) then the pend
        // bucket (gated pending); pass this phase's bucket in the matching slot and an
        // empty other so only the phase's cores are staged.
        CoreTracker::BitStates empty(0ULL);
        total_staged += is_idle ? stage_consumer_blocks(thread_idx, c, shape, start, claim, bucket, empty) :
                                  stage_consumer_blocks(thread_idx, c, shape, start, claim, empty, bucket);
    }
    return total_staged;
}

// Early-dispatch drain (idle pass) — the EARLY source's analog of dispatch_ready_tasks.
// Both sources share run_staging_order for the shape order (MIX strict priority, IDLE
// before PENDING, cross-thread idle gating: MIX-IDLE ▶ c/v-IDLE ▶ MIX-PEND ▶ c/v-PEND).
// Each handles its sync_start cohort FIRST as Tier 0: an exact local fit stages on
// one owner, while a capacity-short cohort falls back to the global drain.
// Returns the number of blocks staged this pass (for the EarlyDispatch swimlane bar).
int32_t SchedulerContext::try_early_dispatch(
    int32_t thread_idx, CoreTracker &tracker, bool pmu_active, bool &made_progress, bool &try_pushed
) {
    // Gate, owned here rather than by the caller (mirrors dispatch_ready_tasks
    // withholding PENDING under PMU internally):
    //   - pmu_active: staging gated work perturbs the single-issue PMU windows the
    //     same way dual-issue PENDING dispatch does, so early dispatch is off.
    //   - has_any_free_slot: this thread has no spare capacity to stage onto (a
    //     purely local read; a fully-occupied thread bails before touching shared
    //     queues).
    //   - ready queues empty: normal dispatch (both the ready sync_start lane and the
    //     regular ready_queues) strictly precedes early — there is no real ready task
    //     to delay only when every normal queue is drained.
    if (pmu_active || !tracker.has_any_free_slot()) return 0;
    for (int s = 0; s < NUM_RESOURCE_SHAPES; s++) {
        if (sched_->ready_sync_queues[s].size() > 0 || sched_->normal_ready_depth(s) > 0 ||
            (sched_->has_cluster_targets.load(std::memory_order_acquire) &&
             (sched_->cluster_ready_queues[aicpu_cluster_ids_[thread_idx]][s].size() > 0 ||
              sched_->auto_ready_queues[aicpu_cluster_ids_[thread_idx]][s].size() > 0))) {
            return 0;
        }
    }

    int32_t total_staged = 0;

    // ===== Tier 0: sync_start cohorts (highest occupancy tier, all-or-nothing) =====
    // sync_start candidates park in their own shape-agnostic queue. They cannot ride
    // early_dispatch_shape's per-thread partial range-claim: a partial cohort would strand
    // gated blocks nobody can ring. After claiming the per-task owner, first use the local
    // tracker when it can hold the entire cohort; only the capacity-short case arms the
    // stop-the-world drain. Both paths force-gate every block even if producer release races
    // STAGING -> DISPATCHED. A non-STAGING pop was already released and is dropped.
    TaskId sync_task_id_snapshot = TaskId::invalid();
    if (ChipTaskSlotState *c = sched_->early_sync_start_queue.pop_tagged(&sync_task_id_snapshot)) {
        bool current_sync_task = c->task->task_id == sync_task_id_snapshot && c->task_attrs.requires_sync_start();
        if (current_sync_task && SchedulerState::try_claim_early_sync_drain(*c->payload)) {
            if (c->payload->early_dispatch_state.load(std::memory_order_seq_cst) != EARLY_DISPATCH_STAGING) {
                sched_->cancel_early_sync_drain(*c);
            } else if (drain_state_.sync_start_pending.load(std::memory_order_acquire) == 0 &&
                       tracker.count_available_blocks(
                           c->active_mask.to_shape(), c->active_mask.core_mask(), /*include_pending=*/true
                       ) >= c->logical_block_num) {
                // From this point onward the operation is all-or-nothing. Only this
                // scheduler mutates its tracker, and global drain coordinators must
                // wait for this scheduler's generation-tagged ack before inspecting it.
                SchedulerState::mark_early_sync_drain_armed(*c->payload);
                always_assert(c->next_block_idx.load(std::memory_order_seq_cst) == 0);
                SyncStartStageResult staged = stage_sync_start_cores(
                    c, c->logical_block_num, thread_idx, /*gated=*/true, /*record_drain_phases=*/false
                );
                always_assert(staged.staged_blocks == c->logical_block_num);
                c->payload->running_slot_count.store(
                    static_cast<int16_t>(staged.running_cores), std::memory_order_seq_cst
                );
                sched_->retry_sync_start_rendezvous_after_staging(*c);
                SchedulerState::finish_early_sync_drain(*c->payload);
                total_staged += staged.staged_blocks;
            } else if (enter_drain_mode(c, c->logical_block_num)) {
                SchedulerState::mark_early_sync_drain_armed(*c->payload);
            } else {
                sched_->cancel_early_sync_drain(*c);
            }
        }
    }

    // Regular early staging (NOT is_ready): same MIX/idle/pending order as normal dispatch,
    // via the shared skeleton. early_dispatch_shape stages a gated block range and never
    // enters drain, so the stage callback always reports "no stop".
    run_staging_order(
        thread_idx, pmu_active,
        [&](ResourceShape shape, CoreTracker::DispatchPhase phase) {
            total_staged += early_dispatch_shape(thread_idx, shape, phase);
            return false;
        },
        [&] {
            return has_residual_early_mix();
        }
    );

    // Staging is dispatch work: reset the idle/stall clock and route this iter's tail
    // cycles to the dispatch accumulator, exactly as normal dispatch does.
    if (total_staged > 0) {
        made_progress = true;
        try_pushed = true;
    }
    return total_staged;
}

// =============================================================================
// Main scheduler dispatch loop
// =============================================================================

int32_t SchedulerContext::resolve_and_dispatch(Runtime *runtime, int32_t thread_idx) {
    always_assert(sched_ != nullptr);
    CoreTracker &tracker = core_trackers_[thread_idx];

    SharedMemoryHeader *header = sched_->sm_header;
    if (!header) {
        LOG_ERROR("dispatch: header is null");
        return -1;
    }

    Handshake *hank = static_cast<Handshake *>(runtime->dev.workers);

    LOG_INFO("Thread %d: dispatch starting with %d cores", thread_idx, core_trackers_[thread_idx].core_num());
    int32_t cur_thread_completed = 0;
    // Non-zero once a scheduler-hang timeout latches; returned in place of the
    // completed count so the caller still sees the negative error rc while the
    // shared end-of-loop flush below runs.
    int32_t timeout_rc = 0;
    int32_t idle_iterations = 0;
    int32_t last_progress_count = 0;
#if SIMPLER_DFX
    auto &chip_swimlane = sched_chip_swimlane_[thread_idx];
    chip_swimlane.reset();
    chip_swimlane.chip_swimlane_enabled = (chip_swimlane_level_ != ChipSwimlaneLevel::DISABLED);
#endif

    ChipTaskSlotState *deferred_release_slot_states[DEFERRED_RELEASE_CAP];
    int32_t deferred_release_count = 0;

    // PMU runs require single-issue dispatch — overlapping in-flight tasks
    // pollute per-task PMU counters, so skip the PENDING pre-load phase.
    // Cached at function scope: is_pmu_enabled() is extern "C" and the
    // compiler cannot hoist it across the dispatch loop on its own.
#if SIMPLER_DFX
    const bool pmu_active = is_pmu_enabled();
#else
    // PMU is definitionally off when profiling is compiled out; hard-set false
    // so dispatch keeps its overlapping (non-single-issue) fast path.
    constexpr bool pmu_active = false;
#endif

#if SIMPLER_DFX
    chip_swimlane.sched_start_ts = get_sys_cnt_aicpu();
#endif

#if SIMPLER_DFX
    // Queue-depth snapshot carried across the iteration boundary: each phase
    // emit consumes (phase_start_shared) and refreshes it with its own end
    // snapshot so the next phase's "at_start" equals the previous phase's
    // "at_end".
    //
    // CHIP_SWIMLANE_NUM_QUEUE_SHAPES (3) matches NUM_RESOURCE_SHAPES: AIC/AIV/MIX.
    //
    // **Hot-path cost discipline.** Shared depth (ChipReadyQueue::size) is two
    // atomic relaxed loads against cache lines that all peer sched threads also
    // write to (enqueue_pos and dequeue_pos bounce on every push + every pop).
    // With both phases emitting per iter that's cross-core loads × thousands of
    // iters per run, a measurable AICPU slowdown. Mitigation: lazy + per-iter
    // cached shared snapshot, refreshed at most once per iteration. The
    // complete-emit and dispatch-emit in the same iter both reuse the same
    // shared sample.
    static_assert(
        CHIP_SWIMLANE_NUM_QUEUE_SHAPES == NUM_RESOURCE_SHAPES,
        "queue snapshot width must match runtime resource shape count"
    );
    int16_t phase_start_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
    int16_t iter_shared_snapshot[CHIP_SWIMLANE_NUM_QUEUE_SHAPES] = {0};
    bool iter_shared_sampled = false;
    auto get_or_sample_shared = [&]() -> const int16_t * {
        if (!iter_shared_sampled) {
            // Clamp to int16_t max before narrowing. CHIP_PROF_READYQUEUE_SIZE
            // is in the low thousands today but could grow with platform
            // scaling — without clamp, sizes above 32767 wrap to negatives
            // and silently corrupt the snapshot.
            constexpr size_t kMax = static_cast<size_t>(std::numeric_limits<int16_t>::max());
            for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++) {
                // Total normal-source ready depth of shape `s` = regular ready lane + the
                // sync_start Tier-0 lane; both feed dispatch_ready_tasks for this shape.
                size_t qsize = sched_->normal_ready_depth(s) + sched_->ready_sync_queues[s].size();
                for (int cluster = 0; cluster < 2; cluster++) {
                    qsize +=
                        sched_->cluster_ready_queues[cluster][s].size() + sched_->auto_ready_queues[cluster][s].size();
                }
                iter_shared_snapshot[s] = static_cast<int16_t>(std::min(qsize, kMax));
            }
            iter_shared_sampled = true;
        }
        return iter_shared_snapshot;
    };
    auto capture_phase_end = [&](int16_t shared_out[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
        const int16_t *shared_cached = get_or_sample_shared();
        for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
            shared_out[s] = shared_cached[s];
    };
    // Queue-mutating phases (Complete / Dummy) push newly-ready consumers
    // straight into the shared ready_queues[] (the local-first buffer is gone),
    // so their end-of-phase shared depth differs from their start. Force a fresh
    // re-sample for those emits — this also refreshes the per-iter cache so the
    // next phase's start snapshot is not stale.
    auto capture_phase_end_fresh = [&](int16_t shared_out[CHIP_SWIMLANE_NUM_QUEUE_SHAPES]) {
        iter_shared_sampled = false;
        capture_phase_end(shared_out);
    };
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        capture_phase_end(phase_start_shared);
    }
#endif

    // Wall-clock timestamp of the last completed task on this thread.
    // Updated on made_progress; consulted to decide whether the wall-clock
    // budget for declaring a scheduler hang has elapsed. Initialized to
    // "now" so the first budget cycle starts when this thread does, not at
    // an undefined value.
    uint64_t last_progress_ts = get_sys_cnt_aicpu();
    bool stall_warning_reported = false;
    // Per-device override latched once at worker init by simpler_aicpu_init
    // (InitArgs.scheduler_timeout_ms -> resident-SO global). 0 means no
    // override; fall back to the compile-time SCHEDULER_TIMEOUT_CYCLES.
    uint64_t scheduler_timeout_cycles = SCHEDULER_TIMEOUT_CYCLES;
    const int32_t scheduler_timeout_ms_override = get_scheduler_timeout_ms();
    if (scheduler_timeout_ms_override > 0) {
        scheduler_timeout_cycles =
            static_cast<uint64_t>(scheduler_timeout_ms_override) * (PLATFORM_PROF_SYS_CNT_FREQ / 1000);
    }

    uint32_t placement_iteration = 0;
    while (true) {
        if (sched_->qkv.mode >= 8 && sched_->qkv.mode <= 15 && thread_idx < sched_thread_num_)
            publish_stream_resources(thread_idx);
        if ((sched_->qkv.enabled || sched_->qkv.trace.level) && thread_idx < sched_thread_num_) {
            // Sampling before the drain continue preserves pending-queue service
            // during sync drain; assignment only publishes queues, never cores.
            bool improved = sched_->qkv.mode >= 3 && sched_->qkv.mode != 6;
            if ((placement_iteration & (improved ? 15u : 63u)) == 0) {
                auto &row = sched_->qkv.threads[thread_idx];
                uint64_t version = row.version.load(std::memory_order_relaxed);
                row.version.store(version + 1, std::memory_order_release);
                uint32_t active = improved ? sched_->qkv.active_channels.load(std::memory_order_relaxed) : 3;
                for (int r = 0; r < simpler::tmr::QKV_CHANNELS; ++r) {
                    if (!(active & (1u << r))) continue;
                    auto &ct = core_trackers_[thread_idx];
                    uint64_t cap, idle, pending;
                    if (r < 2) {
                        auto shape = static_cast<ResourceShape>(r);
                        cap = ct.resource_capacity(shape);
                        idle = ct.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::IDLE).count();
                        pending = ct.get_dispatchable_cores(shape, CoreTracker::DispatchPhase::PENDING).count();
                    } else {
                        uint8_t mask = r - 2;
                        cap = ct.resource_capacity(ResourceShape::MIX);
                        idle = ct.get_mix_running_cluster_offset_states(mask).count();
                        pending = 0;
                        auto groups = ct.get_cluster_offset_states();
                        while (groups.has_value())
                            if (ct.classify_mix_cluster(groups.pop_first(), mask) == CoreTracker::MixPlacement::PENDING)
                                ++pending;
                    }
                    row.resources[r].store(cap | (pending << 8) | (idle << 16), std::memory_order_relaxed);
                }
                if (sched_->qkv.trace.level) {
                    auto &ct = core_trackers_[thread_idx];
                    uint64_t running = 0, pending = 0;
                    for (int i = 0; i < ct.core_num(); ++i) {
                        const auto &core = core_exec_states_[ct.core_ids()[i]];
                        auto held = [](ChipTaskSlotState *slot) {
                            if (!slot) return false;
                            return slot->payload->early_dispatch_state.load(std::memory_order_relaxed) ==
                                       EARLY_DISPATCH_STAGING ||
                                   (SchedulerState::owns_early_sync_drain(*slot->payload) &&
                                    slot->payload->early_dispatch_launch_state.load(std::memory_order_relaxed) !=
                                        EARLY_DISPATCH_LAUNCH_COMPLETE);
                        };
                        running += held(core.running_slot_state);
                        pending += held(core.pending_slot_state);
                    }
                    auto &slots = sched_->qkv.trace.early_slots[thread_idx];
                    ++slots[0];
                    if (running > slots[1]) slots[1] = running;
                    if (pending > slots[2]) slots[2] = pending;
                    slots[3] += running + pending;
                }
                row.stamp.store(get_sys_cnt_aicpu(), std::memory_order_release);
                row.version.store(version + 2, std::memory_order_release);
                if (improved && thread_idx == 0) sched_->refresh_qkv_hints();
            }
            ++placement_iteration;
            if (thread_idx == 0 && sched_->qkv.enabled) sched_->service_qkv_batch();
        }
        if (thread_idx < sched_thread_num_ && sched_->placement_feedback.enabled.load(std::memory_order_acquire) &&
            ((placement_iteration++ & 63u) == 0)) {
            publish_partition_resources(thread_idx);
        }
        if (completed_.load(std::memory_order_acquire)) {
            break;
        }
        bool made_progress = false;
#if SIMPLER_DFX
        CYCLE_COUNT_START();
        chip_swimlane.sched_loop_count++;
        uint64_t _t0_phase = _t0;
        // Release is the only "no Complete/Dispatch bar" attribution we keep —
        // emitted with its own span in the idle branch below. Iterations that
        // only scan/poll show as blank gaps; the per-loop Poll/Scan bars (PR
        // #1079 debug overlay) were removed since "scheduler is polling when
        // there's nothing to do" carries no actionable signal.
        // Per-iter lazy shared-queue snapshot: first phase emit in this iter
        // pays the atomic-load cost, subsequent emits in the same iter reuse
        // the cached value. Reset here so we re-sample exactly once per iter
        // (or skip entirely on iters with no phase emit).
        iter_shared_sampled = false;
#endif
        int32_t task_count = 0;
        if (!tracker.has_any_running_cores()) {
            LoopAction action = handle_orchestrator_exit(thread_idx, header, runtime, task_count);
            if (action == LoopAction::BREAK_LOOP) break;
        }

#if SIMPLER_DFX
        CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
#endif

        // Phase 1: Check running cores for completion
        int32_t completed_this_turn = 0;

        bool try_completed = tracker.has_any_running_cores();
        if (try_completed) {
            check_running_cores_for_completion(
                thread_idx, hank, completed_this_turn, cur_thread_completed, made_progress,
                deferred_release_slot_states, deferred_release_count
            );
        }
        if (completed_this_turn > 0) {
#if SIMPLER_SCHED_PROFILING
            sched_->tasks_completed.fetch_add(completed_this_turn, std::memory_order_relaxed);
#endif
            int32_t prev = completed_tasks_.fetch_add(completed_this_turn, std::memory_order_relaxed);
            int32_t new_total = prev + completed_this_turn;
            last_progress_count = new_total;
            if (thread_idx == 0 && task_count > 0) {
                if (new_total <= PROGRESS_VERBOSE_THRESHOLD ||
                    new_total / PROGRESS_LOG_INTERVAL != prev / PROGRESS_LOG_INTERVAL || new_total >= task_count) {
                    LOG_INFO(
                        "progress: completed=%d total=%d (%.1f%%)", new_total, task_count,
                        100.0 * new_total / task_count
                    );
                }
            }
        }

#if SIMPLER_DFX
        // Close the Complete phase BEFORE the async-wait poll so async-engine
        // (SDMA/RoCE/URMA/CCU) wait time lands in its own AsyncPoll bar instead
        // of folding into the Complete span. A finished slot OR a sub-block
        // retire that finished no slot both count as completion work (the latter
        // surfaces the SPMD harvest tail; on a pure-retire iteration
        // phase_complete_count is 0).
        if (!try_completed) {
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
        } else {
            CYCLE_COUNT_LAP(chip_swimlane.sched_complete_cycle);
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES &&
                (chip_swimlane.phase_complete_count > 0 || chip_swimlane.phase_subretire_count > 0)) {
                // Complete's release_fanin pushes newly-ready consumers into the
                // shared ready_queues[], so the end depth differs from the start.
                int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
                capture_phase_end_fresh(phase_end_shared);
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Complete, _t0_phase, _t1, chip_swimlane.sched_loop_count,
                    chip_swimlane.phase_complete_count + chip_swimlane.phase_subretire_count, /*pop_hit=*/0,
                    /*pop_miss=*/0, phase_start_shared, phase_end_shared
                );
                for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
                    phase_start_shared[s] = phase_end_shared[s];
                chip_swimlane.phase_complete_count = 0;
                chip_swimlane.phase_subretire_count = 0;
            }
            // Advance past the completion check even when no Complete bar was
            // emitted (both counts 0). Otherwise its wall time folds into the
            // next bar (AsyncPoll, or Dispatch when the poll is skipped).
            _t0_phase = _t1;
        }
#endif

        if (rt_ != nullptr && rt_->aicore_mailbox != nullptr &&
            (sched_->async_wait_list.count > 0 || rt_->aicore_mailbox->has_pending())) {
            AsyncPollResult poll_result = sched_->async_wait_list.poll_and_complete<false>(
                rt_->aicore_mailbox, sched_, deferred_release_slot_states, deferred_release_count, DEFERRED_RELEASE_CAP,
                thread_idx
            );
            if (poll_result.error_code != SIMPLER_ERROR_NONE) {
                int32_t expected = SIMPLER_ERROR_NONE;
                header->sched_error_code.compare_exchange_strong(
                    expected, poll_result.error_code, std::memory_order_acq_rel, std::memory_order_acquire
                );
                completed_.store(true, std::memory_order_release);
                break;
            }
            if (poll_result.completed > 0) {
#if SIMPLER_SCHED_PROFILING
                sched_->tasks_completed.fetch_add(poll_result.completed, std::memory_order_relaxed);
#endif
                int32_t prev = completed_tasks_.fetch_add(poll_result.completed, std::memory_order_relaxed);
                int32_t new_total = prev + poll_result.completed;
                last_progress_count = new_total;
                made_progress = true;
            }
#if SIMPLER_DFX
            // AsyncPoll phase: the async-wait completion poll, split out of
            // Complete. Recorded here inside the poll branch, so "did the poll
            // run" needs no separate flag. sched_async_cycle accrues only on
            // iterations that actually poll. The bar is emitted even on a
            // zero-completion poll so its polling cost stays visible rather than
            // folding into the next bar. tasks_processed = async subtasks
            // completed this iter.
            CYCLE_COUNT_LAP(chip_swimlane.sched_async_cycle);
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
                // A completing poll runs on_task_complete, which pushes
                // newly-ready consumers into the shared ready_queues[] — so the
                // end depth then differs from the start; a zero-completion poll
                // leaves the queues untouched and the cached start sample holds.
                int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
                if (poll_result.completed > 0) {
                    capture_phase_end_fresh(phase_end_shared);
                } else {
                    capture_phase_end(phase_end_shared);
                }
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::AsyncPoll, _t0_phase, _t1, chip_swimlane.sched_loop_count,
                    static_cast<uint32_t>(poll_result.completed), /*pop_hit=*/0, /*pop_miss=*/0, phase_start_shared,
                    phase_end_shared
                );
                for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
                    phase_start_shared[s] = phase_end_shared[s];
                _t0_phase = _t1;
            }
#endif
        }

        bool try_pushed = false;

        // Phase 2 drain check
        if (drain_state_.sync_start_pending.load(std::memory_order_acquire) != 0) {
#if SIMPLER_DFX
            // The drain is otherwise a swimlane blind spot: the `continue` below skips
            // every phase record, and handle_drain_mode is uninstrumented. Time it here so
            // the sync_start stop-the-world window shows on the scheduler lane (one bar per
            // iteration that enters the drain; retries appear as multiple bars).
            uint64_t drain_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
            uint64_t drain_stage_wall = 0;  // set by handle_drain_mode ONLY if this thread staged
            int32_t drain_staged_blocks = 0;
            handle_drain_mode(thread_idx, &drain_stage_wall, &drain_staged_blocks);
            // Record a Drain bar only when this thread actually did drain work (reached
            // stage_sync_start_cores). The many no-op entries — ack + availability-insufficient
            // reset or follower bail before stage_go — never stage, so they
            // would otherwise clutter the lane with zero-work drain(0) bars.
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES && drain_stage_wall != 0) {
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Drain, drain_t0, get_sys_cnt_aicpu(), chip_swimlane.sched_loop_count,
                    static_cast<uint32_t>(drain_staged_blocks)
                );
            }
#else
            handle_drain_mode(thread_idx);
#endif
            continue;
        }

        // Phase 3: Drain dummy ready queue (S0/S1/S2).
        //
        // Dependency-only tasks bypass AICore dispatch: they go through the
        // scheduler so fanin/fanout edges stay consistent, but completion is
        // signalled inline here. The ready queue is MPMC, and the fanout path
        // uses per-slot locks/atomics, so multiple scheduler threads can share
        // the dependency-only resolve work.
        if (thread_idx < PLATFORM_MAX_AICPU_THREADS - 1) {
            constexpr int DUMMY_DRAIN_BATCH = 8;
            ChipTaskSlotState *dummy_batch[DUMMY_DRAIN_BATCH];
            int dummy_got = 0;
            if (sched_->has_cluster_targets.load(std::memory_order_acquire)) {
                dummy_got = sched_->cluster_dummy_queues[aicpu_cluster_ids_[thread_idx]].pop_batch(
                    dummy_batch, DUMMY_DRAIN_BATCH
                );
            }
            if (dummy_got == 0) {
                dummy_got = sched_->dummy_ready_queue.pop_batch(dummy_batch, DUMMY_DRAIN_BATCH);
            }
#if SIMPLER_DFX
            // Dummy outer phase: covers all dependency-only items popped this
            // iter. Per-item identity markers are emitted to a SEPARATE lane
            // (Worker View AICPU_N) by the converter, so they do not nest under
            // this bar. Resolve emits below DO land on the sched lane and nest
            // under this Dummy outer by time containment.
            uint64_t dummy_outer_t0 =
                (dummy_got > 0 && chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
            for (int di = 0; di < dummy_got; di++) {
                ChipTaskSlotState &dummy_slot = *dummy_batch[di];
                if (dummy_slot.task->target_aicpu_cluster >= 0) {
                    LOG_DEBUG(
                        "AICPU_PLACEMENT_DUMMY task=%llu target=%d actual=%d scheduler=%d",
                        static_cast<unsigned long long>(TaskId::to_uint64(dummy_slot.task->task_id)),
                        dummy_slot.task->target_aicpu_cluster, aicpu_cluster_ids_[thread_idx], thread_idx
                    );
                }

                // ----- Resolve work: walk this dummy's consumer list. ------
                // Same 1 µs filter as the main-path Resolve emit suppresses
                // dummies whose consumer release runs sub-microsecond.
#if SIMPLER_DFX
                uint64_t dummy_resolve_t0 =
                    (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
                // [[maybe_unused]] silences -Werror=unused-but-set-variable on
                // the profiling-flags-smoke build path where SIMPLER_DFX is
                // OFF and the Resolve emit below is excluded.
                [[maybe_unused]] uint32_t dummy_consumers = 0;
                auto *dummy_record = sched_->qkv_record(dummy_slot);
                if (dummy_record) {
                    dummy_record->dummy_begin = get_sys_cnt_aicpu();
                    simpler::tmr::QkvTaskTrace::first(dummy_record->dispatch, dummy_record->dummy_begin);
                    dummy_record->start(dummy_record->dummy_begin, 5);
                    dummy_record->dispatch_side.store(aicpu_cluster_ids_[thread_idx]);
                    dummy_record->scheduler.store(thread_idx);
                }
                (void)observe_partition_task(thread_idx, dummy_slot);
                if (dummy_slot.payload->placement.scope) {
                    ResourceShape original_shape = dummy_slot.active_mask.to_shape();
                    uint64_t units = original_shape == ResourceShape::DUMMY ? 1 : dummy_slot.logical_block_num;
                    auto &thread = sched_->placement_feedback.threads[thread_idx];
                    int index = static_cast<int>(original_shape);
                    simpler::tmr::PartitionSummary::add(thread.started[index], units);
                    thread.summary[index].begin_write();
                    simpler::tmr::PartitionSummary::add(
                        thread.summary[index].taken[dummy_slot.task->target_aicpu_cluster], units
                    );
                    thread.summary[index].end_write();
                }
#if SIMPLER_SCHED_PROFILING
                dummy_consumers = sched_->on_task_complete(dummy_slot, thread_idx).fanout_edges;
#else
                dummy_consumers = sched_->on_task_complete(dummy_slot, thread_idx);
#endif
                if (dummy_record) {
                    dummy_record->dummy_end = get_sys_cnt_aicpu();
                    dummy_record->fanout = dummy_consumers;
                    dummy_record->fin.store(dummy_record->dummy_end);
                    dummy_record->completed = dummy_record->dummy_end;
                }

#if SIMPLER_DFX
                if (dummy_resolve_t0 != 0) {
                    uint64_t dummy_resolve_t1 = get_sys_cnt_aicpu();
                    constexpr uint64_t RESOLVE_EMIT_MIN_CYCLES = PLATFORM_PROF_SYS_CNT_FREQ / 1'000'000;  // 1 µs
                    if (dummy_resolve_t1 - dummy_resolve_t0 >= RESOLVE_EMIT_MIN_CYCLES) {
                        chip_swimlane_aicpu_record_sched_phase(
                            thread_idx, SchedPhaseKind::Resolve, dummy_resolve_t0, dummy_resolve_t1,
                            sched_chip_swimlane_[thread_idx].sched_loop_count, dummy_consumers
                        );
                    }
                    if (dummy_slot.task_attrs.has_predicate()) {
                        chip_swimlane_aicpu_record_task_phase(
                            thread_idx, SchedPhaseKind::PredicatedSkip, dummy_resolve_t0, dummy_resolve_t0,
                            sched_chip_swimlane_[thread_idx].sched_loop_count, dummy_slot.task->task_id
                        );
                    } else {
                        chip_swimlane_aicpu_record_task_phase(
                            thread_idx, SchedPhaseKind::DummyTask, dummy_resolve_t0, dummy_resolve_t0,
                            sched_chip_swimlane_[thread_idx].sched_loop_count, dummy_slot.task->task_id
                        );
                    }
                }
#endif
                // Dependency-only completions have no dispatched subtasks to retire
                // and no fanout pre-conditions beyond their own producers; release
                // self-reference so the slot can reach CONSUMED once all consumers drain.
                deferred_release_slot_states[deferred_release_count++] = &dummy_slot;
                if (deferred_release_count >= DEFERRED_RELEASE_CAP) {
                    while (deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
                        (void
                        )sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count], thread_idx);
#else
                        sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count]);
#endif
                    }
                }
                int32_t prev = completed_tasks_.fetch_add(1, std::memory_order_relaxed);
                last_progress_count = prev + 1;
                cur_thread_completed++;
            }
            if (dummy_got > 0) {
                made_progress = true;
            }
#if SIMPLER_DFX
            // Emit Dummy outer over the whole dummy_drain pass. Span starts at
            // dummy_outer_t0 (captured after pop_batch) and ends at "now".
            // tasks_processed = dummy_got. Advancing _t0_phase here makes the
            // following Dispatch / EarlyDispatch / second-Complete bars start
            // at this end.
            if (dummy_outer_t0 != 0) {
                uint64_t dummy_outer_t1 = get_sys_cnt_aicpu();
                int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
                capture_phase_end_fresh(phase_end_shared);
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Dummy, dummy_outer_t0, dummy_outer_t1, chip_swimlane.sched_loop_count,
                    static_cast<uint32_t>(dummy_got), /*pop_hit=*/0,
                    /*pop_miss=*/0, phase_start_shared, phase_end_shared
                );
                for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++)
                    phase_start_shared[s] = phase_end_shared[s];
                _t0_phase = dummy_outer_t1;
                // We do NOT re-sync _t0/_t1 — the dummy span will be absorbed
                // into the next CYCLE_COUNT_LAP accumulator. The phase-model
                // anchor (_t0_phase) is the authoritative source for bar spans
                // on the swimlane; the cycle accumulators are coarse aggregates.
            }
#endif
        }

        // Phase 4: MIX-strict-priority dispatch with phase-split and
        // cross-thread idle gating. See dispatch_ready_tasks for the policy.
#if SIMPLER_DFX
        uint64_t dispatch_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) ? get_sys_cnt_aicpu() : 0;
#endif
        dispatch_ready_tasks(thread_idx, tracker, pmu_active, made_progress, try_pushed);
#if SIMPLER_DFX
        // Emit Dispatch IMMEDIATELY after dispatch_ready_tasks so its span
        // covers the actual publish work — not the trailing second-poll /
        // early-dispatch time. (Pre-redesign the Dispatch emit lived at iter
        // end with span extending past the second poll, which made finish_time
        // events from the second poll fall under the Dispatch bar rather than
        // a Complete bar of their own — confusing for trace consumers.)
        if (dispatch_t0 != 0 && chip_swimlane.phase_dispatch_count > 0) {
            uint64_t dispatch_t1 = get_sys_cnt_aicpu();
            uint64_t pop_hit_delta = chip_swimlane.pop_hit - chip_swimlane.pop_hit_at_last_emit;
            uint64_t pop_miss_delta = chip_swimlane.pop_miss - chip_swimlane.pop_miss_at_last_emit;
            debug_assert(pop_hit_delta < (1ULL << 32));
            debug_assert(pop_miss_delta < (1ULL << 32));
            int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
            capture_phase_end(phase_end_shared);
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::Dispatch, _t0_phase, dispatch_t1, chip_swimlane.sched_loop_count,
                chip_swimlane.phase_dispatch_count, static_cast<uint32_t>(pop_hit_delta),
                static_cast<uint32_t>(pop_miss_delta), phase_start_shared, phase_end_shared
            );
            for (int s = 0; s < CHIP_SWIMLANE_NUM_QUEUE_SHAPES; s++) {
                phase_start_shared[s] = phase_end_shared[s];
            }
            _t0_phase = dispatch_t1;
            chip_swimlane.phase_dispatch_count = 0;
            chip_swimlane.pop_hit_at_last_emit = chip_swimlane.pop_hit;
            chip_swimlane.pop_miss_at_last_emit = chip_swimlane.pop_miss;
        }
#endif

        // Phase 4b: early-dispatch onto spare cores, mirroring the Phase 4 call
        // shape. try_early_dispatch owns its own gating (off-PMU, this
        // thread has a spare slot, no normal ready work queued) and updates
        // made_progress / try_pushed, so this is a single unconditional call — it
        // returns 0 without staging when gated out.
#if SIMPLER_DFX
        bool early_dispatch_record = chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES;
        uint64_t early_dispatch_t0 = early_dispatch_record ? get_sys_cnt_aicpu() : 0;
#endif
        [[maybe_unused]] int32_t staged_count =
            try_early_dispatch(thread_idx, tracker, pmu_active, made_progress, try_pushed);
        if (sched_->qkv.trace.level && staged_count > 0) sched_->qkv.trace.early_staged[thread_idx] += staged_count;
#if SIMPLER_DFX
        // Emit an EarlyDispatch bar so a staging-dominated iteration is attributed
        // to early-dispatch rather than disappearing into a blank gap.
        if (early_dispatch_record && staged_count > 0) {
            uint64_t early_dispatch_t1 = get_sys_cnt_aicpu();
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::EarlyDispatch, early_dispatch_t0, early_dispatch_t1,
                sched_chip_swimlane_[thread_idx].sched_loop_count, static_cast<uint32_t>(staged_count)
            );
            // prepare_block_for_dispatch bumped phase_dispatch_count while staging;
            // those blocks belong to this EarlyDispatch bar, so clear the counter
            // before it leaks into the next Dispatch bar.
            sched_chip_swimlane_[thread_idx].phase_dispatch_count = 0;
            // Advance _t0_phase so the next phase bar starts at the EarlyDispatch
            // end, not before it (otherwise their spans overlap and the
            // outer-phase mutual-exclusion breaks).
            _t0_phase = early_dispatch_t1;
        }
#endif

#if SIMPLER_DFX
        // Cycle-counter LAP for the iter tail. Dispatch's emit moved earlier
        // (see Phase 4 above) so this branch only routes the time accumulator.
        if (!try_pushed) {
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
        } else {
            CYCLE_COUNT_LAP(chip_swimlane.sched_dispatch_cycle);
        }
#endif

#if !SIMPLER_DFX
        (void)try_completed;
        (void)try_pushed;
#endif

        if (made_progress) {
            idle_iterations = 0;
            last_progress_ts = get_sys_cnt_aicpu();
            stall_warning_reported = false;
        } else {
#if SIMPLER_DFX
            uint64_t rel_t0 = (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES && deferred_release_count > 0) ?
                                  get_sys_cnt_aicpu() :
                                  0;
            // Snapshot the slot count before the drain loop decrements it to 0,
            // so the Release bar can report how many slots it drained.
            uint32_t released_count = static_cast<uint32_t>(deferred_release_count);
#endif
            while (deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
                (void)sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count], thread_idx);
#else
                sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count]);
#endif
            }
#if SIMPLER_DFX
            // Release is a distinct operation from the poll scan — emit it with
            // its own span (Perfetto nests it inside the surrounding poll/idle
            // run by time-containment) rather than competing with poll for one
            // per-iteration label.
            if (rel_t0 != 0) {
                chip_swimlane_aicpu_record_sched_phase(
                    thread_idx, SchedPhaseKind::Release, rel_t0, get_sys_cnt_aicpu(), chip_swimlane.sched_loop_count,
                    released_count
                );
            }
#endif
            // Deferred consumed-head advances retry from the no-progress path.
            // During a ring-heap stall, a CONSUMED head with its pending bit
            // still set means no retry has acquired advance_lock and cleared
            // the request yet. If the bit clears and the watermark remains
            // pinned, the stall is outside this deferred-advance path.
            bool advanced_reclaim = sched_->drain_pending_ring_advances();
            if (advanced_reclaim) {
                idle_iterations = 0;
                last_progress_ts = get_sys_cnt_aicpu();
                stall_warning_reported = false;
            } else {
                idle_iterations++;

                if (idle_iterations % FATAL_ERROR_CHECK_INTERVAL == 0) {
                    LoopAction action = check_idle_fatal_error(thread_idx, header, runtime);
                    if (action == LoopAction::BREAK_LOOP) break;
                }

                uint64_t idle_elapsed = get_sys_cnt_aicpu() - last_progress_ts;
                if (!stall_warning_reported && idle_elapsed >= scheduler_timeout_cycles / 2) {
                    stall_warning_reported = true;
                    log_stall_diagnostics(thread_idx, idle_iterations, StallDumpReport::Periodic);
                    // Diagnostic time belongs to this thread's timeout budget.
                    idle_elapsed = get_sys_cnt_aicpu() - last_progress_ts;
                }
                // Wall-clock budget gate, with two fatal-latch branches:
                //
                // 1. Self owns a RUNNING task — first-hand evidence the
                //    dispatch is stuck. Latch.
                // 2. No thread anywhere owns a RUNNING task AND tasks remain
                //    unfinished — the system is in a pre-dispatch / WAIT-only
                //    deadlock (e.g. dependency cycle). Ownerless idle threads
                //    are the only observers; let this one latch on the global
                //    evidence (`completed_tasks_ < total_tasks_` and
                //    `no_thread_owns_running_task()`).
                //
                // Otherwise: a sibling thread owns a RUNNING task but hasn't
                // hit its own budget yet (typical distributed startup-skew
                // case) — refresh last_progress_ts and keep spinning.
                if (idle_elapsed > scheduler_timeout_cycles) {
                    bool self_owns = self_owns_running_task(thread_idx);
                    bool global_stuck = !self_owns && total_tasks_ > 0 &&
                                        completed_tasks_.load(std::memory_order_relaxed) < total_tasks_ &&
                                        no_thread_owns_running_task();
                    if (self_owns || global_stuck) {
                        // Latch the error + emergency_shutdown, then break to the
                        // shared end-of-loop cleanup so the diagnostic buffers get
                        // flushed to the host. An early return here would strand the
                        // stuck task's already-dumped inputs and every completed
                        // task's in/out records in the unflushed per-thread dump
                        // buffer — exactly the state we need to triage the hang.
                        timeout_rc = handle_timeout_exit(
                            thread_idx, header, runtime, idle_iterations, last_progress_count
#if SIMPLER_DFX
                            ,
                            chip_swimlane.sched_start_ts
#endif
                        );
                        break;
                    }
                    last_progress_ts = get_sys_cnt_aicpu();
                }
            }
            SPIN_WAIT_HINT();
#if SIMPLER_DFX
            CYCLE_COUNT_LAP(chip_swimlane.sched_idle_cycle);
            // _t0_phase advances through idle laps so the next emitted
            // COMPLETE/DISPATCH bar starts at the iter it actually ran in, not
            // at the start of the preceding idle stretch. The idle/poll time
            // itself is attributed by the activity-fill below — no blanks.
            if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
                _t0_phase = _t1;
            }
#endif
        }
    }

    // Drain any entries left in the deferred-release batch. The in-loop flush
    // only fires on idle iterations and on buffer-full; a loop exit while the
    // last iteration made progress can leave entries un-released. Drop them
    // here so every consumed producer slot completes its on_task_release
    // regardless of which loop-exit path fired.
    while (deferred_release_count > 0) {
#if SIMPLER_SCHED_PROFILING
        (void)sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count], thread_idx);
#else
        sched_->on_task_release(*deferred_release_slot_states[--deferred_release_count]);
#endif
    }

#if SIMPLER_DFX
    // Final-drain: emit any pop_hit / pop_miss accrued since the last
    // dispatch emit (typically the trailing idle loops while waiting for
    // orchestrator_done_) as a zero-duration synthetic dispatch record so
    // sum(record.pop_*) reconciles with the run-cumulative counter.
    // Gate on SCHED_PHASES — at lower levels the phase buffer is never
    // flushed (see below), so writing this record would be wasted work.
    if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
        uint64_t final_pop_hit_delta = chip_swimlane.pop_hit - chip_swimlane.pop_hit_at_last_emit;
        uint64_t final_pop_miss_delta = chip_swimlane.pop_miss - chip_swimlane.pop_miss_at_last_emit;
        debug_assert(final_pop_hit_delta < (1ULL << 32));
        debug_assert(final_pop_miss_delta < (1ULL << 32));
        if (final_pop_hit_delta != 0 || final_pop_miss_delta != 0) {
            uint64_t t_now = get_sys_cnt_aicpu();
            int16_t phase_end_shared[CHIP_SWIMLANE_NUM_QUEUE_SHAPES];
            capture_phase_end(phase_end_shared);
            chip_swimlane_aicpu_record_sched_phase(
                thread_idx, SchedPhaseKind::Dispatch, t_now, t_now, chip_swimlane.sched_loop_count, 0,
                static_cast<uint32_t>(final_pop_hit_delta), static_cast<uint32_t>(final_pop_miss_delta),
                phase_end_shared, phase_end_shared
            );
            chip_swimlane.pop_hit_at_last_emit = chip_swimlane.pop_hit;
            chip_swimlane.pop_miss_at_last_emit = chip_swimlane.pop_miss;
        }
    }
    log_chip_swimlane_summary(thread_idx, cur_thread_completed);
#endif

#if SIMPLER_DFX
    if (chip_swimlane.chip_swimlane_enabled) {
        chip_swimlane_aicpu_flush(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
        if (chip_swimlane_level_ >= ChipSwimlaneLevel::SCHED_PHASES) {
            chip_swimlane_aicpu_flush_sched_phase_buffer(thread_idx);
        }
    }
#endif
#if SIMPLER_DFX
    if (is_dump_args_enabled()) {
        dump_args_flush(thread_idx);
    }
#endif
#if SIMPLER_DFX
    if (is_pmu_enabled()) {
        pmu_aicpu_flush_buffers(
            thread_idx, core_trackers_[thread_idx].core_ids(), core_trackers_[thread_idx].core_num()
        );
    }
#endif

    return timeout_rc != 0 ? timeout_rc : cur_thread_completed;
}

namespace {
constexpr uint64_t STREAM_TIME_MAX = (uint64_t(1) << 57) - 1;
inline double stream_ticks_us(uint64_t tick) { return double(tick) * 1000000.0 / PLATFORM_PROF_SYS_CNT_FREQ; }
}  // namespace
void SchedulerContext::publish_stream_resources(int32_t thread_idx) {
    using namespace simpler::tmr;
    auto &summary = sched_->qkv.stream.threads[thread_idx].summary;
    auto &tracker = core_trackers_[thread_idx];
    const uint64_t now = get_sys_cnt_aicpu();
    uint64_t best[2][48]{};
    int counts[2]{};
    int side = aicpu_cluster_ids_[thread_idx];
    auto remaining = [&](ChipTaskSlotState *slot, bool running) {
        if (!slot) return 0.0;
        if (slot->payload->early_dispatch_state.load(std::memory_order_relaxed) == EARLY_DISPATCH_STAGING)
            return double(INFINITY);
        auto *r = sched_->qkv_record(*slot);
        if (!r) return double(INFINITY);
        double elapsed = 0;
        if (running) {
            uint64_t start = r->start_proxy.load(std::memory_order_acquire);
            if (!start || r->proxy_kind.load() == 4) return double(INFINITY);
            elapsed = stream_ticks_us(now - start);
        }
        return stream_remaining(
            STREAM_SPANS, STREAM_SPAN_COUNT, r->launch_key, side, elapsed, running ? r->proxy_kind.load() : 2
        );
    };
    for (int offset = 0; offset < tracker.core_num(); ++offset) {
        int id = tracker.get_core_id_by_offset(offset);
        auto &core = core_exec_states_[id];
        int resource = offset % 3 ? 1 : 0;
        double duration = remaining(core.running_slot_state, true) + remaining(core.pending_slot_state, false);
        uint64_t release = std::isfinite(duration) ? now + uint64_t(duration * PLATFORM_PROF_SYS_CNT_FREQ / 1000000.0) :
                                                     STREAM_TIME_MAX;
        uint64_t packed = (std::min(release, STREAM_TIME_MAX) << 7) | uint64_t(id + 1);
        best[resource][counts[resource]++] = packed;
    }
    uint64_t version = summary.version.fetch_add(1, std::memory_order_acq_rel);
    for (int resource = 0; resource < 2; ++resource) {
        summary.count[resource].store(counts[resource], std::memory_order_relaxed);
        for (int j = 0; j < counts[resource]; ++j)
            summary.slots[resource][j].store(best[resource][j], std::memory_order_relaxed);
    }
    summary.stamp.store(now, std::memory_order_relaxed);
    summary.version.store(version + 2, std::memory_order_release);
}
int SchedulerContext::choose_stream_head(
    int32_t thread_idx, ResourceShape shape, const uint64_t *indices, int n, bool immediate
) {
    using namespace simpler::tmr;
    auto &q = sched_->qkv;
    auto &stats = q.trace.streaming[thread_idx];
    auto &feedback = q.stream.threads[thread_idx];
    ++feedback.policy_calls;
    if (!immediate) {
        ++feedback.no_slot;
        return 0;
    }
    auto idle = core_trackers_[thread_idx].get_dispatchable_cores(shape, CoreTracker::DispatchPhase::IDLE);
    if (!idle.has_value()) {
        ++feedback.no_slot;
        return 0;
    }
    int local_id = core_trackers_[thread_idx].get_core_id_by_offset(idle.pop_first());
    uint64_t begin = get_sys_cnt_aicpu(), epoch = q.trace.published_epoch.load(std::memory_order_acquire);
    double now = stream_ticks_us(begin), max_age = 0;
    uint64_t oldest_stamp = begin, context_hash = 1469598103934665603ULL, join_task = 0;
    StreamCandidate tasks[3];
    for (int i = 0; i < n; ++i) {
        if (!indices[i] || indices[i] > QKV_TRACE_TASKS) return 0;
        const auto &r = q.trace.tasks[indices[i] - 1];
        if (!r.stream_eligible) return 0;
        tasks[i].id = r.task;
        tasks[i].ready_us = stream_ticks_us(r.ready.load(std::memory_order_acquire));
        tasks[i].resource = static_cast<int>(shape);
        for (int c = 0; c < 2; ++c)
            tasks[i].span_us[c] = stream_remaining(STREAM_SPANS, STREAM_SPAN_COUNT, r.launch_key, c, 0, 0);
        if (!std::isfinite(tasks[i].span_us[0]) || !std::isfinite(tasks[i].span_us[1])) {
            ++feedback.missing_span;
            return 0;
        }
    }
    StreamSlot slots[STREAM_MAX_SLOTS];
    bool seen[STREAM_MAX_SLOTS]{};
    int slot_count = 0, local = -1;
    ++feedback.snapshots;
    // Every compatible physical slot appears once, including committed pending work.
    for (int t = 0; t < q.schedulers; ++t) {
        auto &summary = q.stream.threads[t].summary;
        uint64_t before = summary.version.load(std::memory_order_acquire);
        uint64_t stamp = summary.stamp.load(std::memory_order_relaxed), words[2][48];
        int counts[2];
        for (int resource = 0; resource < 2; ++resource) {
            counts[resource] = summary.count[resource].load(std::memory_order_relaxed);
            if (counts[resource] < 0 || counts[resource] > 48) {
                ++feedback.stale;
                return 0;
            }
            for (int k = 0; k < counts[resource]; ++k)
                words[resource][k] = summary.slots[resource][k].load(std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        uint64_t after = summary.version.load(std::memory_order_acquire);
        if (!stamp) {
            ++feedback.uninitialized;
            return 0;
        }
        double age = begin >= stamp ? stream_ticks_us(begin - stamp) : 0;
        if (before != after || (after & 1) || age > STREAM_MAX_AGE_US) {
            ++feedback.stale;
            return 0;
        }
        max_age = std::max(max_age, age);
        oldest_stamp = std::min(oldest_stamp, stamp);
        for (int resource = 0; resource < 2; ++resource)
            for (int slot = 0; slot < counts[resource]; ++slot) {
                auto word = words[resource][slot];
                if (word) {
                    int id = int(word & 127) - 1;
                    if (id < 0 || id >= STREAM_MAX_SLOTS || seen[id] || slot_count == STREAM_MAX_SLOTS) {
                        ++feedback.stale;
                        return 0;
                    }
                    seen[id] = true;
                    if (id == local_id && resource == static_cast<int>(shape)) local = slot_count;
                    slots[slot_count++] = {
                        (word >> 7) == STREAM_TIME_MAX ? INFINITY : stream_ticks_us(word >> 7), aicpu_cluster_ids_[t],
                        resource, id
                    };
                }
            }
    }
    uint64_t captured = get_sys_cnt_aicpu();
    max_age = stream_ticks_us(captured - oldest_stamp);
    if (max_age > STREAM_MAX_AGE_US) {
        ++feedback.stale;
        return 0;
    }
    now = stream_ticks_us(captured);
    for (int i = 0; i < slot_count; ++i) {
        double delay = std::max(0.0, slots[i].available_us - now);
        uint64_t bucket = std::isfinite(delay) ? uint64_t(std::min(delay, 1000000.0) * 2) : 2000001;
        context_hash = (context_hash ^ uint64_t(slots[i].group)) * 1099511628211ULL;
        context_hash = (context_hash ^ bucket) * 1099511628211ULL;
    }
    if (local < 0) {
        ++feedback.uninitialized;
        return 0;
    }
    slots[local].available_us = now;
    StreamJoin join;
    int join_state = 0;
    if (q.mode != 8) {
        for (int i = 0; i < n && !join.complete; ++i) {
            const auto &r = q.trace.tasks[indices[i] - 1];
            auto overflow = r.successor_overflow.load(std::memory_order_acquire);
            if (overflow && overflow <= epoch) {
                ++feedback.join_budget;
                join_state = 3;
                continue;
            }
            for (int k = 0; k < 2 && !join.complete; ++k) {
                auto si = r.successors[k].load(std::memory_order_acquire);
                if (!si || si > QKV_TRACE_TASKS) continue;
                const auto &j = q.trace.tasks[si - 1];
                if (j.submit_epoch > epoch) continue;
                uint64_t reg = j.registered_epoch.load(std::memory_order_acquire);
                if (!reg || reg > epoch) {
                    join_state = 1;
                    continue;
                }
                if (j.predecessor_count > 128) {
                    ++feedback.join_budget;
                    join_state = 3;
                    continue;
                }
                join.queued_count = 0;
                join.count = j.predecessor_count;
                join.complete = join.count > 0;
                for (int p = 0; p < join.count; ++p) {
                    auto pi = j.predecessors[p];
                    int duplicate = -1;
                    for (int previous = 0; previous < p; ++previous)
                        if (j.predecessors[previous] == pi) {
                            duplicate = previous;
                            break;
                        }
                    if (duplicate >= 0) {
                        join.candidate[p] = join.candidate[duplicate];
                        join.committed_finish_us[p] = join.committed_finish_us[duplicate];
                        continue;
                    }
                    join.candidate[p] = -1;
                    for (int c = 0; c < n; ++c)
                        if (pi == indices[c]) join.candidate[p] = c;
                    if (join.candidate[p] >= 0) continue;
                    if (!pi || pi > QKV_TRACE_TASKS) {
                        join.complete = false;
                        break;
                    }
                    const auto &pred = q.trace.tasks[pi - 1];
                    uint64_t fin = pred.fin.load(std::memory_order_acquire);
                    if (fin && fin <= captured) {
                        join.committed_finish_us[p] = stream_ticks_us(fin);
                        continue;
                    }
                    uint64_t start = pred.start_proxy.load(std::memory_order_acquire);
                    int side = pred.dispatch_side.load(std::memory_order_acquire);
                    if (!start || side < 0) {
                        if (pred.claim.load(std::memory_order_acquire) ||
                            pred.dispatch.load(std::memory_order_acquire)) {
                            join.complete = false;
                            break;
                        }
                        uint64_t ready = pred.ready.load(std::memory_order_acquire);
                        if (!ready || ready > captured || pred.blocks != 1 || pred.shape > 1) {
                            join.complete = false;
                            break;
                        }
                        StreamCandidate work{pred.task, stream_ticks_us(ready), {}, pred.shape};
                        for (int c = 0; c < 2; ++c)
                            work.span_us[c] =
                                stream_remaining(STREAM_SPANS, STREAM_SPAN_COUNT, pred.launch_key, c, 0, 0);
                        if (!std::isfinite(work.span_us[0]) || !std::isfinite(work.span_us[1])) {
                            join.complete = false;
                            break;
                        }
                        int group = -1;
                        for (int g = 0; g < join.queued_count; ++g)
                            if (join.queued[g].task.resource == work.resource &&
                                join.queued[g].task.span_us[0] == work.span_us[0] &&
                                join.queued[g].task.span_us[1] == work.span_us[1]) {
                                group = g;
                                break;
                            }
                        if (group < 0) {
                            if (join.queued_count == 8) {
                                join.complete = false;
                                break;
                            }
                            group = join.queued_count++;
                            join.queued[group].task = work;
                            join.queued[group].count = 0;
                        }
                        ++join.queued[group].count;
                        join.candidate[p] = -2 - group;
                        continue;
                    }
                    if (start > captured || pred.proxy_kind.load() == 4) {
                        join.complete = false;
                        break;
                    }
                    double rem = stream_remaining(
                        STREAM_SPANS, STREAM_SPAN_COUNT, pred.launch_key, side,
                        std::max(0.0, now - stream_ticks_us(start)), pred.proxy_kind.load()
                    );
                    if (!std::isfinite(rem)) {
                        join.complete = false;
                        break;
                    }
                    join.committed_finish_us[p] = now + rem;
                }
                if (join.complete) {
                    join_state = 2;
                    join_task = j.task;
                }
            }
        }
    }

    ++stats.comparisons;
    int best = 1;
    double predicted = -INFINITY, analytic = -INFINITY;
    StreamInput features;
    StreamPairResult best_result;
    uint64_t linear_cost = 0, qkv_cost = 0;
    bool model_domain = now - tasks[0].ready_us < STREAM_EXPIRY_US && join.queued_count == 0;
    for (int i = 0; i < n; ++i) {
        const auto &record = q.trace.tasks[indices[i] - 1];
        int kernel = record.kernel[1];
        model_domain = model_domain && record.shape == 1 && kernel >= 31 && kernel <= 34;
    }
    for (int a = 1; a < n; ++a) {
        auto result = stream_compare(tasks, n, a, slots, slot_count, local, now, join);
        if (!result.valid) continue;
        auto input = stream_features(
            tasks, n, a, slots, slot_count, local, now, join, result, q.trace.tasks[indices[a] - 1].predecessor_side
        );
        input.features[8] = join_state / 2.0f;
        double value = result.gain;
        if ((q.mode == 10 && STREAM_WEIGHTS.linear_admitted && model_domain) || q.mode == 14 || q.mode == 15) {
            auto tick = get_sys_cnt_aicpu();
            double residual = stream_linear(input, STREAM_WEIGHTS);
            feedback.shadow_sink = result.gain + residual;
            feedback.shadow_choice =
                stream_admit(feedback.shadow_sink, STREAM_OPTIMISM_US, STREAM_GAIN_PAIRS, STREAM_EXTRA_US);
            linear_cost += get_sys_cnt_aicpu() - tick;
            if (q.mode == 10 && STREAM_WEIGHTS.linear_admitted && model_domain) value += residual;
        }
        if ((q.mode == 11 && STREAM_WEIGHTS.qkv_admitted && model_domain) || q.mode == 14 || q.mode == 15) {
            auto tick = get_sys_cnt_aicpu();
            double residual = stream_qkv(input, STREAM_WEIGHTS);
            feedback.shadow_sink = result.gain + residual;
            feedback.shadow_choice =
                stream_admit(feedback.shadow_sink, STREAM_OPTIMISM_US, STREAM_GAIN_PAIRS, STREAM_EXTRA_US);
            qkv_cost += get_sys_cnt_aicpu() - tick;
            if (q.mode == 11 && STREAM_WEIGHTS.qkv_admitted && model_domain) value += residual;
        }
        if (value > predicted) {
            best = a;
            predicted = value;
            analytic = result.gain;
            features = input;
            best_result = result;
        }
    }
    if (best_result.used_join) ++feedback.join_usable;
    else ++feedback.join_missing;
    int chosen = 0, reason = 0;
    double cost = stream_ticks_us(get_sys_cnt_aicpu() - begin);
    if (q.mode == 12 || q.mode == 13) {
        int expected = -1;
        if (q.stream.forced_owner.compare_exchange_strong(expected, thread_idx)) {
            chosen = q.mode == 13 ? best : 0;
            ++feedback.forced;
            reason = 5;
        }
    } else if (cost > 5) {
        ++feedback.budget;
        reason = 4;
    } else if (!STREAM_BOARD_CALIBRATED ||
               !stream_admit(predicted, STREAM_OPTIMISM_US, STREAM_GAIN_PAIRS, STREAM_EXTRA_US)) {
        ++feedback.no_gain_calibration;
        reason = 2;
    } else
        chosen = stream_admitted_choice(
            predicted, best, cost, STREAM_BOARD_CALIBRATED, STREAM_GAIN_PAIRS, STREAM_OPTIMISM_US, STREAM_EXTRA_US
        );

    if (feedback.cost_count < 2048 && (q.trace.level || q.mode >= 14)) {
        uint64_t i = feedback.cost_count++;
        feedback.cost_ticks[i] = get_sys_cnt_aicpu() - begin;
        feedback.linear_ticks[i] = linear_cost;
        feedback.qkv_ticks[i] = qkv_cost;
    }
    if (q.trace.level && feedback.decisions_count < 1024) {
        auto &d = feedback.decisions[feedback.decisions_count++];
        d.context_hash = context_hash;
        d.join_task = best_result.used_join ? join_task : 0;
        d.dominated = 0;
        for (int p = 0; p < join.count && best_result.used_join; ++p)
            if (join.candidate[p] >= 0) d.dominated |= 1u << join.candidate[p];
        d.tick = begin;
        d.epoch = epoch;
        d.n = n;
        d.side = aicpu_cluster_ids_[thread_idx];
        d.chosen = chosen;
        d.join_state = join.complete && !best_result.used_join ? 4 : join_state;
        d.reason = reason;
        d.cost_us = cost;
        d.age_us = max_age;
        d.input = features;
        for (int i = 0; i < n; ++i)
            d.task[i] = tasks[i].id;
        d.gains[0] = analytic;
        d.gains[1] = predicted;
        d.gains[2] = best;
        d.ends[0] = best_result.default_end;
        d.ends[1] = best_result.alternative_end;
        if (q.mode == 12 || q.mode == 13) {
            StreamJoin no_join;
            d.c_gain = stream_compare(tasks, n, best, slots, slot_count, local, now, no_join).gain;
        }
    }
    return chosen;
}
