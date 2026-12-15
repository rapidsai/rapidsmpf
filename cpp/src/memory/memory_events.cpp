/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/spill_events.hpp>

namespace rapidsmpf {

namespace {

template <typename Clock>
std::int64_t clock_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               Clock::now().time_since_epoch()
    )
        .count();
}

}  // namespace

std::uint64_t BufferResource::record_reservation_event(
    ReservationContext reservation_context,
    MemoryType memory_type,
    std::int64_t byte_delta,
    std::uint64_t expected_session
) noexcept {
    if (!recording_enabled_.load(std::memory_order_acquire)) {
        return 0;
    }
    std::lock_guard lock(recording_mutex_);
    if (!recording_ || (expected_session != 0 && recording_->id != expected_session)) {
        return 0;
    }
    // Returning zero for a dropped event tells the caller the session did not observe
    // it. A reservation stores this as `observed_session_`, and `release()` only
    // records a release event for reservations whose creation was observed.
    auto& reservation = recording_->reservation;
    if (reservation.reservation_events.size() >= max_reservation_events_) {
        ++reservation.dropped_reservation_event_count;
        return 0;
    }
    try {
        auto const elapsed =
            clock_now_ns<std::chrono::steady_clock>() - recording_->steady_time_anchor_ns;
        reservation.reservation_events.push_back(
            {recording_->unix_time_anchor_ns + elapsed,
             reservation_context,
             memory_type,
             byte_delta}
        );
    } catch (...) {
        // Allocation failure while appending, dropped like a capped event (see above).
        ++reservation.dropped_reservation_event_count;
        return 0;
    }
    return recording_->id;
}

void SpillRecorder::record(Move const& move) const noexcept {
    br_->record_spill(cause_, move);
}

void BufferResource::record_spill(
    SpillCause const& cause, SpillRecorder::Move const& move
) noexcept {
    if (move.bytes == 0 || !recording_enabled_.load(std::memory_order_acquire)) {
        return;
    }
    auto const to_ns = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch())
            .count();
    };
    auto const end_ns = to_ns(move.end);
    auto const start_ns = std::min(to_ns(move.start), end_ns);
    std::lock_guard lock(recording_mutex_);
    // A spill that ended before the session started belongs to an earlier session.
    if (!recording_ || end_ns < recording_->steady_time_anchor_ns) {
        return;
    }
    auto& spill = recording_->spill;
    if (spill.spill_events.size() >= max_spill_events_) {
        ++spill.dropped_spill_event_count;
        return;
    }
    try {
        auto const to_unix = [&](std::int64_t steady_ns) {
            return recording_->unix_time_anchor_ns
                   + (steady_ns - recording_->steady_time_anchor_ns);
        };
        spill.spill_events.push_back(
            {.start_ns = to_unix(start_ns),
             .end_ns = to_unix(end_ns),
             .reason = cause.reason,
             .trigger = cause.trigger,
             .owner = move.owner,
             .source_type = move.source_type,
             .destination_type = move.destination_type,
             .bytes = move.bytes}
        );
    } catch (...) {
        // Allocation failure while appending, dropped like a capped event.
        ++spill.dropped_spill_event_count;
    }
}

void BufferResource::start_memory_event_recording() {
    std::lock_guard lock(recording_mutex_);
    RAPIDSMPF_EXPECTS(
        !recording_.has_value(),
        "memory event recording is already active",
        std::logic_error
    );
    recording_.emplace();
    recording_->id = next_recording_session_id_++;
    recording_->unix_time_anchor_ns = clock_now_ns<std::chrono::system_clock>();
    recording_->steady_time_anchor_ns = clock_now_ns<std::chrono::steady_clock>();
    recording_enabled_.store(true, std::memory_order_release);
}

MemoryEventBatch BufferResource::drain_memory_events() {
    MemoryEventBatch result;
    std::lock_guard lock(recording_mutex_);
    if (recording_) {
        auto reservation = std::exchange(recording_->reservation, {});
        auto spill = std::exchange(recording_->spill, {});
        result.reservation_events = std::move(reservation.reservation_events);
        result.dropped_reservation_event_count =
            reservation.dropped_reservation_event_count;
        result.spill_events = std::move(spill.spill_events);
        result.dropped_spill_event_count = spill.dropped_spill_event_count;
    }
    return result;
}

ReservationEventBatch BufferResource::drain_reservation_events() {
    std::lock_guard lock(recording_mutex_);
    if (!recording_) {
        return {};
    }
    return std::exchange(recording_->reservation, {});
}

SpillEventBatch BufferResource::drain_spill_events() {
    std::lock_guard lock(recording_mutex_);
    if (!recording_) {
        return {};
    }
    return std::exchange(recording_->spill, {});
}

MemoryEventBatch BufferResource::stop_memory_event_recording() {
    MemoryEventBatch result;
    std::lock_guard lock(recording_mutex_);
    recording_enabled_.store(false, std::memory_order_release);
    if (recording_) {
        result.reservation_events = std::move(recording_->reservation.reservation_events);
        result.dropped_reservation_event_count =
            recording_->reservation.dropped_reservation_event_count;
        result.spill_events = std::move(recording_->spill.spill_events);
        result.dropped_spill_event_count = recording_->spill.dropped_spill_event_count;
        recording_.reset();
    }
    return result;
}

}  // namespace rapidsmpf
