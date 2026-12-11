/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill_events.hpp>

namespace rapidsmpf {

/** @brief Buffered reservation and spill events and their dropped-event counts. */
struct MemoryEventBatch {
    std::vector<ReservationEvent> reservation_events;  ///< Recorded reservation deltas.
    /// Reservation events dropped (cap reached or append failed); nonzero means
    /// `reservation_events` is incomplete. Release events skipped because their
    /// reservation's creation event was dropped are not counted, so this is a lower
    /// bound on the missing events.
    std::uint64_t dropped_reservation_event_count{0};
    std::vector<SpillEvent> spill_events;  ///< Recorded spills and device unspills.
    /// Spill events dropped (cap reached or append failed); nonzero means
    /// `spill_events` is incomplete. Dropping an event never affects the move.
    std::uint64_t dropped_spill_event_count{0};
};

/** @brief Buffered reservation events and their dropped-event count. */
struct ReservationEventBatch {
    std::vector<ReservationEvent> reservation_events;  ///< Recorded reservation deltas.
    /// Reservation events dropped (cap reached or append failed). Does not count
    /// releases skipped because their reservation's creation event was dropped.
    std::uint64_t dropped_reservation_event_count{0};
};

/** @brief Buffered spill and device unspill events and their dropped-event count. */
struct SpillEventBatch {
    std::vector<SpillEvent> spill_events;  ///< Recorded spills and device unspills.
    /// Spill events dropped (cap reached or append failed).
    std::uint64_t dropped_spill_event_count{0};
};

namespace detail {

/**
 * @brief State of an active memory event recording session.
 *
 * @par Thread safety
 * This struct has no synchronization of its own. A `BufferResource` holds at most one
 * instance in `recording_`, and **every** access to it (appending, draining, stopping,
 * and reading `id`) must hold `BufferResource::recording_mutex_`. The lock-free fast
 * path is only the `recording_enabled_` atomic, which lets producers skip the mutex
 * entirely while no session is active. It must be re-checked under the lock, since
 * the session can end in between.
 *
 * @par Lifecycle
 * - `start_memory_event_recording()` constructs the session, assigns a fresh
 *   non-zero `id` and captures both time anchors.
 * - Producers append one `ReservationEvent` per reservation or release. Reservations
 *   remember the `id` of the session that recorded their creation, so a release is
 *   only recorded into that same session and never into a later one. A reservation
 *   whose creation event was dropped (cap reached or append failed) remembers no
 *   session, so its release is skipped too. A release is never recorded without
 *   a corresponding reservation, but a reservation might be recorded without a release.
 * - Producers append one `SpillEvent` per source memory type of a committed spill
 *   or device unspill. Both count toward the same cap.
 * - `drain_memory_events()` swaps both event vectors out and zeroes both dropped
 *   counts. `drain_reservation_events()` and `drain_spill_events()` operate on just
 *   one event kind. All drains keep the session (and its `id`) active.
 * - `stop_memory_event_recording()` takes the remaining events and destroys the
 *   session. After it returns, nothing can append to it.
 *
 * @par Memory bound
 * `reservation_events` holds at most `BufferResource::max_reservation_events()` entries
 * and `spill_events` at most `BufferResource::max_spill_events()`. Further events are
 * dropped and counted until the next drain of that kind, so callers that need a complete
 * record should drain more often than the cap fills. `dropped_reservation_event_count`
 * counts dropped events, not the release events skipped as a result (see Lifecycle),
 * so it is a lower bound on the reservation events missing from the record.
 */
struct RecordingSession {
    /// Buffered reservation events.
    std::vector<ReservationEvent> reservation_events;
    /// Reservation events dropped since the last combined or reservation-only drain.
    std::uint64_t dropped_reservation_event_count{0};
    std::vector<SpillEvent> spill_events;  ///< Buffered spill events.
    /// Spill events dropped since the last combined or spill-only drain.
    std::uint64_t dropped_spill_event_count{0};
    std::uint64_t id{0};  ///< Session identifier, never zero for an active session.
    std::int64_t unix_time_anchor_ns{0};  ///< `system_clock` time at session start.
    std::int64_t steady_time_anchor_ns{0};  ///< `steady_clock` time at session start.
};

}  // namespace detail

}  // namespace rapidsmpf
