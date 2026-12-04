/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>

namespace rapidsmpf {

/**
 * @brief Why a spill happened.
 *
 * `SHUFFLE_PLACEMENT` and `FORCED_RECEIVE` move data as it arrives, the other reasons
 * evict data that was already stored. The reason does not decide attribution, see
 * `SpillEvent::trigger`.
 */
enum class SpillReason : std::uint8_t {
    UNKNOWN,  ///< No `SpillScope` was active, e.g. a direct `SpillManager::spill()`.
    DEVICE_RESERVATION,  ///< Making room for `reserve_device_memory_and_spill()`.
    SHUFFLE_HEADROOM,  ///< Making device headroom after `Shuffler::insert()`.
    SHUFFLE_PLACEMENT,  ///< Placing an incoming shuffle chunk outside device memory.
    FORCED_RECEIVE,  ///< Moving a forced receive buffer to disk.
    PERIODIC,  ///< The periodic spill thread of a `SpillManager`.
};

/**
 * @brief Get the name of a `SpillReason`.
 *
 * @param reason The spill reason.
 * @return The reason name, e.g. `"DEVICE_RESERVATION"`.
 */
constexpr char const* to_string(SpillReason reason) noexcept {
    switch (reason) {
    case SpillReason::UNKNOWN:
        return "UNKNOWN";
    case SpillReason::DEVICE_RESERVATION:
        return "DEVICE_RESERVATION";
    case SpillReason::SHUFFLE_HEADROOM:
        return "SHUFFLE_HEADROOM";
    case SpillReason::SHUFFLE_PLACEMENT:
        return "SHUFFLE_PLACEMENT";
    case SpillReason::FORCED_RECEIVE:
        return "FORCED_RECEIVE";
    case SpillReason::PERIODIC:
        return "PERIODIC";
    }
    return "UNKNOWN";
}

/**
 * @brief A completed move of buffered data from one memory type to another.
 *
 * One event is recorded per source memory type released by a successful eviction or
 * placement. A move that releases several source types, e.g. a message whose device
 * and host content both go to disk, records one event per source type with the same
 * timestamps.
 *
 * `start_ns` is taken once the destination reservation has succeeded, right before the
 * copy or pack begins, and `end_ns` once the move has committed. Both are host-side
 * Unix timestamps in nanoseconds, derived from the same anchors as `ReservationEvent`.
 * For stream-ordered copies the interval is the host-observed duration, not the time
 * until the copy completes on the CUDA stream, so `bytes / (end_ns - start_ns)` is not
 * a transfer bandwidth.
 */
struct SpillEvent {
    std::int64_t start_ns;  ///< Unix timestamp in nanoseconds when the move began.
    std::int64_t end_ns;  ///< Unix timestamp in nanoseconds when the move committed.
    SpillReason reason;  ///< Why the move happened.
    /// Who caused the move. Unattributed when no operator call is on the stack, i.e.
    /// on background threads (`PERIODIC`, `FORCED_RECEIVE`) or without a `SpillScope`.
    ReservationContext trigger;
    /// Who held the moved data, as recorded by the container that stored it.
    ReservationContext owner;
    MemoryType source_type;  ///< Memory type the data was released from.
    MemoryType destination_type;  ///< Memory type the data was moved to.
    std::uint64_t bytes;  ///< Payload bytes released from `source_type`.
};

/**
 * @brief Attributes the spills performed on this thread while the scope is alive.
 *
 * `BufferResource::record_spill()` reads the innermost scope on the calling thread for
 * the `SpillEvent::reason` and `SpillEvent::trigger`. Scopes nest: the innermost one
 * wins and the previous one is restored on destruction. Without an active scope, spills
 * are recorded as `SpillReason::UNKNOWN` with an unattributed trigger.
 *
 * A scope must be destroyed on the thread that created it, in reverse order of
 * creation, which holds for scopes with automatic storage duration.
 */
class SpillScope {
  public:
    /**
     * @brief Enter a spill scope on the calling thread.
     *
     * @param reason Why spills inside this scope happen.
     * @param trigger Who causes them, or the unattributed context if no operator does.
     */
    SpillScope(SpillReason reason, ReservationContext trigger = {}) noexcept;

    /// @brief Restore the scope that was active when this one was entered.
    ~SpillScope() noexcept;

    SpillScope(SpillScope const&) = delete;
    SpillScope& operator=(SpillScope const&) = delete;
    SpillScope(SpillScope&&) = delete;
    SpillScope& operator=(SpillScope&&) = delete;

    /**
     * @brief Get the innermost scope on the calling thread.
     *
     * @return The active scope, or nullptr if none is active.
     */
    [[nodiscard]] static SpillScope const* current() noexcept;

    /// @return Why spills inside this scope happen.
    [[nodiscard]] constexpr SpillReason reason() const noexcept {
        return reason_;
    }

    /// @return Who causes spills inside this scope.
    [[nodiscard]] constexpr ReservationContext trigger() const noexcept {
        return trigger_;
    }

  private:
    SpillReason reason_;
    ReservationContext trigger_;
    SpillScope const* previous_;
};

}  // namespace rapidsmpf
