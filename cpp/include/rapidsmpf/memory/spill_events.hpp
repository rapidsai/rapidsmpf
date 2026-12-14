/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <chrono>
#include <cstdint>

#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>

namespace rapidsmpf {

/**
 * @brief Why a spill or unspill happened.
 *
 * `SHUFFLE_PLACEMENT` and `FORCED_RECEIVE` move data as it arrives. The
 * other named reasons evict data that was already stored. Unspills currently use
 * `UNKNOWN`. The reason does not decide attribution, see `SpillEvent::trigger`.
 */
enum class SpillReason : std::uint8_t {
    UNKNOWN,  ///< No reason given, e.g. an unspill or a direct `SpillManager::spill()`.
    DEVICE_RESERVATION,  ///< Making room for `reserve_device_memory_and_spill()`.
    SHUFFLE_HEADROOM,  ///< Making device headroom after `Shuffler::insert()`.
    SHUFFLE_PLACEMENT,  ///< Placing an incoming shuffle chunk outside device memory.
    FORCED_RECEIVE,  ///< Moving a forced receive buffer to disk.
    PERIODIC,  ///< The periodic spill thread of a `SpillManager`.
    /// The periodic spill thread making headroom requested through a
    /// `SpillManager::HeadroomRequester`, e.g. after a failed receive allocation.
    HEADROOM_REQUEST,
};

/// @brief Attribution shared by all moves made for one spill request.
struct SpillCause {
    SpillReason reason = SpillReason::UNKNOWN;  ///< Why the spill was requested.
    ReservationContext trigger{};  ///< Who requested it, or unattributed.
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
    case SpillReason::HEADROOM_REQUEST:
        return "HEADROOM_REQUEST";
    }
    return "UNKNOWN";
}

/**
 * @brief A committed move of buffered data from one memory type to another.
 *
 * Committed means that the data's new location is recorded and its source memory is
 * released from the host's point of view. A stream-ordered copy, e.g. from device to
 * host, may still be in flight on its CUDA stream.
 *
 * One event is recorded per source memory type released by a successful eviction or
 * placement, or for a committed unspill. Unspills have a non-device source and a device
 * destination. A move that releases several source types, e.g. a message whose device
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
    /// Who caused the move. Unattributed when no operator call started it, i.e. on
    /// background threads (`PERIODIC`, `FORCED_RECEIVE`) or when the initiator gave none.
    /// For `HEADROOM_REQUEST`, the requester with the largest headroom in the round.
    ReservationContext trigger;
    /// Who held the moved data, as recorded by the container that stored it.
    ReservationContext owner;
    MemoryType source_type;  ///< Memory type the data was released from.
    MemoryType destination_type;  ///< Memory type the data was moved to.
    std::uint64_t bytes;  ///< Payload bytes released from `source_type`.
};

class BufferResource;

/**
 * @brief Records spills or unspills, bound to their reason and trigger.
 *
 * This class exists to connect the initiator of the spill (who knows why it
 * happens and who caused it) with the container that moves the data (who holds
 * the data being moved). The spill initiator, e.g. `SpillManager::spill()`,
 * creates a `SpillRecorder`.  That spill recorder is passed to every spill
 * function (e.g. the callbacks registered with
 * `SpillManager::add_spill_function()`). In general, spill functions use the
 * supplied recorder to record the spills they complete, supplying the owner of
 * the data they move. All the built-in spill paths do this, and registered
 * spill callbacks must do so too.
 *
 * Unspill operations also record at the caller's commit point, once per source tier
 * released, e.g. after all partitions in `unspill_partitions()` are restored.
 * Disk-to-device send staging is also recorded. The destination reservation supplies
 * the trigger, and the owner is unattributed when the operation does not know who
 * held the source. Unspills share the spill event cap and drop count.
 *
 * The low-level `BufferResource::move()` does not record these events itself.
 * Same-tier moves, copies that retain the source, failed operations, and send
 * staging that ends on host or pinned host do not produce events. A receive that
 * lands directly in host or pinned host memory because device memory has no room
 * is an initial allocation, not a move, and also produces no event.
 */
class SpillRecorder {
  public:
    /// @brief The details of a committed move, before converting its timestamps
    /// to Unix time.
    struct Move {
        /// The context of the container that held the data, or unattributed.
        ReservationContext owner{};
        MemoryType source_type;  ///< The memory type the data was released from.
        MemoryType destination_type;  ///< The destination, distinct from the source.
        std::uint64_t bytes;  ///< Payload bytes released from the source.
        /// When the move began, after reserving the destination and before copying.
        std::chrono::steady_clock::time_point start;
        /// When the move committed. Defaults to the time this `Move` is initialized.
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    };

    /**
     * @brief Create a recorder that records into the session of @p br.
     *
     * @param br The buffer resource whose memory-event recording session receives
     * the events.
     * @param cause Attribution shared by all recorded spills of this request.
     */
    explicit SpillRecorder(BufferResource& br, SpillCause cause = {}) noexcept
        : br_{&br}, cause_{cause} {}

    /**
     * @brief Record a committed spill or unspill of buffered data.
     *
     * Called once per source memory type released by a successful eviction or
     * placement, or for a committed unspill. Does nothing if recording is disabled,
     * `move.bytes` is zero, or `move.end` is before the current session started.
     * A full event vector or a failed append is counted as a dropped spill event
     * and never affects the move itself.
     *
     * @param move The committed move. When a move releases several source memory
     * types, report each of them with the same start and end times.
     */
    void record(Move const& move) const noexcept;

    /// @return The buffer resource whose session receives the events.
    [[nodiscard]] constexpr BufferResource& buffer_resource() const noexcept {
        return *br_;
    }

    /// @return The cause shared by all recorded spills of this request.
    [[nodiscard]] constexpr SpillCause const& cause() const noexcept {
        return cause_;
    }

    /// @return Why the recorded spills happen.
    [[nodiscard]] constexpr SpillReason reason() const noexcept {
        return cause_.reason;
    }

    /// @return Who causes the recorded spills.
    [[nodiscard]] constexpr ReservationContext trigger() const noexcept {
        return cause_.trigger;
    }

  private:
    BufferResource* br_;
    SpillCause cause_;
};

}  // namespace rapidsmpf
