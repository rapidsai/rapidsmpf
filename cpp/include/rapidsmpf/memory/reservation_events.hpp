/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstdint>

#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf {

/**
 * @brief Opaque telemetry attribution token carried by memory reservations.
 *
 * Tokens can only be created by `ReservationContextCreator`. A token is attached to a
 * reservation when it is created and is reported unchanged in the `ReservationEvent`s
 * recorded for that reservation.
 *
 * The default-constructed token means unattributed.
 */
class ReservationContext {
    friend class ReservationContextCreator;

  public:
    /// @brief Construct the unattributed context.
    ReservationContext() = default;

    /**
     * @brief Test whether this context carries attribution.
     *
     * @return Whether the context was produced by a `ReservationContextCreator`.
     */
    [[nodiscard]] constexpr bool is_attributed() const noexcept {
        return value_ != 0;
    }

    /**
     * @brief Return a stable hash value for use by language bindings and containers.
     *
     * @return The hash value.
     */
    [[nodiscard]] constexpr std::uint64_t hash() const noexcept {
        return value_;
    }

    /**
     * @brief Compare two contexts for identity.
     *
     * @return Whether both contexts represent the same attribution.
     */
    friend constexpr bool operator==(
        ReservationContext const&, ReservationContext const&
    ) = default;

  private:
    explicit constexpr ReservationContext(std::uint64_t value) : value_{value} {}

    std::uint64_t value_{0};
};

/**
 * @brief Creates globally unique reservation attribution tokens.
 */
class ReservationContextCreator {
  public:
    /**
     * @brief Create a globally unique attributed context.
     *
     * @return A new reservation context.
     */
    [[nodiscard]] ReservationContext create() const noexcept {
        return ReservationContext{next_.fetch_add(1, std::memory_order_relaxed)};
    }

  private:
    inline static std::atomic<std::uint64_t> next_{1};
};

/**
 * @brief A change in reserved, but perhaps not yet used, bytes.
 *
 * A reservation event is created when memory is reserved or released. A
 * positive delta means memory was reserved, while a negative delta means memory
 * was released.
 *
 * Timestamps come from a steady-clock offset from a Unix-time anchor. Events
 * in one recording session are non-decreasing. The actual reservations / releases
 * and these reservation events are not serialized, so the order of recorded
 * events may differ from the order in which the counter was updated when multiple
 * reservation events occur concurrently.
 */
struct ReservationEvent {
    std::int64_t timestamp_ns;  ///< Non-decreasing Unix timestamp in nanoseconds.
    ReservationContext
        reservation_context;  ///< Opaque caller-provided attribution token.
    MemoryType memory_type;  ///< Type of memory whose occupancy changed.
    std::int64_t byte_delta;  ///< Signed change in reserved bytes.
};

}  // namespace rapidsmpf
