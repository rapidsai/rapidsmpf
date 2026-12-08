/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <chrono>
#include <compare>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <tuple>
#include <utility>

#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/pausable_thread_loop.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf {

class BufferResource;

/**
 * @brief Manages memory spilling to free up addressable memory (device, pinned host and
 * host) when needed.
 *
 * The SpillManager is responsible for registering, prioritizing, and executing spill
 * functions to ensure efficient memory management.
 */
class SpillManager {
  public:
    /**
     * @brief Spill function type.
     *
     * A spill function receives a requested spill size in bytes, the memory type to
     * free, and the recorder of the spill request, and returns the actual number of
     * bytes spilled from that memory type. A spill function that holds no data in the
     * requested memory type returns zero. It records every move it completes with
     * `SpillRecorder::record()`, which attributes it to the reason and trigger given to
     * `spill()` or `spill_to_make_headroom()`.
     *
     * Spill functions must not capture owning references to the `BufferResource` that
     * owns this `SpillManager`, either directly or indirectly through objects that
     * allocate from `BufferResource::device_mr()`. Doing so creates a reference cycle:
     *
     * `BufferResource -> SpillManager -> SpillFunction -> BufferResource`
     *
     * Spill functions should capture only non-owning references or raw pointers. Owners
     * registering spill functions should additionally call `remove_spill_function()`
     * during destruction before releasing any buffer-owning members.
     */
    using SpillFunction = std::function<std::size_t(
        std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
    )>;

    /**
     * @brief Represents a unique identifier for a registered spill function.
     */
    using SpillFunctionID = std::size_t;

    /// @brief What `spill_to_make_headroom()` found and did.
    struct HeadroomResult {
        /// How far the memory available for reservation fell short of the headroom,
        /// read under the spill lock. Zero when the headroom was already available.
        std::size_t deficit;
        /// What was spilled towards it. May be less than `deficit` if there was too
        /// little spillable data, or more, since data is spilled in whole buffers.
        std::size_t spilled;

        /// @brief Member-wise comparison, `deficit` first.
        /// @return The ordering of the two results.
        auto operator<=>(HeadroomResult const&) const = default;
    };

    /**
     * @brief Constructs a SpillManager instance.
     *
     * @param br Buffer resource used to retrieve current available memory.
     * @param periodic_spill_check Enable periodic spill checks. A dedicated thread
     * continuously checks and performs spilling based on the current available memory as
     * reported by the buffer resource, making headroom in every addressable memory type
     * (see `ADDRESSABLE_MEMORY_TYPES`). The value of `periodic_spill_check` is used as
     * the pause between checks. If `std::nullopt`, no periodic spill check is performed.
     * If a spill function throws during a periodic check, the error is reported on
     * `std::cerr` and the thread keeps running, so the next check retries. The in-tree
     * spill functions leave a buffer they fail to move where it is, except for streaming
     * messages, whose payload is lost and whose extraction rethrows the error (see
     * `streaming::SpillableMessages::spill()`).
     */
    SpillManager(
        BufferResource* br, std::optional<Duration> periodic_spill_check = std::nullopt
    );

    /**
     * @brief Destructor for SpillManager.
     *
     * Cleans up any allocated resources and stops periodic spill checks if active (this
     * will block until all spill functions has stopped).
     */
    ~SpillManager();

    /**
     * @brief Adds a spill function with a given priority to the spill manager.
     *
     * The spill function is prioritized according to the specified priority value.
     *
     * @param spill_function The spill function to be added.
     * @param priority The priority level of the spill function (higher values indicate
     * higher priority).
     * @return The id assigned to the newly added spill function.
     */
    SpillFunctionID add_spill_function(SpillFunction spill_function, int priority);

    /**
     * @brief Removes a spill function from the spill manager.
     *
     * This method unregisters the spill function associated with the given ID and removes
     * it from the priority list. If no more spill functions remain, the periodic spill
     * thread is paused.
     *
     * @param fid The id of the spill function to be removed.
     */
    void remove_spill_function(SpillFunctionID fid);

    /**
     * @brief Initiates spilling to free up a specified amount of memory.
     *
     * This method iterates through registered spill functions in priority order, invoking
     * them until at least the requested amount of memory has been spilled or no more
     * spilling is possible.
     *
     * @param amount The amount of memory (in bytes) to spill.
     * @param mem_type The memory type to spill from.
     * @param reason Why the spill happens, recorded with every move it makes.
     * @param trigger Who causes the spill, or the unattributed context if no operator
     * does.
     * @return The actual amount of memory spilled (in bytes), which may be more, less
     * or equal to the requested.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`.
     */
    std::size_t spill(
        std::size_t amount,
        MemoryType mem_type,
        SpillReason reason = SpillReason::UNKNOWN,
        ReservationContext trigger = {}
    );

    /**
     * @brief Attempts to free up memory by spilling data until the requested headroom is
     * reservable.
     *
     * The headroom measurement is a snapshot, so a later `reserve()` of `headroom` bytes
     * is not guaranteed to succeed. Spilling is performed in order of the function
     * priorities until the requested headroom is reservable or no more spilling is
     * possible. Spilling reduces allocations, never outstanding reservations.
     *
     * The call waits for any spill that is already running and only then reads the
     * deficit, so memory freed by that spill is not spilled again.
     *
     * @param headroom The target amount of headroom (in bytes). A negative headroom
     * triggers spilling only once the memory available for reservation drops below
     * `headroom`.
     * @param mem_type The memory type to make headroom in, `MemoryType::DEVICE` by
     * default.
     * @param reason Why the spill happens, recorded with every move it makes.
     * @param trigger Who causes the spill, or the unattributed context if no operator
     * does.
     * @return The deficit found under the spill lock and what was spilled towards it.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`.
     *
     * @see BufferResource::memory_available_for_reservation()
     */
    HeadroomResult spill_to_make_headroom(
        std::int64_t headroom = 0,
        MemoryType mem_type = MemoryType::DEVICE,
        SpillReason reason = SpillReason::UNKNOWN,
        ReservationContext trigger = {}
    );

    /**
     * @brief Asks the periodic spill thread for headroom on behalf of one caller.
     *
     * Meant for a caller that tries the same allocation repeatedly until it succeeds,
     * such as the receive buffer allocator of a `MetadataPayloadExchange`, which is
     * called again on every `progress()` until the received message fits. The caller
     * owns one instance, calls `request()` after each failed attempt and `reset()` once
     * an attempt succeeds.
     *
     * `request()` asks the periodic spill thread to make headroom in one memory type
     * at a time, and has at most one request pending. A request is pending until the
     * spill thread has handled it, see `is_pending()`. Nothing is asked while a
     * request is pending, if one of the memory types already has room for the
     * headroom, or if there is no periodic spill thread.
     *
     * The memory types are asked in sweeps:
     * 1. A sweep starts at the first memory type in order of preference.
     * 2. Once the spill thread has handled the request of a type:
     *    - If it found a deficit and spilled nothing, the type has nothing to spill,
     *      and the next type is asked.
     *    - Otherwise the same type is asked again.
     * 3. Once every type has had nothing to spill, the sweep ends. A new sweep starts
     *    after a wait.
     *
     * The wait between sweeps:
     * - starts at twice `periodic_spill_check()`, but at least 1 ms,
     * - doubles after each sweep that ends,
     * - is capped at `BufferResource::memory_reserve_timeout()`,
     * - goes back to its start once a request spills something or finds no deficit.
     *
     * Never blocks and never spills on the calling thread. Not thread-safe.
     */
    class HeadroomRequester {
      public:
        /**
         * @brief Ask for room for @p headroom bytes in one of @p mem_types.
         *
         * @param spill_manager The spill manager to ask, the same one on every call.
         * @param headroom The headroom (in bytes).
         * @param mem_types The memory types to make room in, in order of preference.
         * Types that the buffer resource cannot reserve are skipped.
         * @param trigger Who asks for the headroom, recorded as the trigger of the
         * spills made for it, see `SpillReason::HEADROOM_REQUEST`.
         * @return The memory type asked, or `std::nullopt` if none was asked.
         *
         * @throws std::invalid_argument if @p mem_types contains a memory type with no
         * lower memory type to spill into, i.e. `MemoryType::DISK`, or if
         * @p spill_manager is not the one of the previous calls.
         */
        std::optional<MemoryType> request(
            SpillManager& spill_manager,
            std::int64_t headroom,
            std::span<MemoryType const> mem_types,
            ReservationContext trigger = {}
        );

        /**
         * @brief Whether the last request is pending.
         *
         * A request is pending from `request()` until the periodic spill thread has
         * handled it, also if it found no deficit or spilled nothing, or until the
         * thread has failed. The result is a snapshot: a pending request may be
         * handled right after the call. A request only becomes pending again through
         * `request()`.
         *
         * @return True while the last request has not been handled, false if it has or
         * if nothing was asked since the last `reset()`.
         */
        [[nodiscard]] bool is_pending() const;

        /// @brief Start over, e.g. once the allocation succeeded. Keeps the spill
        /// manager of the previous calls.
        void reset() noexcept;

      private:
        /// @brief The state of this caller's requests for one memory type in the
        /// current sweep.
        struct MemoryTypeState {
            /// The round of the last request, see `request_headroom()`. Zero if the
            /// type has not been asked.
            std::uint64_t round{0};
            /// The last round found a deficit and spilled nothing.
            bool nothing_to_spill{false};
        };

        /// The spill manager of the first call.
        SpillManager const* spill_manager_{nullptr};
        PerMemoryType<MemoryTypeState> state_{};
        /// When the next sweep starts, set once a sweep has ended.
        std::optional<std::chrono::steady_clock::time_point> retry_at_{};
        /// The wait before the next sweep, zero before the first sweep has ended.
        Duration retry_wait_{0};
    };

    /**
     * @brief The pause between periodic spill checks.
     *
     * @return The `periodic_spill_check` passed to the constructor, `std::nullopt` if
     * there is no periodic spill thread.
     */
    [[nodiscard]] std::optional<Duration> periodic_spill_check() const noexcept;

    /**
     * @brief Whether a spill that frees @p mem_type is executing right now.
     *
     * Spills freeing other memory types are not counted. Does not block on any lock.
     *
     * @param mem_type The memory type being freed.
     * @return True while at least one spill of @p mem_type is running.
     *
     * @see spill_generation()
     */
    [[nodiscard]] bool spilling_now(MemoryType mem_type) const noexcept;

    /**
     * @brief Number of spills freeing @p mem_type that have completed.
     *
     * Increments once per `spill()` or `spill_to_make_headroom()` call that asked for a
     * non-zero amount, after its spill functions have returned. A caller that samples
     * this before and after a wait can tell whether memory was freed while it waited.
     *
     * @param mem_type The memory type being freed.
     * @return A monotonically increasing count.
     */
    [[nodiscard]] std::uint64_t spill_generation(MemoryType mem_type) const noexcept;

  private:
    /**
     * @brief Asks the periodic spill thread to make headroom, without waiting for it.
     *
     * Records @p headroom as a target for @p mem_type and wakes the periodic spill
     * thread. Its next check of @p mem_type calls `spill_to_make_headroom()` with the
     * largest target recorded since its previous check, instead of zero, and clears it.
     * Such a check is a round of headroom requests, see `headroom_requests()`.
     * Never waits for a running spill and never spills on the calling thread. The
     * round is handled also when no spill function is registered.
     *
     * @param headroom The target amount of headroom (in bytes).
     * @param mem_type The memory type to make headroom in.
     * @param trigger Who asks for the headroom. The round's spill is recorded with
     * `SpillReason::HEADROOM_REQUEST` and the trigger of the round's largest request,
     * the first of equal ones.
     * @return The round that handles this request, or `std::nullopt` if nothing was
     * recorded because there is no periodic spill thread, the thread has failed, or
     * @p headroom is not positive. The request has been handled once `rounds_handled` of
     * `headroom_requests()` reaches the returned round.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`.
     */
    std::optional<std::uint64_t> request_headroom(
        std::int64_t headroom, MemoryType mem_type, ReservationContext trigger
    );

    /**
     * @brief The headroom requests of one memory type, see `request_headroom()`.
     *
     * A round starts when the periodic spill thread takes a positive target and is
     * handled once its spill has returned, also if it found no deficit and spilled
     * nothing. Spills not made for a headroom request, such as a spill already running
     * when the request was made, are not rounds.
     */
    struct HeadroomRequests {
        /// Largest headroom requested since the spill thread last took the target,
        /// zero if none.
        std::int64_t target{0};
        /// Who asked for `target`, the first if several asked for the same amount.
        ReservationContext trigger{};
        /// Rounds started.
        std::uint64_t rounds_taken{0};
        /// Rounds handled, at most one less than `rounds_taken`.
        std::uint64_t rounds_handled{0};
        /// What `spill_to_make_headroom()` found and did in the latest handled round.
        /// If a spill function threw, `deficit` is the requested headroom and
        /// `spilled` is zero.
        HeadroomResult last_result{};
    };

    /**
     * @brief The headroom requests of @p mem_type.
     *
     * @param mem_type The memory type.
     * @return A copy of the current state.
     *
     * @see request_headroom()
     */
    [[nodiscard]] HeadroomRequests headroom_requests(MemoryType mem_type) const;

    /**
     * @brief Spills memory without locking. The caller must hold `mutex_`.
     *
     * @param amount The amount of memory (in bytes) to spill.
     * @param mem_type The memory type to spill from.
     * @param recorder Records each spill performed, stamped with the cause of the
     * request.
     * @return The actual amount of memory spilled (in bytes).
     */
    std::size_t spill_unsafe(
        std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
    );

    /**
     * @brief Pause the periodic spill thread unless a headroom request is pending. The
     * caller must hold `mutex_`.
     */
    void pause_unless_requested_unsafe();

    /**
     * @brief Whether round @p round of headroom requests for @p mem_type has been
     * handled. Every round counts as handled once the periodic spill thread has failed.
     *
     * @param mem_type The memory type.
     * @param round The round, see `request_headroom()`.
     * @return True if the round has been handled.
     */
    [[nodiscard]] bool headroom_round_handled(
        MemoryType mem_type, std::uint64_t round
    ) const;

    mutable std::mutex mutex_;
    BufferResource* br_;
    std::size_t spill_function_id_counter_{0};
    std::map<SpillFunctionID, SpillFunction> spill_functions_;
    std::multimap<int, SpillFunctionID, std::greater<>> spill_function_priorities_;
    /**
     * @brief One periodic spill check of @p mem_type, run on the periodic spill thread.
     *
     * An exception from a spill function is reported on `std::cerr` and swallowed, so
     * the thread keeps running and a later check retries.
     *
     * @param mem_type The memory type to make headroom in.
     * @param headroom The headroom to make, see `request_headroom()`.
     * @param reason Why the check spills, see `spill_to_make_headroom()`.
     * @param trigger Who the check spills for, see `spill_to_make_headroom()`.
     * @param failures Consecutive failed checks of @p mem_type. Only the first failure
     * of a streak, and its end, are reported.
     * @return The result of `spill_to_make_headroom()`, or `{headroom, 0}` if a spill
     * function threw.
     */
    HeadroomResult periodic_spill(
        MemoryType mem_type,
        std::int64_t headroom,
        SpillReason reason,
        ReservationContext trigger,
        std::size_t& failures
    ) noexcept;

    /**
     * @brief Take the headroom target of @p mem_type for one periodic check.
     *
     * @param mem_type The memory type.
     * @return The target, the round it starts if it is positive, and who asked for
     * it (see `HeadroomRequests::trigger`).
     */
    std::tuple<std::int64_t, std::optional<std::uint64_t>, ReservationContext>
    take_headroom_request(MemoryType mem_type);

    std::optional<Duration> periodic_spill_check_;
    std::optional<detail::PausableThreadLoop> periodic_spill_thread_;
    PerMemoryType<std::atomic<int>> spills_in_flight_{};
    PerMemoryType<std::atomic<std::uint64_t>> spill_generation_{};
    /// Guards `headroom_requests_`. Never held during a spill. Taken after `mutex_`
    /// when both are held.
    mutable std::mutex headroom_requests_mutex_;
    PerMemoryType<HeadroomRequests> headroom_requests_{};
};


}  // namespace rapidsmpf
