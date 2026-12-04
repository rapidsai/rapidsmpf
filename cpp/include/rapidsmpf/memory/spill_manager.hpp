/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <atomic>
#include <compare>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <span>

#include <rapidsmpf/memory/memory_type.hpp>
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
     * A spill function receives the memory type to free and a requested spill size in
     * bytes, and returns the actual number of bytes spilled from that memory type. A
     * spill function that holds no data in the requested memory type returns zero.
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
    using SpillFunction =
        std::function<std::size_t(std::size_t amount, MemoryType mem_type)>;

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

    /// @brief What an asynchronous headroom request found and did.
    struct TypedHeadroomResult {
        /// The memory type that had room, or in which memory was spilled.
        MemoryType mem_type;
        /// What the request found and did in that memory type.
        HeadroomResult result;

        /// @brief Member-wise comparison, `mem_type` first.
        /// @return The ordering of the two results.
        auto operator<=>(TypedHeadroomResult const&) const = default;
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
     * The same thread runs the requests of `async_spill_to_make_headroom()`.
     */
    SpillManager(
        BufferResource* br, std::optional<Duration> periodic_spill_check = std::nullopt
    );

    /**
     * @brief Destructor for SpillManager.
     *
     * Cleans up any allocated resources and stops periodic spill checks if active (this
     * will block until all spill functions has stopped). Requests of
     * `async_spill_to_make_headroom()` that have not started running when destruction
     * begins are not run: their futures fail with a `std::future_error` whose code is
     * `std::future_errc::broken_promise`. A spill already running finishes first.
     *
     * No other thread may call into the spill manager concurrently with or after its
     * destruction. Only spill functions may, since destruction waits for a running
     * spill to return.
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
     * @return The actual amount of memory spilled (in bytes), which may be more, less
     * or equal to the requested.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`.
     */
    std::size_t spill(std::size_t amount, MemoryType mem_type);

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
     * @return The deficit found under the spill lock and what was spilled towards it.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`.
     *
     * @see BufferResource::memory_available_for_reservation()
     */
    HeadroomResult spill_to_make_headroom(
        std::int64_t headroom = 0, MemoryType mem_type = MemoryType::DEVICE
    );

    /**
     * @brief Asks the periodic spill thread to make headroom, without waiting for it.
     *
     * Queues a request and wakes the periodic spill thread, which runs the queued
     * requests before its periodic check. Queueing never waits for a running spill. A
     * request runs `spill_to_make_headroom()` and completes once @p mem_type has room or
     * the spill freed something. Each request reads its deficit under the spill lock, so
     * requests queued behind a spill that already made the headroom complete without
     * spilling again.
     *
     * If the spill frees nothing, the request stays queued and the thread stops running
     * requests until its next iteration, after the next spill period or when a new
     * request wakes it. The request then goes behind the other queued requests, so they
     * are tried first. A spill function that throws counts as freeing nothing; the
     * periodic check reports its error. So the future stays pending as long as nothing
     * in @p mem_type can be spilled, and a request that cannot free memory costs at most
     * one spill per iteration of the thread. Dropping the future does not cancel the
     * request: it completes once there is room, without spilling more than its deficit.
     *
     * The future fails only with a `std::future_error` whose code is
     * `std::future_errc::broken_promise`, which means that the request will never run:
     * there is no periodic spill thread (`periodic_spill_check` is `std::nullopt`), that
     * thread has failed, or the spill manager is being destroyed. The request is never
     * run inline; use `spill_to_make_headroom()` to spill on the calling thread.
     *
     * Must not be called concurrently with or after the destruction of the spill
     * manager, see `~SpillManager()`.
     *
     * @param headroom The target amount of headroom (in bytes), as in
     * `spill_to_make_headroom()`.
     * @param mem_type The memory type to make headroom in, `MemoryType::DEVICE` by
     * default.
     * @return A future holding the room found or the memory spilled, or
     * `broken_promise`.
     *
     * @throws std::invalid_argument if @p mem_type has no lower memory type to spill
     * into, i.e. `MemoryType::DISK`. Thrown at once, not through the future.
     */
    [[nodiscard]] std::future<TypedHeadroomResult> async_spill_to_make_headroom(
        std::int64_t headroom = 0, MemoryType mem_type = MemoryType::DEVICE
    );

    /**
     * @brief Asks the periodic spill thread to make headroom in any of several memory
     * types, without waiting for it.
     *
     * Like the single-type overload, but each time the request runs, it tries the types
     * in order of their deficit, smallest first, until one has room or a spill of it
     * frees something. It stays queued if none does.
     *
     * @param headroom The target amount of headroom (in bytes).
     * @param mem_types The memory types to make headroom in. Must not be empty or hold
     * a type twice.
     * @return A future holding the room found or the memory spilled, or
     * `broken_promise`.
     *
     * @throws std::invalid_argument if @p mem_types is empty, holds a type twice, or
     * holds a memory type that has no lower memory type to spill into. Thrown at once.
     */
    [[nodiscard]] std::future<TypedHeadroomResult> async_spill_to_make_headroom(
        std::int64_t headroom, std::span<MemoryType const> mem_types
    );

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
     * @brief Spills memory without locking. The caller must hold `mutex_`.
     *
     * @param amount The amount of memory (in bytes) to spill.
     * @param mem_type The memory type to spill from.
     * @return The actual amount of memory spilled (in bytes).
     */
    std::size_t spill_unsafe(std::size_t amount, MemoryType mem_type);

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
     * @param failures Consecutive failed checks of @p mem_type. Only the first failure
     * of a streak, and its end, are reported.
     */
    void periodic_spill(MemoryType mem_type, std::size_t& failures) noexcept;

    /// @brief A request of `async_spill_to_make_headroom()`.
    struct HeadroomRequest {
        std::int64_t headroom;  ///< The headroom to make.
        /// The memory types to make it in, distinct, in the order of the last attempt
        /// (the caller's order before the first). Only the first `num_mem_types` are
        /// used.
        std::array<MemoryType, ADDRESSABLE_MEMORY_TYPES.size()> mem_type_storage;
        std::uint8_t num_mem_types;  ///< How many of `mem_type_storage` are used.
        std::promise<TypedHeadroomResult> promise;  ///< Receives the result.
    };

    /**
     * @brief Queue a request and wake the spill thread, or fail the request if no
     * thread will run it.
     *
     * @param headroom The headroom to make.
     * @param mem_types The memory types to make it in, already validated: distinct and
     * spillable, so at most `ADDRESSABLE_MEMORY_TYPES.size()`.
     * @return The future of the request.
     */
    [[nodiscard]] std::future<TypedHeadroomResult> submit_headroom_request(
        std::int64_t headroom, std::span<MemoryType const> mem_types
    );

    /**
     * @brief Try to make the headroom of @p request, completing it on success.
     *
     * Tries its memory types in order of their deficit, smallest first.
     *
     * @param request The request.
     * @return True if a type had room or a spill of it freed something, in which case
     * the promise is fulfilled. False if every spill freed nothing or threw.
     */
    [[nodiscard]] bool try_headroom_request(HeadroomRequest& request) noexcept;

    /**
     * @brief Run the queued headroom requests, until one frees nothing.
     *
     * Takes the whole queue at once, so requests queued meanwhile wait for the next
     * call. The request that freed nothing is put back behind all others, the requests
     * not yet tried in front of it. Runs on the periodic spill thread.
     */
    void run_headroom_requests() noexcept;

    /**
     * @brief Fail the queued headroom requests with `broken_promise`, without running
     * them.
     */
    void fail_headroom_requests() noexcept;

    /**
     * @brief Pause the spill thread if it has nothing left to do.
     *
     * That is, if there are no spill functions and no queued headroom requests. Call
     * with `mutex_` held, so that `add_spill_function()` can't resume the thread between
     * the check and the pause.
     */
    void pause_spill_thread_if_idle() noexcept;

    // Guards `headroom_requests_` only, never held while spilling, so queueing a request
    // never waits for a running spill. Declared before `periodic_spill_thread_`, which
    // uses them, so they outlive it.
    std::mutex headroom_requests_mutex_;
    std::deque<HeadroomRequest> headroom_requests_;

    std::optional<detail::PausableThreadLoop> periodic_spill_thread_;
    PerMemoryType<std::atomic<int>> spills_in_flight_{};
    PerMemoryType<std::atomic<std::uint64_t>> spill_generation_{};
};


}  // namespace rapidsmpf
