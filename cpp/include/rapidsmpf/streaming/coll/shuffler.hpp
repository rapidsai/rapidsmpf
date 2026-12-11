/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include <coro/event.hpp>
#include <coro/task.hpp>

#include <rapidsmpf/shuffler/shuffler.hpp>
#include <rapidsmpf/streaming/chunks/partition.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

namespace rapidsmpf::streaming {

/**
 * @brief An asynchronous shuffler that wraps the synchronous shuffler with a coroutine
 * interface.
 *
 * ShufflerAsync provides an asynchronous interface to the shuffler, allowing data to be
 * inserted and then extracted after the shuffle completes. All local partitions complete
 * simultaneously, so extraction is non-blocking after awaiting `wait()`.
 *
 * @warning `insert_finished()` must be called and the shuffle must have completed, as
 * signalled by `wait()`, before the object is destroyed. Otherwise destruction
 * terminates the process.
 *
 * Example usage:
 * @code{.cpp}
 * auto shuffle = ShufflerAsync(...);
 * while (...) {
 *   co_await shuffle.insert_async(...);
 * }
 * shuffle.insert_finished();
 * co_await shuffle.wait();
 * for (auto pid : shuffle.local_partitions()) {
 *   auto chunks = shuffle.extract(pid);
 *   // process chunks...
 * }
 * @endcode{}
 */
class ShufflerAsync {
  public:
    /**
     * @brief Constructs a new ShufflerAsync instance.
     *
     * @param ctx The streaming context to use.
     * @param comm Communicator for the collective operation.
     * @param op_id Unique operation ID for this shuffle. Must not be reused until all
     * participants have completed the shuffle operation.
     * @param total_num_partitions Total number of partitions to shuffle data into.
     * @param partition_owner Function that maps a partition ID to its owning rank/node.
     * Defaults to round-robin distribution.
     * @param reservation_context Opaque telemetry attribution token for internal
     * reservations.
     *
     * @note The caller promises that inserted buffers are stream-ordered with respect
     * to their own stream, and extracted buffers are likewise guaranteed to be stream-
     * ordered with respect to their own stream.
     */
    ShufflerAsync(
        std::shared_ptr<Context> ctx,
        std::shared_ptr<Communicator> comm,
        OpID op_id,
        shuffler::PartID total_num_partitions,
        shuffler::Shuffler::PartitionOwner partition_owner =
            shuffler::Shuffler::round_robin,
        ReservationContext reservation_context = {}
    );

    // Prevent copying
    ShufflerAsync(ShufflerAsync const&) = delete;
    ShufflerAsync& operator=(ShufflerAsync const&) = delete;

    ~ShufflerAsync() noexcept;

    /**
     * @brief Gets the streaming context associated with this shuffler.
     *
     * @return A reference to the shared context object.
     */
    [[nodiscard]] constexpr std::shared_ptr<Context> const& ctx() const {
        return ctx_;
    }

    /**
     * @brief Gets the communicator associated with this shuffler.
     *
     * @return Shared pointer to communicator.
     */
    [[nodiscard]] std::shared_ptr<Communicator> const& comm() const noexcept {
        return shuffler_.comm();
    }

    /**
     * @brief Gets the total number of partitions for this shuffle operation.
     *
     * @return The total number of partitions that data will be shuffled into.
     */
    [[nodiscard]] constexpr shuffler::PartID total_num_partitions() const {
        return shuffler_.total_num_partitions;
    }

    /**
     * @brief Gets the partition owner function used by this shuffler.
     *
     * @return A const reference to the function that maps partition IDs to owning ranks.
     */
    [[nodiscard]] constexpr shuffler::Shuffler::PartitionOwner const&
    partition_owner() const {
        return shuffler_.partition_owner;
    }

    /**
     * @brief Returns the local partition IDs owned by the shuffler.
     *
     * @return A span of partition IDs owned by the shuffler.
     */
    [[nodiscard]] std::span<shuffler::PartID const> local_partitions() const;

    /// @copydoc rapidsmpf::shuffler::Shuffler::insert
    void insert(std::unordered_map<shuffler::PartID, PackedData>&& chunks);

    /**
     * @brief Insert a map of packed data, waiting for memory instead of overbooking.
     *
     * Data for another rank must be in one of its sendable memory types, see
     * `shuffler::Shuffler::exchange()`. `insert()` moves data that isn't, in practice
     * data on disk, with `BufferResource::ensure_memory_type()`, which overbooks the
     * least preferred sendable type right away if none has room.
     *
     * Here, the chunks that can be inserted as they are, data for this rank or already
     * in a sendable memory type, are inserted first. Then each remaining chunk is moved
     * with a reservation that is tried on every sendable type and otherwise awaited
     * with `reserve_memory()` on the sendable type that would be overbooked the least,
     * and inserted right after its move. The coroutine suspends until memory is released
     * and only overbooks, or fails, when the context's `"memory_reserve_timeout"` forces
     * progress.
     *
     * @param chunks A map of partition IDs and their packed data. Taken by value, so
     * the coroutine owns it while it is suspended.
     * @return A coroutine that completes once every chunk has been inserted.
     *
     * @throws rapidsmpf::reservation_error If no progress is possible within the
     * timeout and overbooking is not allowed by `"allow_overbooking_by_default"`. The
     * chunks inserted before the error stay inserted, and the rest are dropped.
     * @throws std::logic_error If called after `insert_finished()`.
     */
    [[nodiscard]] coro::task<void> insert_async(
        std::unordered_map<shuffler::PartID, PackedData> chunks
    );

    /// @copydoc rapidsmpf::shuffler::Shuffler::insert_finished()
    void insert_finished();

    /**
     * @brief Wait for the shuffle to complete on this rank.
     *
     * The shuffle completes once every rank has called `insert_finished()` and all
     * data addressed to this rank has arrived. After that, partitions can be extracted
     * and the `op_id` may be reused.
     *
     * Several coroutines may await `wait()` concurrently.
     *
     * @return A coroutine that completes when the shuffle has completed.
     *
     * @throws Rethrows the exception raised on the progress thread on behalf of the
     * shuffle, if it failed.
     */
    [[nodiscard]] coro::task<void> wait();

    /**
     * @brief Extract all chunks belonging to the specified partition.
     *
     * @param pid The ID of the partition to extract.
     * @throws std::logic_error If the partition has already been extracted or is
     * otherwise not available.
     * @return A vector of PackedData chunks associated with the partition.
     */
    [[nodiscard]] std::vector<PackedData> extract(shuffler::PartID pid);

  private:
    std::shared_ptr<Context> ctx_;
    ReservationContext reservation_context_;
    coro::event
        event_{};  ///< Event tracking whether all data has arrived and can be extracted.
    shuffler::Shuffler shuffler_;
};

namespace actor {
/**
 * @brief Launches a shuffler actor for a single shuffle operation.
 *
 * This is a streaming version of `rapidsmpf::shuffler::Shuffler` that operates on
 * packed partition chunks using channels.
 *
 * It consumes partitioned input data from the input channel and produces output
 * chunks grouped by `partition_owner`.
 *
 * @param ctx The context to use.
 * @param comm Communicator for the collective operation.
 * @param ch_in Input channel providing PartitionMapChunk to be shuffled.
 * @param ch_out Output channel where the resulting PartitionVectorChunks are sent.
 * @param op_id Unique operation ID for this shuffle. Must not be reused until all
 * actors have called `Shuffler::shutdown()`.
 * @param total_num_partitions Total number of partitions to shuffle the data into.
 * @param partition_owner Function that maps a partition ID to its owning rank/node.
 * @param reservation_context Opaque telemetry attribution token for internal
 * reservations and the messages sent to @p ch_out.
 *
 * @return A streaming actor that completes when the shuffling has finished and the
 * output channel is drained.
 */
[[nodiscard]] Actor shuffler(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    std::shared_ptr<Channel> ch_in,
    std::shared_ptr<Channel> ch_out,
    OpID op_id,
    shuffler::PartID total_num_partitions,
    shuffler::Shuffler::PartitionOwner partition_owner = shuffler::Shuffler::round_robin,
    ReservationContext reservation_context = {}
);

}  // namespace actor

}  // namespace rapidsmpf::streaming
