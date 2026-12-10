/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <coro/event.hpp>
#include <coro/task.hpp>

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

namespace rapidsmpf::streaming {

/**
 * @brief Asynchronous (coroutine) interface to `coll::AllGather`.
 *
 * Once the AllGather is created, many tasks may insert data into it. If multiple tasks
 * insert data, the user is responsible for arranging that `insert_finished` is only
 * called after all `insert`ions have completed. A single consumer task should extract
 * data.
 *
 * @warning `insert_finished()` must be called and the allgather must have completed,
 * as signalled by `wait()` or `extract_all()`, before the object is destroyed.
 * Otherwise destruction terminates the process.
 */
class AllGather {
  public:
    /// @copydoc coll::AllGather::Ordered
    using Ordered = rapidsmpf::coll::AllGather::Ordered;
    /**
     * @brief Construct an asynchronous allgather.
     *
     * @param ctx Streaming context
     * @param comm Communicator for the collective operation.
     * @param op_id Unique identifier for the allgather.
     * @param reservation_context Opaque telemetry attribution token for internal
     * reservations.
     */
    AllGather(
        std::shared_ptr<Context> ctx,
        std::shared_ptr<Communicator> comm,
        OpID op_id,
        ReservationContext reservation_context = {}
    );

    AllGather(AllGather const&) = delete;
    AllGather& operator=(AllGather const&) = delete;
    AllGather(AllGather&&) = delete;
    AllGather& operator=(AllGather&&) = delete;

    ~AllGather() noexcept;

    /**
     * @brief Gets the streaming context associated with this AllGather object.
     *
     * @return Shared pointer to context.
     */
    [[nodiscard]] std::shared_ptr<Context> const& ctx() const noexcept;

    /**
     * @brief Gets the communicator associated with this AllGather.
     *
     * @return Shared pointer to communicator.
     */
    [[nodiscard]] std::shared_ptr<Communicator> const& comm() const noexcept;

    /**
     * @brief Insert a chunk into the allgather.
     *
     * @param sequence_number The sequence number for this chunk.
     * @param chunk The chunk to insert.
     *
     * @throws Rethrows the exception raised on the progress thread on behalf of this
     * allgather, if any, see `rapidsmpf::coll::AllGather::insert()`.
     */
    void insert(std::uint64_t sequence_number, PackedData&& chunk);

    /// @copydoc rapidsmpf::coll::AllGather::insert_finished()
    void insert_finished();

    /**
     * @brief Wait for the allgather to complete on this rank.
     *
     * The allgather completes once every rank has called `insert_finished()` and all
     * data has arrived. After that, the `op_id` may be reused.
     *
     * Several coroutines may await `wait()` concurrently, also next to `extract_all()`.
     *
     * @return Coroutine that completes when the allgather has completed.
     *
     * @throws Rethrows the exception raised on the progress thread on behalf of the
     * allgather, if it failed.
     */
    [[nodiscard]] coro::task<void> wait();

    /**
     * @brief Check whether the allgather completed or failed on this rank.
     *
     * The allgather may then be destroyed, and `wait()` returns, or rethrows its error,
     * right away.
     *
     * @return True if the allgather completed or failed on this rank.
     */
    [[nodiscard]] bool is_complete() const noexcept;

    /**
     * @brief Extract all gathered data.
     *
     * @param ordered If the extracted data should be ordered. If ordered, return data
     * will be ordered first by rank and then by sequence number of the inserted chunks on
     * that rank.
     *
     * @return Coroutine that completes when all data is available for extraction and
     * returns the data.
     */
    coro::task<std::vector<PackedData>> extract_all(Ordered ordered = Ordered::YES);

  private:
    coro::event
        event_{};  ///< Event tracking whether all data has arrived and can be extracted.
    std::shared_ptr<Context> ctx_;  ///< Streaming context.
    coll::AllGather gatherer_;  ///< Underlying collective allgather.
};

namespace actor {

/**
 * @brief Create an allgather actor for a single allgather operation.
 *
 * This is a streaming version of `rapidsmpf::coll::AllGather` that operates on
 * packed data received through `Channel`s.
 *
 * @param ctx The streaming context to use.
 * @param comm Communicator for the collective operation.
 * @param ch_in Input channel providing `PackedData`s to be gathered.
 * @param ch_out Output channel where the gathered `PackedData`s are sent.
 * @param op_id Unique identifier for the operation.
 * @param ordered If the extracted data should be sent to the output channel with sequence
 * numbers corresponding to the global total order of input chunks. If yes, then the
 * sequence numbers of the extracted data will be ordered first by rank and then by input
 * sequence number. If no, the sequence number of the extracted chunks will have no
 * relation to any input sequence order.
 * @param reservation_context Opaque telemetry attribution token for internal
 * reservations and the messages sent to @p ch_out.
 *
 * @return A streaming actor that completes when the allgather is finished and the output
 * channel is drained.
 */
Actor allgather(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    std::shared_ptr<Channel> ch_in,
    std::shared_ptr<Channel> ch_out,
    OpID op_id,
    AllGather::Ordered ordered = AllGather::Ordered::YES,
    ReservationContext reservation_context = {}
);
}  // namespace actor
}  // namespace rapidsmpf::streaming
