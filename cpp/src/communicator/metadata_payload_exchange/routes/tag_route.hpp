/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <set>
#include <span>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>

#include "route.hpp"

namespace rapidsmpf::communicator {

/**
 * @brief A route that moves payloads with the tag API of the `Communicator`.
 *
 * Chunks are sent and received on one tag. Since messages with the same source and tag
 * match in the order they were sent, the receives must be started in the order the
 * peer sent the chunks, as `Route` guarantees.
 *
 * Moves payloads between all addressable memory types.
 */
class TagRoute final : public Route {
  public:
    /**
     * @brief Constructor.
     *
     * @param comm The communicator to use.
     * @param tag The tag of the payload messages. No other messages may use it.
     *
     * @throws std::logic_error If @p comm is `nullptr`.
     */
    TagRoute(std::shared_ptr<Communicator> comm, Tag tag);

    ~TagRoute() noexcept override = default;

    /// @copydoc Route::transfer_memory_types
    [[nodiscard]] std::span<TransferMemoryTypes const>
    transfer_memory_types() const noexcept override;

    /// @copydoc Route::send
    void send(
        Rank dst, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
    ) override;

    /// @copydoc Route::recv
    void recv(
        Rank src, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
    ) override;

    /// @copydoc Route::progress
    [[nodiscard]] Completed progress() override;

    /// @copydoc Route::is_idle
    [[nodiscard]] bool is_idle() const override;

  private:
    // Keyed by a local sequence number, the key type of `Communicator::test_some()`.
    using FutureMap =
        std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>;

    /**
     * @brief The chunks in flight in one direction.
     */
    struct InFlight {
        FutureMap futures;  ///< By sequence number.
        std::unordered_map<std::size_t, ChunkKey> keys;  ///< By sequence number.
        std::set<ChunkKey> started;  ///< The keys of the chunks.
    };

    /**
     * @brief Adds a started chunk to @p in_flight, once its communication is posted.
     */
    void track(
        InFlight& in_flight, ChunkKey key, std::unique_ptr<Communicator::Future> future
    );

    /**
     * @brief Moves the completed chunks of @p in_flight into @p out.
     */
    void complete(InFlight& in_flight, std::vector<Chunk>& out);

    std::shared_ptr<Communicator> comm_;
    Tag const tag_;
    std::vector<TransferMemoryTypes> transfer_memory_types_;
    InFlight sends_;
    InFlight recvs_;
    std::size_t next_seq_{0};
};

}  // namespace rapidsmpf::communicator
