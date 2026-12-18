/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief The memory types of a payload transfer.
 */
struct TransferMemoryTypes {
    MemoryType input;  ///< The memory type of the payload on the sender.
    MemoryType output;  ///< The memory type of the receive buffer on the receiver.

    /**
     * @brief Compare two transfer memory types.
     *
     * @return Whether both the input and the output memory types are equal.
     */
    bool operator==(TransferMemoryTypes const&) const = default;
};

/**
 * @brief Base class of the routes of a `RoutedMetadataPayloadExchange`.
 *
 * A route is the mechanism that moves the payload of a message from a sender to a
 * receiver, on top of a `Communicator`. It doesn't handle metadata, ordering, receive
 * buffer allocation, `AfterSend`, or termination: the exchange does all of that.
 *
 * A payload is moved as one or more chunks. Each chunk is identified by a `ChunkKey`
 * that the exchange assigns, and is moved in a buffer of its own: the whole payload, or
 * a buffer holding part of it. On the sender, `send()` starts sending a chunk. On the
 * receiver, `recv()` starts receiving it into a buffer the exchange provides. When a
 * chunk completes, `progress()` returns its buffer to the exchange.
 *
 * The exchange calls `send()` in the order the chunks to a peer are sent, and `recv()`
 * in the same order on the receiving peer. Chunks may complete in any order.
 *
 * @note A route is not thread-safe. The exchange calls all methods from the same
 * thread, except `transfer_memory_types()`.
 */
class Route {
  public:
    /**
     * @brief The identifier of a payload transfer, unique within an exchange.
     */
    using TransferID = std::uint64_t;

    /**
     * @brief The identifier of a chunk of a payload transfer.
     *
     * A payload moved whole is chunk 0.
     */
    struct ChunkKey {
        TransferID id;  ///< The transfer the chunk belongs to.
        std::uint64_t chunk;  ///< The index of the chunk within the transfer.

        /**
         * @brief Compare two chunk keys, by transfer and then by chunk index.
         *
         * @return The ordering of the two keys.
         */
        auto operator<=>(ChunkKey const&) const = default;
    };

    /**
     * @brief A completed chunk transfer.
     */
    struct Chunk {
        ChunkKey key;  ///< The key of the chunk.
        std::unique_ptr<Buffer> buffer;  ///< The sent or received buffer, never null.
    };

    /**
     * @brief The chunks completed by a call to `progress()`.
     */
    struct Completed {
        std::vector<Chunk> sent;  ///< Completed sends, with their buffers.
        std::vector<Chunk> received;  ///< Completed receives, with their buffers.
    };

    Route() = default;
    virtual ~Route() noexcept = default;
    Route(Route const&) = delete;
    Route& operator=(Route const&) = delete;
    Route(Route&&) = delete;
    Route& operator=(Route&&) = delete;

    /**
     * @brief Get the memory types the route can move a payload between.
     *
     * The result is fixed at construction, and this method may be called from any
     * thread.
     *
     * @return The input and output memory types of the transfers the route supports.
     */
    [[nodiscard]] virtual std::span<TransferMemoryTypes const>
    transfer_memory_types() const noexcept = 0;

    /**
     * @brief Start sending a chunk to a peer.
     *
     * The route owns the buffer until the send completes. Then `progress()` returns it
     * in `Completed::sent`.
     *
     * @param dst The destination rank.
     * @param key The key of the chunk.
     * @param buffer The buffer to send the first @p size bytes of. Must not be
     * `nullptr`.
     * @param size The size of the chunk in bytes. Must be greater than zero and at most
     * the size of @p buffer.
     *
     * @throws std::logic_error If @p buffer is `nullptr`, @p size is zero or exceeds the
     * size of @p buffer, or @p key is already in flight.
     */
    virtual void send(
        Rank dst, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
    ) = 0;

    /**
     * @brief Start receiving a chunk from a peer.
     *
     * The route owns the buffer until the receive completes. Then `progress()` returns
     * it, with the chunk in its first @p size bytes, in `Completed::received`.
     *
     * @param src The source rank.
     * @param key The key of the chunk, as assigned by the sender.
     * @param buffer The receive buffer, with its latest write done. Must not be
     * `nullptr`.
     * @param size The size of the chunk in bytes. Must be greater than zero and at most
     * the size of @p buffer.
     *
     * @throws std::logic_error If @p buffer is `nullptr`, @p size is zero or exceeds the
     * size of @p buffer, or @p key is already in flight.
     */
    virtual void recv(
        Rank src, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
    ) = 0;

    /**
     * @brief Progress the transfers in flight.
     *
     * @return The transfers completed since the last call.
     */
    [[nodiscard]] virtual Completed progress() = 0;

    /**
     * @brief Check if the route has no transfers in flight.
     *
     * @return `true` if no send or receive is in flight.
     */
    [[nodiscard]] virtual bool is_idle() const = 0;
};

}  // namespace rapidsmpf::communicator
