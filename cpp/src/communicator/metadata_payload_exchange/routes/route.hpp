/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf::communicator {

/// @brief The memory types of a payload transfer.
struct TransferMemoryTypes {
    MemoryType input;  ///< The memory type of the payload on the sender.
    MemoryType output;  ///< The memory type of the receive buffer on the receiver.

    /// @brief Compare two transfer memory types.
    /// @return Whether both the input and the output memory types are equal.
    bool operator==(TransferMemoryTypes const&) const = default;
};

/**
 * @brief Base class of the routes of a `RoutedMetadataPayloadExchange`.
 *
 * A route is the mechanism that moves the payload of a message from a sender to a
 * receiver, on top of a `Communicator`. It doesn't handle metadata, ordering, receive
 * buffer allocation, `AfterSend`, or termination: the exchange does all of that.
 *
 * Each payload transfer is identified by a `TransferID` that the exchange assigns. On
 * the sender, `send()` starts the transfer. On the receiver, `recv()` starts it with a
 * receive buffer the exchange allocated. When a transfer completes, `progress()`
 * returns its buffer to the exchange.
 *
 * The exchange calls `send()` in the order the messages to a peer are sent, and
 * `recv()` in the same order on the receiving peer. Transfers may complete in any order.
 *
 * @note A route is not thread-safe. The exchange calls all methods from the same
 * thread, except `transfer_memory_types()`.
 */
class Route {
  public:
    /// @brief The identifier of a payload transfer, unique among the transfers of an
    /// exchange to and from all peers.
    using TransferID = std::uint64_t;

    /// @brief A completed payload transfer.
    struct Transfer {
        TransferID id;  ///< The identifier of the transfer.
        std::unique_ptr<Buffer> buffer;  ///< The sent or received payload, never null.
    };

    /// @brief The transfers completed by a call to `progress()`.
    struct Completed {
        std::vector<Transfer> sent;  ///< Completed sends, with the sent payloads.
        std::vector<Transfer> received;  ///< Completed receives, with the payloads.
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
     * @brief Start sending a payload to a peer.
     *
     * The route owns the payload until the send completes. Then `progress()`
     * returns it in `Completed::sent`.
     *
     * @param dst The destination rank.
     * @param id The identifier of the transfer.
     * @param payload The payload to send. Must not be `nullptr`.
     *
     * @throws std::logic_error If @p payload is `nullptr` or @p id is already in flight.
     */
    virtual void send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) = 0;

    /**
     * @brief Start receiving a payload from a peer.
     *
     * The route owns the buffer until the receive completes. Then `progress()`
     * returns it, filled with the payload, in `Completed::received`.
     *
     * @param src The source rank.
     * @param id The identifier of the transfer, as assigned by the sender.
     * @param buffer The receive buffer, with the size of the payload and its latest
     * write done. Must not be `nullptr`.
     *
     * @throws std::logic_error If @p buffer is `nullptr` or @p id is already in flight.
     */
    virtual void recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) = 0;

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
