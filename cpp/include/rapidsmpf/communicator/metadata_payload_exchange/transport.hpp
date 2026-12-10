/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>

namespace rapidsmpf::communicator {

/// @brief A pair of memory types: the input (sender) and output (receiver) memory type.
using MemoryTypePair = std::pair<MemoryType, MemoryType>;

/**
 * @brief Base class of the transports of a `RoutedMetadataPayloadExchange`.
 *
 * A transport moves the payload of a message from a sender to a receiver, on top of a
 * `Communicator`. It doesn't handle metadata, ordering, receive buffer allocation,
 * `AfterSend`, or termination: the exchange does all of that.
 *
 * Each payload transfer is identified by a `TransferID` that the exchange assigns. On
 * the sender, `send()` starts the transfer. On the receiver, `recv()` starts it with a
 * receive buffer the exchange allocated. When a transfer completes, `progress()`
 * returns its buffer to the exchange.
 *
 * The exchange calls `send()` in the order the messages to a peer are sent, and
 * `recv()` in the same order on the receiving peer. Transfers may complete in any order.
 *
 * @note A transport is not thread-safe. The exchange calls all methods from the same
 * thread, except `memory_type_pairs()`.
 */
class Transport {
  public:
    /// @brief The identifier of a payload transfer, unique per exchange and sender.
    using TransferID = std::uint64_t;

    /// @brief A completed payload transfer.
    struct Transfer {
        TransferID id;  ///< The identifier of the transfer.
        std::unique_ptr<Buffer> buffer;  ///< The sent or received payload.
    };

    /// @brief The transfers completed by a call to `progress()`.
    struct Completed {
        std::vector<Transfer> sent;  ///< Completed sends, with the sent payloads.
        std::vector<Transfer> received;  ///< Completed receives, with the payloads.
    };

    Transport() = default;
    virtual ~Transport() noexcept = default;
    Transport(Transport const&) = delete;
    Transport& operator=(Transport const&) = delete;
    Transport(Transport&&) = delete;
    Transport& operator=(Transport&&) = delete;

    /**
     * @brief Get the memory type pairs the transport can move a payload between.
     *
     * The pairs are fixed at construction, and this method may be called from any
     * thread.
     *
     * @return The (input, output) memory type pairs.
     */
    [[nodiscard]] virtual std::span<MemoryTypePair const>
    memory_type_pairs() const noexcept = 0;

    /**
     * @brief Start sending a payload to a peer.
     *
     * The transport owns the payload until the send completes. Then `progress()`
     * returns it in `Completed::sent`.
     *
     * @param dst The destination rank.
     * @param id The identifier of the transfer.
     * @param payload The payload to send. Must not be `nullptr`.
     */
    virtual void send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) = 0;

    /**
     * @brief Start receiving a payload from a peer.
     *
     * The transport owns the buffer until the receive completes. Then `progress()`
     * returns it, filled with the payload, in `Completed::received`.
     *
     * @param src The source rank.
     * @param id The identifier of the transfer, as assigned by the sender.
     * @param buffer The receive buffer, with the size of the payload and its latest
     * write done. Must not be `nullptr`.
     */
    virtual void recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) = 0;

    /**
     * @brief Progress the transfers in flight.
     *
     * @return The transfers completed since the last call.
     */
    [[nodiscard]] virtual Completed progress() = 0;

    /**
     * @brief Check if the transport has no transfers in flight.
     *
     * @return `true` if no send or receive is in flight.
     */
    [[nodiscard]] virtual bool is_idle() const = 0;
};

}  // namespace rapidsmpf::communicator
