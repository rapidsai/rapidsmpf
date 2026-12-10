/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief Exchange of messages with serialized metadata and a payload between ranks.
 *
 * A message is a `Message`: serialized metadata, an optional payload `Buffer`, and the
 * peer rank it is sent to or received from. This is the exchange used by the
 * collectives. Currently, all messages are exchanged by a `TagMetadataPayloadExchange`.
 *
 * @note This class is not thread-safe. All methods except `sendable_memory_types()` must
 * be called from the same thread.
 *
 * The exchange only communicates with its `peers`: messages can only be sent to a
 * peer, are only received from peers, and `finish()` and `is_idle()` only involve
 * peers. The peers must not include the calling rank or duplicates, and the peer
 * relation must be symmetric: if rank A has rank B as a peer, rank B has rank A as a
 * peer. This is not checked: if rank B does not have rank A as a peer, rank A waits
 * forever for the termination marker of rank B and never becomes idle, and messages
 * from rank A stay unreceived on rank B, where a later exchange reusing the operation
 * ID may receive them. Use `all_remote_ranks()` to communicate with every other rank.
 *
 * An exchange is used in three steps:
 * 1. Send messages with `send()`, and call `progress()`, `recv()` and `release_sent()`
 *    regularly.
 * 2. Call `finish()` once no more messages will be sent.
 * 3. Keep calling `progress()`, `recv()` and `release_sent()` until `is_idle()` returns
 *    `true`.
 *
 * Only then can the exchange be destroyed and its operation ID be reused. Destroying it
 * earlier logs a warning.
 *
 * Messages sent to a peer are received by that peer in the order they were sent. No
 * ordering is guaranteed between messages to or from different peers.
 *
 * Receive buffers are allocated with `ReceiveBufferPolicy::allocate`, which is called
 * on the thread calling `progress()` and must not block or spill:
 * - The order in which receive buffers are allocated is unspecified. Only the delivery
 *   order above is guaranteed.
 * - When called with `AllocationMode::MAY_FAIL`, the allocator may return `nullptr` to
 *   indicate that memory is not available right now. The message is kept and the
 *   allocation is retried on later calls to `progress()`. A message is never dropped
 *   or delivered without its payload.
 * - If no allocation succeeds within `allocation_timeout`, one pending message is
 *   forced: the allocator is called with `AllocationMode::MUST_SUCCEED` and must
 *   return a buffer or throw. An exception thrown by the allocator propagates out of
 *   `progress()` and is a fatal, unrecoverable error: the exchange can't be used
 *   afterwards. Only one message is forced per timeout. The timeout measures time
 *   without any successful allocation, not how long a single message has waited, so
 *   a message can wait longer while other allocations keep succeeding.
 *
 * A forced receive buffer may overbook memory. If
 * `ReceiveBufferPolicy::on_forced_receive` is set, it is called on the thread calling
 * `progress()` with the received payload of each message whose receive buffer was forced,
 * before the message is delivered, and returns the payload to deliver, for example the
 * payload moved to a lower memory type (see `MoveForcedReceiveToDisk`). `progress()`
 * blocks while it runs. Without it, the payload is delivered in the forced buffer. An
 * exception thrown by it propagates out of `progress()` and is a fatal, unrecoverable
 * error, like one thrown by the allocator.
 *
 * Only payloads in `sendable_memory_types()` of their destination can be sent.
 *
 * The shuffler and the collectives create their exchanges with `from_options()` and the
 * options of their communicator (`Communicator::options()`).
 */
class RoutedMetadataPayloadExchange {
  public:
    using Message = MetadataPayloadExchange::Message;  ///< A message.
    using AllocateBufferFn =
        MetadataPayloadExchange::AllocateBufferFn;  ///< A receive buffer allocator.
    using AllocationMode =
        MetadataPayloadExchange::AllocationMode;  ///< A receive buffer allocation mode.
    using AfterSend = MetadataPayloadExchange::AfterSend;  ///< What happens after send.
    using OnForcedReceiveFn =
        MetadataPayloadExchange::OnForcedReceiveFn;  ///< A forced-receive function.
    using ReceiveBufferPolicy =
        MetadataPayloadExchange::ReceiveBufferPolicy;  ///< A receive buffer policy.

    /**
     * @brief Constructor.
     *
     * @param comm The communicator to use for operations.
     * @param op_id The operation ID for tagging messages.
     * @param peers The ranks to communicate with.
     * @param receive_buffer_policy How receive buffers for incoming data are allocated
     * and how forced receives are handled.
     * @param allocation_timeout Progress timeout for receive buffer allocations.
     * @param br Buffer resource passed to the functions of @p receive_buffer_policy, and
     * whose statistics track communication operations. Must not be `nullptr`.
     *
     * @throws std::out_of_range If a peer is not a rank of @p comm.
     * @throws std::invalid_argument If @p peers contains the calling rank or duplicates,
     * or if `allocate` of @p receive_buffer_policy is empty.
     */
    RoutedMetadataPayloadExchange(
        std::shared_ptr<Communicator> comm,
        OpID op_id,
        std::vector<Rank> peers,
        ReceiveBufferPolicy receive_buffer_policy,
        Duration allocation_timeout,
        BufferResource* br
    );

    /**
     * @brief Create an exchange with the settings read from configuration options.
     *
     * This is the entry point for the settings of the exchange that are configured
     * through options, such as the routes that move payloads. No option is read yet:
     * the exchange is the same as the one created by the constructor with the same
     * arguments, whatever @p options contains.
     *
     * Pass the options of the communicator, `comm->options()`, so that the exchange is
     * configured by the options the communicator was created with. Only `UCXX` keeps its
     * creation options; `MPI` and `Single` return empty options, so every setting has
     * its default value.
     *
     * @param comm The communicator to use for operations.
     * @param op_id The operation ID for tagging messages.
     * @param peers The ranks to communicate with.
     * @param receive_buffer_policy How receive buffers for incoming data are allocated
     * and how forced receives are handled.
     * @param allocation_timeout Progress timeout for receive buffer allocations.
     * @param br Buffer resource passed to the functions of @p receive_buffer_policy, and
     * whose statistics track communication operations. Must not be `nullptr`.
     * @param options Configuration options.
     * @return The exchange.
     *
     * @throws std::out_of_range If a peer is not a rank of @p comm.
     * @throws std::invalid_argument If @p peers contains the calling rank or duplicates,
     * or if `allocate` of @p receive_buffer_policy is empty.
     */
    [[nodiscard]] static std::unique_ptr<RoutedMetadataPayloadExchange> from_options(
        std::shared_ptr<Communicator> comm,
        OpID op_id,
        std::vector<Rank> peers,
        ReceiveBufferPolicy receive_buffer_policy,
        Duration allocation_timeout,
        BufferResource* br,
        config::Options options
    );

    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange const&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange const&) =
        delete;
    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange&&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange&&) = delete;

    /**
     * @brief Get the memory types of payloads that can be sent to a remote rank.
     *
     * Callers must only send payloads in one of these memory types. The result
     * includes at least `ADDRESSABLE_MEMORY_TYPES`, is fixed at construction, and this
     * method may be called from any thread.
     *
     * @param dst The destination rank.
     * @return The sendable memory types in decreasing order of preference.
     */
    [[nodiscard]] std::span<MemoryType const> sendable_memory_types(Rank dst) const;

    /**
     * @brief Send a message to a peer.
     *
     * @param message The message to send.
     *
     * @throw std::invalid_argument if the destination is not a peer or the message's
     * payload is not in `sendable_memory_types()` of its destination.
     */
    void send(std::unique_ptr<Message> message);

    /**
     * @brief Send messages to peers.
     *
     * The whole batch is validated before any message is sent.
     *
     * @param messages The messages to send.
     *
     * @throw std::invalid_argument if a destination is not a peer or a message's
     * payload is not in `sendable_memory_types()` of its destination.
     */
    void send(std::vector<std::unique_ptr<Message>>&& messages);

    /**
     * @brief Progress the exchange.
     *
     * Receives metadata, allocates receive buffers, starts and completes payload
     * transfers, and completes sends. Completed messages are returned by `recv()` and
     * `release_sent()`.
     *
     * Any exception thrown by the receive buffer allocator or by `on_forced_receive`
     * propagates out of this function and is a fatal, unrecoverable error.
     *
     * @throws std::logic_error If `on_forced_receive` returns `nullptr`, which is also
     * fatal.
     */
    void progress();

    /**
     * @brief Take the received messages.
     *
     * Messages from the same peer are returned in the order they were sent.
     *
     * @return The messages received since the last call.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> recv();

    /**
     * @brief Take the retained messages whose send has completed.
     *
     * Returns the messages sent with `AfterSend::RETAIN` whose send has completed, as
     * detected by `progress()`. A released message is unchanged: it has its peer rank,
     * metadata and payload, which can be reused. Messages to the same peer are returned
     * in the order they were sent.
     *
     * @return The sent messages.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> release_sent();

    /**
     * @brief Signal that no more messages will be sent.
     *
     * Sends a termination marker to every peer, telling it how many messages to expect.
     * After this, `send()` must not be called. Calling it again has no effect.
     */
    void finish();

    /**
     * @brief Check if `finish()` has been called.
     *
     * @return `true` if `finish()` has been called.
     */
    [[nodiscard]] bool is_finished() const;

    /**
     * @brief Check if the exchange is idle.
     *
     * Before `finish()`, `true` means no transfer is in progress, and no messages wait
     * to be returned by `recv()` or `release_sent()`. After `finish()`, `true`
     * additionally requires that every peer has sent its termination marker and all its
     * messages have been received. Then the exchange can be destroyed and its operation
     * ID reused.
     *
     * @return `true` if the exchange is idle.
     */
    [[nodiscard]] bool is_idle() const;

  private:
    std::unique_ptr<TagMetadataPayloadExchange> tag_;
};

}  // namespace rapidsmpf::communicator
