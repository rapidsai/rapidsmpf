/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill_manager.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

class Route;

/**
 * @brief Exchange of messages with serialized metadata and a payload between ranks.
 *
 * A message is a `Message`: serialized metadata, an optional payload `Buffer`, and the
 * peer rank it is sent to or received from. This is the exchange used by the
 * collectives.
 *
 * The exchange sends the metadata of each message itself, and moves its payload with
 * a route. Currently, the only route moves payloads with the tag API of the
 * communicator.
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
 * A payload of any memory type can be sent, and the receive buffer allocator may return
 * any memory type. If no route can move the payload between those memory types, the
 * exchange stages it: on the sender, it copies the payload into a memory type the route
 * takes, and on the receiver, it receives the payload into a memory type the route can
 * write and copies it into the allocated receive buffer. The copies run on the copy
 * worker of the buffer resource (`BufferResource::copy_worker()`), not on the thread
 * calling `progress()`. A message to a peer waits until all earlier messages to that
 * peer have been sent, so a staged message delays the later messages to its peer, but
 * not the messages to other peers. The worker runs one copy at a time for all users of
 * the buffer resource, so a slow copy, such as a large disk read, delays the staging
 * copies of every peer and every exchange.
 *
 * Staging buffers are reserved in the least preferred memory type that fits. If none
 * fits, the exchange asks the spill manager for headroom (see
 * `SpillManager::HeadroomRequester`) and retries on later calls to `progress()`:
 * - On the sender, if no staging buffer is reserved within `allocation_timeout`, the
 *   oldest waiting message is forced: its staging buffer is reserved in the least
 *   preferred memory type, overbooking memory.
 * - On the receiver, the staging buffer is part of the receive buffer allocation: with
 *   `AllocationMode::MAY_FAIL`, the allocated receive buffer is kept while the staging
 *   buffer is retried, and only a forced allocation overbooks it. If only the staging
 *   buffer is forced, the receive buffer doesn't count as forced for
 *   `ReceiveBufferPolicy::on_forced_receive`.
 *
 * A forced staging buffer throws `rapidsmpf::reservation_error` from `progress()` if the
 * buffer resource doesn't allow overbooking. Like an exception from a staging copy, this
 * is a fatal, unrecoverable error.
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
     * @param reservation_context The context of the staging buffer reservations and of
     * the spills they request.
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
        BufferResource* br,
        ReservationContext reservation_context = {}
    );

    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange const&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange const&) =
        delete;
    RoutedMetadataPayloadExchange(RoutedMetadataPayloadExchange&&) = delete;
    RoutedMetadataPayloadExchange& operator=(RoutedMetadataPayloadExchange&&) = delete;

    /**
     * @brief Destructor.
     *
     * Waits for the staging copies in flight to finish. Logs a warning if the exchange
     * is not finished and idle.
     */
    ~RoutedMetadataPayloadExchange() noexcept;

    /**
     * @brief Get the memory types of payloads that can be sent to a remote rank.
     *
     * Callers must only send payloads in one of these memory types. Currently, these
     * are all memory types (`MEMORY_TYPES`), since payloads are staged when needed. The
     * result is fixed at construction, and this method may be called from any thread.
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
     * @throw std::overflow_error if the exchange would exceed 2^32 sent messages.
     * @throw std::exception Any exception thrown by a staging copy of an earlier
     * message, for example `std::runtime_error` if a disk payload can't be read. This is
     * a fatal, unrecoverable error, and later calls to `send()` and `progress()` throw it
     * again.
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
     * @throw std::overflow_error if the exchange would exceed 2^32 sent messages.
     * @throw std::exception Any exception thrown by a staging copy of an earlier
     * message, for example `std::runtime_error` if a disk payload can't be read. This is
     * a fatal, unrecoverable error, and later calls to `send()` and `progress()` throw it
     * again.
     */
    void send(std::vector<std::unique_ptr<Message>>&& messages);

    /**
     * @brief Progress the exchange.
     *
     * Receives metadata, allocates receive buffers, starts and completes payload
     * transfers, and completes sends. Completed messages are returned by `recv()` and
     * `release_sent()`.
     *
     * Any exception thrown by the receive buffer allocator or by a staging copy
     * propagates out of this function and is a fatal, unrecoverable error. A failed
     * staging copy is thrown again by every later call.
     *
     * @throws rapidsmpf::reservation_error If a staging buffer is forced and the buffer
     * resource doesn't allow overbooking.
     * @throws std::runtime_error If the receive buffer allocator returns `nullptr` with
     * `AllocationMode::MUST_SUCCEED`.
     * @throws std::logic_error If `on_forced_receive` returns `nullptr`, or if received
     * metadata is truncated or has a corrupt trailer.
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
     *
     * The termination marker is sent right away, so it can arrive before messages that
     * are still waiting to be staged or sent. The peer keeps receiving until it has all
     * the messages the termination marker counts.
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
    /// The identifier of a payload transfer, see `Route::TransferID`.
    using TransferID = std::uint64_t;

    /// @brief A message to send, waiting for earlier messages to the same peer or for
    /// its staging copy.
    struct Outgoing {
        std::unique_ptr<Message> message;
        TransferID id{0};
        std::size_t payload_size{0};
        std::uint8_t route{0};  ///< Index into `routes_`.
        /// Whether the payload is copied into a staging buffer before it is sent.
        bool needs_staging{false};
        /// The staging buffer, once reserved.
        std::unique_ptr<Buffer> staged;
        /// The staging copy into `staged`, once started. Shared, so a failed copy
        /// throws again on every later call.
        std::shared_future<void> staging;

        [[nodiscard]] bool is_awaiting_staging_buffer() const {
            return needs_staging && staged == nullptr;
        }
    };

    /// @brief A received message, waiting for its payload.
    struct Incoming {
        std::unique_ptr<Message> message;
        TransferID id{0};
        std::size_t payload_size{0};
        std::uint8_t route{0};  ///< Index into `routes_`.
        MemoryType input{MemoryType::HOST};  ///< The memory type the payload was sent in.
        std::uint64_t arrival{0};  ///< Local arrival order, used to pick the oldest.
        /// Whether the receive buffer was allocated by forcing progress.
        bool forced_allocation{false};
        /// The allocated receive buffer, if the payload is received into a staging buffer
        /// and copied into it afterwards. Set before the staging buffer is reserved.
        std::unique_ptr<Buffer> staged_into;
        /// The buffer the route received the payload into, once the receive completed.
        std::unique_ptr<Buffer> arrived;
        /// The staging copy from `arrived` into `staged_into`, once started. Shared, so
        /// a failed copy throws again on every later call.
        std::shared_future<void> staging;

        [[nodiscard]] bool is_awaiting_buffer() const {
            return payload_size > 0 && message->data() == nullptr;
        }
    };

    /// @brief A message sent with `AfterSend::RETAIN`, waiting for its send to complete.
    struct Retained {
        /// The message, without its payload.
        std::unique_ptr<Message> message;
        TransferID id{0};
        bool has_payload{false};
    };

    /// @brief The communication state of a single peer.
    struct PeerState {
        // Messages to send, in order.
        std::deque<Outgoing> outgoing;
        // Received messages waiting for their payload receive to start, in order.
        std::deque<Incoming> incoming;
        // Messages whose payload receive has started, in order.
        std::deque<Incoming> in_transit;
        // Retained messages, in send order.
        std::deque<Retained> retained;
        // Messages in `incoming` waiting for a receive buffer.
        std::size_t num_awaiting_buffer{0};
        // Messages sent to the peer.
        std::size_t messages_sent{0};
        // Messages received from the peer.
        std::size_t messages_received{0};
        // Messages sent by the peer, known once `terminated` is set.
        std::size_t messages_expected{0};
        // Whether the termination marker of the peer has been received.
        bool terminated{false};

        [[nodiscard]] bool received_all() const noexcept {
            return terminated && messages_received >= messages_expected;
        }

        [[nodiscard]] bool io_idle() const noexcept {
            return outgoing.empty() && incoming.empty() && in_transit.empty()
                   && retained.empty();
        }
    };

    [[nodiscard]] std::uint8_t select_route(MemoryType input) const;
    [[nodiscard]] std::unique_ptr<Buffer> allocate_staging(
        std::size_t size,
        std::span<MemoryType const> accepted,
        AllocationMode mode,
        SpillManager::HeadroomRequester& requester
    );
    [[nodiscard]] std::shared_future<void> submit_staging_copy(
        Buffer& dst, Buffer const& src, std::size_t size
    );
    void start_sends();
    [[nodiscard]] bool try_attach_staging_buffer(Outgoing& out, AllocationMode mode);
    void force_staging_progress_if_stalled();
    void send_outgoing(Rank dst, Outgoing& out);
    void receive_metadata();
    void start_payload_receives();
    [[nodiscard]] bool try_attach_receive_buffer(Incoming& incoming, AllocationMode mode);
    void force_allocation_progress_if_stalled();
    void progress_routes();
    void deliver_received();
    void release_retained();

    std::shared_ptr<Communicator> comm_;
    Tag const metadata_tag_;
    ReceiveBufferPolicy receive_buffer_policy_;
    Duration const allocation_timeout_;
    BufferResource* br_;
    ReservationContext reservation_context_;
    std::shared_ptr<Statistics> statistics_;

    // The routes, in order of preference. The trailer of a message holds the index
    // of the route of its payload.
    std::vector<std::unique_ptr<Route>> routes_;
    // The memory types payloads can be sent in, in decreasing order of preference.
    std::unordered_map<Rank, PeerState> peers_;

    // Receive buffer allocation state:
    // - `total_awaiting_buffer_`: messages waiting for a buffer, over all peers.
    // - `allocation_stall_start_`: start of the current period without a successful
    //   receive buffer allocation, set while at least one message is waiting.
    // - `next_arrival_`: arrival counter for incoming messages.
    std::size_t total_awaiting_buffer_{0};
    std::optional<Clock::time_point> allocation_stall_start_{};
    std::uint64_t next_arrival_{0};
    SpillManager::HeadroomRequester receive_headroom_{};

    // Send staging buffer allocation state, like the receive buffer allocation state:
    // - `total_awaiting_staging_`: messages waiting for a staging buffer.
    // - `staging_stall_start_`: start of the current period without a successful
    //   staging buffer allocation, set while a message to send is waiting for one.
    std::size_t total_awaiting_staging_{0};
    std::optional<Clock::time_point> staging_stall_start_{};
    SpillManager::HeadroomRequester send_headroom_{};

    // Whether `finish()` has been called.
    bool finished_{false};

    // Metadata sends in flight.
    std::vector<std::unique_ptr<Communicator::Future>> metadata_sends_;
    // Completed payload receives, waiting for an earlier message from the same peer.
    std::unordered_map<TransferID, std::unique_ptr<Buffer>> received_payloads_;
    // Payloads of retained messages. `nullptr` while the send is in flight.
    std::unordered_map<TransferID, std::unique_ptr<Buffer>> retained_payloads_;
    // Messages ready to be returned by `recv()`.
    std::vector<std::unique_ptr<Message>> received_messages_;
    // Sent messages ready to be returned by `release_sent()`.
    std::vector<std::unique_ptr<Message>> sent_messages_;

    // Sequence number of the next message, combined with the rank into a TransferID.
    std::uint64_t next_message_id_{0};
};

}  // namespace rapidsmpf::communicator
