/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/statistics.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief Interface of the current exchange implementations, such as
 * `TagMetadataPayloadExchange`.
 *
 * Kept until the flat design is complete. The collectives use
 * `RoutedMetadataPayloadExchange`, which defines the semantics of exchanging messages,
 * receive buffer allocation and termination that implementations follow.
 *
 * @note This class is not thread-safe. All methods except `sendable_memory_types()` must
 * be called from the same thread.
 */
class MetadataPayloadExchange {
  public:
    /**
     * @brief Whether a receive buffer allocation may fail.
     *
     * See `AllocateBufferFn`.
     */
    enum class AllocationMode : bool {
        MAY_FAIL,  ///< The allocator may return `nullptr` if memory is not available now.
        MUST_SUCCEED,  ///< The allocator must return a buffer or throw.
    };

    /**
     * @brief Function allocating a receive buffer of the given size.
     *
     * The exchange calls it with its own buffer resource.
     *
     * With `AllocationMode::MAY_FAIL`, it may return `nullptr` if memory is not available
     * right now. With `AllocationMode::MUST_SUCCEED`, it must return a buffer, for
     * example by overbooking memory, or throw if its policy does not allow forcing an
     * allocation. Throwing is a fatal, unrecoverable error, so only throw as the very
     * last resort.
     */
    using AllocateBufferFn = std::function<
        std::unique_ptr<Buffer>(BufferResource*, std::size_t, AllocationMode)>;

    /**
     * @brief Function called with the received payload of a message whose receive
     * buffer was forced, before the message is delivered.
     *
     * The exchange calls it with its own buffer resource and the received payload, and
     * delivers the returned payload, which must not be `nullptr`. It may return the
     * payload unchanged or replace it, for example with the payload moved to another
     * memory type. It consumes `buffer` only on success: if it throws, `buffer` must be
     * left intact. This is reserved for a later fallback, the exchange doesn't use it
     * yet: throwing is a fatal, unrecoverable error for the exchange, and the buffer is
     * destroyed during unwinding.
     */
    using OnForcedReceiveFn = std::function<
        std::unique_ptr<Buffer>(BufferResource* br, std::unique_ptr<Buffer>&& buffer)>;

    /**
     * @brief How an exchange allocates receive buffers and handles forced receives.
     *
     * A receive buffer is forced when it is allocated with
     * `AllocationMode::MUST_SUCCEED`, which may overbook memory.
     *
     * A policy is meant for a single exchange. Its functions may keep state, for example
     * `HeadroomRequestingAllocator`, so don't share a policy, or copies of it, between
     * exchanges.
     */
    struct ReceiveBufferPolicy {
        /**
         * @brief Allocates receive buffers, see `AllocateBufferFn`. Must not be empty.
         */
        AllocateBufferFn allocate;

        /**
         * @brief Optional function called with the received payload of a message whose
         * receive buffer was forced, see `OnForcedReceiveFn`.
         *
         * If empty, the payload is delivered in the forced receive buffer.
         */
        OnForcedReceiveFn on_forced_receive{};
    };

    /**
     * @brief What happens to an outgoing message once it has been sent.
     */
    enum class AfterSend : bool {
        DISCARD,  ///< The message is discarded.
        RETAIN,  ///< The message is retained and returned by `release_sent()`.
    };

    /**
     * @brief Message class for communication.
     *
     * This class contains the essential information needed for communication:
     * data payload, metadata, and peer rank (source/destination).
     */
    class Message {
      public:
        /**
         * @brief Construct a new Message.
         *
         * @param peer_rank Destination (outgoing) or source (incoming) rank.
         * @param metadata Serialized metadata.
         * @param data Data buffer (can be nullptr for metadata-only messages).
         * @param after_send What happens to an outgoing message once it has been sent.
         */
        Message(
            Rank peer_rank,
            std::vector<std::uint8_t>&& metadata,
            std::unique_ptr<Buffer> data = nullptr,
            AfterSend after_send = AfterSend::DISCARD
        );

        /**
         * @brief Get the destination rank for outgoing or source rank for incoming
         * messages.
         *
         * @return The rank of the destination or source.
         */
        [[nodiscard]] constexpr Rank peer_rank() const noexcept {
            return peer_rank_;
        }

        /**
         * @brief Get what happens to an outgoing message once it has been sent.
         *
         * @return Whether the message is discarded or retained for `release_sent()`.
         */
        [[nodiscard]] constexpr AfterSend after_send() const noexcept {
            return after_send_;
        }

        /**
         * @brief Get the serialized metadata for this message.
         *
         * This metadata is sent first to inform the receiver about the incoming message.
         *
         * @return The serialized metadata.
         */
        [[nodiscard]] constexpr std::vector<std::uint8_t> const&
        metadata() const noexcept {
            return metadata_;
        }

        /**
         * @brief Release ownership of the metadata.
         *
         * This is typically called when transferring metadata to the communication layer.
         *
         * @return Metadata with ownership transferred.
         */
        [[nodiscard]] std::vector<std::uint8_t> release_metadata() noexcept;

        /**
         * @brief Get the data buffer for this message.
         *
         * @return The data buffer, or nullptr if no data.
         */
        [[nodiscard]] Buffer const* data() const;

        /**
         * @brief Release ownership of the data buffer.
         *
         * This is typically called when transferring a buffer to the communication layer.
         *
         * @return Data buffer with ownership transferred, or nullptr if no data.
         */
        [[nodiscard]] std::unique_ptr<Buffer> release_data() noexcept;

        /**
         * @brief Set the data buffer for this message.
         *
         * This method can be used by implementations to update the data buffer.
         *
         * @param buffer Data buffer to be set.
         */
        void set_data(std::unique_ptr<Buffer> buffer);

      private:
        Rank peer_rank_;
        std::vector<std::uint8_t> metadata_;
        std::unique_ptr<Buffer> data_;
        AfterSend after_send_;
    };

    virtual ~MetadataPayloadExchange() = default;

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
    [[nodiscard]] virtual std::span<MemoryType const> sendable_memory_types(
        Rank dst
    ) const = 0;

    /**
     * @brief Send a single message to a remote rank.
     *
     * Takes ownership of a ready message and manages its transmission, including
     * metadata sending and coordination of data transfer.
     *
     * The messages sent from the calling process to a destination remote rank are
     * guaranteed to be received in the same order as they were sent. No ordering is
     * guaranteed between messages sent to different remote ranks.
     *
     * @param message Message ready to be sent to a remote rank.
     */
    virtual void send(std::unique_ptr<Message> message) = 0;

    /**
     * @brief Send messages to remote ranks.
     *
     * Takes ownership of ready messages and manages their transmission, including
     * metadata sending and coordination of data transfer.
     *
     * The messages sent from the calling process to a destination remote rank are
     * guaranteed to be received in the same order as they were sent. No ordering is
     * guaranteed between messages sent to different remote ranks.
     *
     * @param messages Vector of messages ready to be sent to remote ranks.
     */
    virtual void send(std::vector<std::unique_ptr<Message>>&& messages) = 0;

    /**
     * @brief Progress the communication state machine.
     *
     * Advances the internal state of the communication layer by processing pending
     * operations such as receiving metadata, setting up data transfers, completing
     * data transfers, and cleaning up completed operations. Completed messages are
     * stored internally and can be retrieved via recv().
     *
     * This method should be called periodically to make progress on communication.
     */
    virtual void progress() = 0;

    /**
     * @brief Receive messages from remote ranks.
     *
     * The messages received by the calling process are guaranteed to be received in the
     * same order as they were sent by the source remote rank. No ordering is guaranteed
     * between messages received from different remote ranks.
     *
     * @return Vector of completed messages ready for local processing.
     */
    [[nodiscard]] virtual std::vector<std::unique_ptr<Message>> recv() = 0;

    /**
     * @brief Release retained messages whose send has completed.
     *
     * Returns the messages sent with `AfterSend::RETAIN` whose send has completed, as
     * detected by `progress()`. A released message is unchanged: it has its peer rank,
     * metadata and payload, which can be reused. Messages to the same destination rank
     * are returned in the order they were sent. No ordering is guaranteed between
     * messages sent to different ranks.
     *
     * @return Vector of sent messages.
     */
    [[nodiscard]] virtual std::vector<std::unique_ptr<Message>> release_sent() = 0;

    /**
     * @brief Signal that no more messages will be sent.
     *
     * After calling this method, no further calls to send() are permitted.
     * The implementation sends protocol-level termination markers to all peers so
     * that each receiver knows the exact number of application messages to expect.
     * This enables safe reuse of operation IDs: once all termination markers have
     * been received and all expected messages processed, the communication layer
     * considers itself idle and the tag/op_id can be reused.
     *
     * Calling it again has no effect.
     */
    virtual void finish() = 0;

    /**
     * @brief Check if finish() has been called.
     *
     * @return `true` if finish() has been called, otherwise `false`.
     */
    [[nodiscard]] virtual bool is_finished() const = 0;

    /**
     * @brief Check if the communication layer is currently idle.
     *
     * Indicates whether there are any active or pending communication operations.
     * Before finish() is called, a return value of `true` means no I/O operations
     * are in progress, and no messages wait to be returned by `recv()` or
     * `release_sent()`. After finish() is called, `true` additionally requires that
     * all peers have sent their termination markers and all expected messages have
     * been received, meaning the op_id can safely be reused.
     *
     * @return `true` if the communication layer is idle; `false` if activity is ongoing.
     */
    [[nodiscard]] virtual bool is_idle() const = 0;
};

/**
 * @brief The receive buffer allocator of a `RoutedMetadataPayloadExchange`.
 *
 * See `MetadataPayloadExchange::AllocateBufferFn`. Reserves memory in
 * `ADDRESSABLE_MEMORY_TYPES`, in order of preference, without overbooking. If nothing
 * fits:
 * - With `AllocationMode::MAY_FAIL`, it returns `nullptr`.
 * - With `AllocationMode::MUST_SUCCEED`, it overbooks host memory if
 *   `allow_overbooking_by_default()` of `br` allows it, and otherwise throws
 *   `std::runtime_error`, which is a fatal, unrecoverable error for the exchange.
 *
 * When a `MAY_FAIL` allocation fails, it asks the periodic spill thread for room in
 * `ADDRESSABLE_MEMORY_TYPES` with a `SpillManager::HeadroomRequester`, so that a later
 * attempt succeeds before the timeout forces a message, and starts over after an
 * allocation succeeds. Never blocks and never spills on the calling thread.
 *
 * Keeps the state of its requests, so each exchange needs its own instance, which must
 * always allocate from the same buffer resource. Not thread-safe: an exchange calls its
 * allocator from one thread at a time.
 */
class HeadroomRequestingAllocator {
  public:
    /**
     * @brief Construct an allocator.
     *
     * @param reservation_context Opaque telemetry attribution token attached to the
     * memory reservations, and the trigger of spills made for its headroom requests.
     */
    explicit HeadroomRequestingAllocator(ReservationContext reservation_context = {});

    /**
     * @brief Allocate a receive buffer, see `MetadataPayloadExchange::AllocateBufferFn`.
     *
     * @param br The buffer resource to allocate from.
     * @param size The size of the buffer in bytes.
     * @param mode Whether the allocation may fail.
     * @return The buffer, or `nullptr` if @p mode allows failing and nothing fits.
     *
     * @throws std::runtime_error If the allocation must succeed, nothing fits, and
     * overbooking is not allowed.
     */
    [[nodiscard]] std::unique_ptr<Buffer> operator()(
        BufferResource* br, std::size_t size, MetadataPayloadExchange::AllocationMode mode
    );

  private:
    ReservationContext reservation_context_;
    SpillManager::HeadroomRequester requester_;
};

/**
 * @brief A forced-receive function of a `RoutedMetadataPayloadExchange` that moves the
 * payload to disk.
 *
 * See `MetadataPayloadExchange::OnForcedReceiveFn`. Moves the
 * payload of a message whose receive buffer was forced to disk, which frees the forced,
 * possibly overbooked, memory. The move blocks until the payload is written. Records
 * the moved bytes in the `metadata-payload-exchange-moved-to-disk` statistic of `br`.
 *
 * The payload is returned unchanged if `br` has no disk resource or if no disk space
 * can be reserved. If the move throws, the payload is left intact.
 */
class MoveForcedReceiveToDisk {
  public:
    /**
     * @brief Construct a forced-receive function.
     *
     * @param reservation_context Opaque telemetry attribution token attached to the disk
     * reservations.
     */
    explicit MoveForcedReceiveToDisk(ReservationContext reservation_context = {});

    /**
     * @brief Move a forced payload to disk, if possible, see
     * `MetadataPayloadExchange::OnForcedReceiveFn`.
     *
     * @param br The buffer resource of the exchange.
     * @param buffer The received payload. Only consumed if it is moved to disk.
     * @return The on-disk payload if it was moved, otherwise @p buffer unchanged.
     */
    [[nodiscard]] std::unique_ptr<Buffer> operator()(
        BufferResource* br, std::unique_ptr<Buffer>&& buffer
    ) const;

  private:
    ReservationContext reservation_context_;
};

}  // namespace rapidsmpf::communicator
