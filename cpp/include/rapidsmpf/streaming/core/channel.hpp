/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include <coro/coro.hpp>
#include <coro/queue.hpp>
#include <coro/semaphore.hpp>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/coro_executor.hpp>
#include <rapidsmpf/streaming/core/message.hpp>
#include <rapidsmpf/streaming/core/spillable_messages.hpp>

namespace rapidsmpf::streaming {

class Context;

/**
 * @brief An awaitable semaphore to manage acquisition and release of finite resources.
 */
using Semaphore = coro::semaphore<std::numeric_limits<std::ptrdiff_t>::max()>;

/**
 * @brief A coroutine-based channel for sending and receiving messages asynchronously.
 *
 * The constructor is private, use the factory method `Context::create_channel()` to
 * create a new channel.
 *
 * In addition to sending messages through a channel, channel producers can communicate
 * metadata to consumers through a metadata side-channel.
 *
 * Messages from a single sender are received in the order they were sent, each at
 * most once.
 *
 * @note Every channel must eventually be drained (`drain`) or shut down (`shutdown`).
 * Until then, a `receive` on an empty channel waits indefinitely (it never returns an
 * empty message). `drain` delivers every message whose `send` returned `true`. After
 * `shutdown`, messages sent but not yet received are never delivered and are discarded
 * no later than when the channel is destroyed.
 *
 * @note The `Channel` is bounded for the purposes of sending messages (via `send`), but
 * the side-channel is unbounded for the purposes of sending metadata (via
 * `send_metadata`). There is no implied ordering between metadata messages and ordinary
 * messages (they travel over separate paths and do not interfere).
 *
 * @note The metadata side-channel should be drained (or shutdown) like the `Channel`
 * itself. For convenience, `drain` and `shutdown` ensure that both channel and metadata
 * channel are shut down appropriately. One can also drain or shutdown the side-channel
 * independently (`drain_metadata` and `shutdown_metadata`).
 */
class Channel {
    friend Context;

  public:
    /**
     * @brief A snapshot of metrics recorded on a channel.
     *
     * @note Byte counts for message volume rely on the message having an accurate content
     * description.
     */
    struct MetricsSnapshot {
        std::array<std::uint64_t, MEMORY_TYPES.size()>
            send_bytes{};  ///< Number of bytes sent, stratified by memory type.
        std::array<std::uint64_t, MEMORY_TYPES.size()>
            recv_bytes{};  ///< Number of bytes received, stratified by memory type.
        std::uint32_t message_count{};  ///< Number of messages pushed into the channel.
        std::uint32_t
            spillable_count{};  ///< Number of spillable messages pushed into the channel.
    };

    /**
     * @brief Asynchronously send a message into the channel.
     *
     * Suspends if the channel is full.
     *
     * @param msg The msg to send.
     * @param reservation_context Telemetry attribution of the msg while it is held in
     * the channel. It is passed to the reservations made to spill the msg and reported
     * as the owner of its spills. When unattributed, the default context of the
     * channel's `SpillableMessages` is used.
     * @return A coroutine that evaluates to true if the msg was put into the channel, or
     * false if the channel is shut down or draining. On false, the caller should stop
     * sending. A msg whose send evaluates to false may still be received, if the channel
     * was shut down or drained while the send completed.
     *
     * @throws std::logic_error If the message is empty.
     */
    [[nodiscard]] coro::task<bool> send(
        Message msg, ReservationContext reservation_context = {}
    );

    /**
     * @brief Asynchronously receive a message from the channel.
     *
     * Suspends if the channel is empty.
     *
     * @return A coroutine that evaluates to the message, which will be empty if the
     * channel is shut down.
     *
     * @throws std::logic_error If the received message is empty.
     */
    [[nodiscard]] coro::task<Message> receive();

    /**
     * @brief Asynchronously send a metadata message into the channel.
     *
     * @note Sending metadata is always possible, even if the other end of the channel
     * never consumes the metadata.
     *
     * @note A typical usage of metadata will have the consumer reading metadata _before_
     * reading messages from the channel. Hence, the producer should send metadata (or
     * shutdown the side-channel via `shutdown_metadata`) before proceeding to send
     * messages.
     *
     * @param msg The metadata message to send.
     * @return A coroutine that evaluates to true if the msg was put into the metadata
     * channel, or false if the metadata channel is shut down or draining, in which case
     * the msg was not put into it.
     *
     * @throws std::logic_error If the message is empty.
     */
    [[nodiscard]] coro::task<bool> send_metadata(Message msg);

    /**
     * @brief Asynchronously receive a metadata message from the channel.
     *
     * Suspends if no metadata is available.
     *
     * @return A coroutine that evaluates to the message, which will be empty if the
     * metadata queue is shut down.
     */
    [[nodiscard]] coro::task<Message> receive_metadata();

    /**
     * @brief Drains all pending metadata messages from the channel and shuts down the
     * metadata channel.
     *
     * This is intended to ensure all remaining metadata messages are processed.
     *
     * @warning If the consumer has no intention of reading metadata messages it _must_
     * call `shutdown_metadata`  (directly, or indirectly via `shutdown`) otherwise when
     * the producer `drain`s the output metadata channel it will block forever.
     *
     * @param executor The thread pool used to process remaining messages.
     * @return A coroutine representing the completion of the metadata shutdown drain.
     */
    [[nodiscard]] Actor drain_metadata(std::shared_ptr<CoroThreadPoolExecutor> executor);

    /**
     * @brief Drains all pending messages from the channel and shuts it down.
     *
     * This is intended to ensure all remaining messages are processed.
     *
     * @warning If the consumer has no intention of reading metadata messages it _must_
     * call `shutdown_metadata` (directly, or indirectly via `shutdown`) otherwise when
     * the producer `drain`s the output metadata channel it will block forever.
     *
     * @param executor The thread pool used to process remaining messages.
     * @return A coroutine representing the completion of the shutdown drain.
     */
    [[nodiscard]] Actor drain(std::shared_ptr<CoroThreadPoolExecutor> executor);

    /**
     * @brief Immediately shuts down the channel.
     *
     * Pending and future sends (including metadata messages) evaluate to false, and
     * pending and future receives return an empty message. A pending `send` that
     * evaluates to false may still have delivered its message, see `send`. Messages sent
     * but not yet received are never delivered and are discarded no later than when the
     * channel is destroyed.
     *
     * @return A coroutine representing the completion of the shutdown.
     */
    [[nodiscard]] Actor shutdown();

    /**
     * @brief Immediately shuts down the metadata channel.
     *
     * Pending and future metadata sends evaluate to false, and pending and future
     * metadata receives return an empty message.
     *
     * @note If the producer has no metadata to provide, it should `shutdown_metadata`
     * before anything else.
     *
     * @return A coroutine representing the completion of the shutdown.
     */
    [[nodiscard]] Actor shutdown_metadata();

    /**
     * @brief Check whether the channel is empty.
     *
     * @return True if there are no messages in the buffer.
     */
    [[nodiscard]] bool empty() const noexcept;

    /**
     * @brief Check whether the channel is shut down.
     *
     * @return True if the channel is shut down.
     */
    [[nodiscard]] bool is_shutdown() const noexcept;

    /**
     * @brief A snapshot of metrics for this channel.
     *
     * @return A point in time snapshot of the metrics in the channel.
     */
    [[nodiscard]] MetricsSnapshot metrics() const noexcept;

  private:
    class Metrics {
        std::array<std::atomic<std::uint64_t>, MEMORY_TYPES.size()>
            send_bytes{};  ///< Number of bytes sent, stratified by memory type
        std::array<std::atomic<std::uint64_t>, MEMORY_TYPES.size()>
            recv_bytes{};  ///< Number of bytes received, stratified by memory type.
        std::atomic<std::uint32_t>
            message_count{};  ///< Number of messages pushed into the channel.
        std::atomic<std::uint32_t>
            spillable_count{};  ///< Number of spillable messages pushed into the channel.
      public:
        /// @brief Record the send of a message.
        void record_send(Message const& msg) noexcept;
        /// @brief Record the receive of a message.
        void record_receive(Message const& msg) noexcept;
        /// @brief @return A point-in-time snapshot of the metrics state.
        [[nodiscard]] MetricsSnapshot snapshot() const noexcept;
    };

    Channel(std::shared_ptr<SpillableMessages> spillable_messages)
        : sm_{std::move(spillable_messages)} {}

    /**
     * @brief The ID of a message in `SpillableMessages`, owned by this handle.
     *
     * Destroying a handle that still owns its message extracts and destroys the
     * message. Moving a handle moves the ownership.
     */
    class OwnedId {
      public:
        /**
         * @brief Take ownership of the message with ID `id` in `sm`.
         *
         * @param sm The messages container, which must outlive the handle.
         * @param id The message ID.
         */
        OwnedId(SpillableMessages* sm, SpillableMessages::MessageId id) noexcept
            : sm_{sm}, id_{id} {}

        ~OwnedId() noexcept;
        OwnedId(OwnedId&& other) noexcept;
        OwnedId& operator=(OwnedId&& other) noexcept;
        OwnedId(OwnedId const&) = delete;
        OwnedId& operator=(OwnedId const&) = delete;

        /**
         * @brief Extract the message and give up ownership.
         *
         * @return The message.
         */
        [[nodiscard]] Message release();

      private:
        /// @brief Extract and destroy the message, if the handle owns one.
        void reset() noexcept;

        SpillableMessages* sm_;
        SpillableMessages::MessageId id_;
    };

    /// Declared before `rb_`, so it outlives the handles in `rb_`.
    std::shared_ptr<SpillableMessages> sm_;
    coro::ring_buffer<OwnedId, 1> rb_;
    coro::queue<Message> metadata_;
    Metrics metrics_{};
};

/**
 * @brief An adaptor to throttle access to a channel.
 *
 * This adds a semaphore-based throttle to a channel to cap the number of suspended
 * coroutines that can be waiting to send into it. It is useful when writing producer
 * actors that otherwise do not depend on an input channel.
 */
class ThrottlingAdaptor {
  private:
    ///< @brief Ticket with permission to send into the channel.
    class Ticket {
      public:
        Ticket& operator=(Ticket const&) = delete;
        Ticket(Ticket const&) = delete;
        Ticket& operator=(Ticket&&) = default;
        Ticket(Ticket&&) = default;
        ~Ticket() = default;

        /**
         * @brief Asynchronously send a message into the channel.
         *
         * Suspends if the channel is full.
         *
         * @throws std::logic_error If attempting to send more than once with the same
         * ticket.
         *
         * @param msg The msg to send.
         * @param reservation_context Telemetry attribution of the msg while it is held
         * in the channel, see `Channel::send`.
         *
         * @return A coroutine that evaluates to a pair of the result of `Channel::send`
         * and a release task to be awaited on.
         *
         * @note It is permissible to release a receipt after the channel is shut down,
         * but any waiters will wake in a failed state.
         *
         * @note To avoid immediately transferring control in this executing thread to any
         * waiting tasks, one should `yield` in the executor before awaiting the release
         * task.
         *
         * Here is a typical pattern:
         * @code{.cpp}
         * auto ticket = co_await channel.acquire();
         * auto msg = do_expensive_work();
         * auto [_, receipt] = co_await ticket.send(msg);
         * co_await executor->yield();
         * co_await receipt;
         * @endcode
         *
         * The reason for the `yield` is that when releasing the semaphore, libcoro
         * transfers control directly from the thread executing a `release` to any
         * suspended `acquire` call and keeps executing. Suppose we have `N` threads
         * suspended at `acquire`. If a thread makes it to `release` we typically don't
         * want it to pick up the next suspended acquire task, we want it to park and let
         * someone else pick up a task. By yielding before `release` we introduce a point
         * where we can swap the thread out for another one by moving this coroutine to
         * the back of the queue.
         */
        [[nodiscard]] coro::task<std::pair<bool, coro::task<void>>> send(
            Message msg, ReservationContext reservation_context = {}
        ) {
            RAPIDSMPF_EXPECTS(ch_, "Ticket has already been used", std::logic_error);
            auto sent = co_await ch_->send(std::move(msg), reservation_context);
            ch_ = nullptr;
            if (sent) {
                co_return {sent, semaphore_->release()};
            } else {
                // If the channel is closed we want to wake any waiters so shutdown the
                // semaphore.
                co_await semaphore_->shutdown();
                co_return {sent, []() -> coro::task<void> { co_return; }()};
            }
        }

        /**
         * @brief Create a ticket permitting a send into a channel.
         *
         * @param channel The channel to send into.
         * @param semaphore Semaphore to release after send is complete.
         */
        Ticket(Channel* channel, Semaphore* semaphore)
            : ch_{channel}, semaphore_{semaphore} {};

      private:
        Channel* ch_;
        Semaphore* semaphore_;
    };

  public:
    /**
     * @brief Create an adaptor that throttles sends into a channel.
     *
     * @param channel Channel to throttle.
     * @param max_tickets Maximum number of simultaneous tickets for sending into the
     * channel.
     *
     * This adaptor is typically used for producer tasks that have no dependencies but
     * where we nonetheless want to introduce a suspension point before sending into an
     * output channel. Such a task can accept the output channel and wrap it in a
     * `ThrottlingAdaptor`. Consumers of the adapted channel must first acquire a ticket
     * to send before they can send. At most `max_tickets` consumers can pass the acquire
     * suspension point at once.
     *
     * Example usage:
     * @code{.cpp}
     * auto ch = ctx->create_channel();
     * auto throttled = ThrottlingAdaptor(ch, 4);
     * auto make_task = [&]() {
     *     auto ticket = co_await throttled.acquire();
     *     auto data = do_expensive_work();
     *     auto [_, receipt] = co_await ticket.send(data);
     *     // Not for correctness, but to allow other threads to pick up awaiters at
     *     // acquire
     *     co_await executor->yield();
     *     co_await receipt;
     * };
     * std::vector<coro::task<void>> tasks;
     * for ( ... ) {
     *     tasks.push_back(make_task());
     * }
     * co_await coro::when_all(std::move(tasks));
     * @endcode
     */
    explicit ThrottlingAdaptor(
        std::shared_ptr<Channel> channel, std::ptrdiff_t max_tickets
    )
        : ch_{std::move(channel)}, semaphore_(max_tickets) {
        RAPIDSMPF_EXPECTS(
            max_tickets > 0, "ThrottlingAdaptor must have at least one ticket"
        );
    }

    /**
     * @brief Obtain a ticket to send a message.
     *
     * Suspends if all tickets are currently handed out.
     *
     * @throws std::runtime_error If the semaphore is shut down.
     *
     * @return A coroutine producing a new `Ticket` that grants permission to send a
     * message.
     */
    [[nodiscard]] coro::task<Ticket> acquire() {
        auto result = co_await semaphore_.acquire();
        RAPIDSMPF_EXPECTS(
            result == coro::semaphore_acquire_result::acquired,
            "Semaphore was shutdown",
            std::runtime_error
        );
        co_return {ch_.get(), &semaphore_};
    }

  private:
    std::shared_ptr<Channel> ch_;
    Semaphore semaphore_;
};

/**
 * @brief Helper RAII class to shut down channels when they go out of scope.
 *
 * When this object is destroyed, it invokes `shutdown()` on all provided channels
 * in the order they were provided. After shutdown, any pending or future send/receive
 * operations on those channels will fail or yield `nullopt`.
 *
 * This is useful inside coroutine bodies to guarantee channels are shut down if an
 * unhandled exception escapes the coroutine. Relying on a channel's own destructor
 * is insufficient when the channel is shared (e.g., via `std::shared_ptr`), because
 * other owners keep it alive.
 */
class ShutdownAtExit {
  public:
    /**
     * @brief Construct from a vector of channel handles.
     *
     * The order of elements determines the shutdown order invoked by the destructor.
     *
     * @param channels Vector of shared channel handles to be shut down on destruction.
     *
     * @throws std::invalid_argument If any channel in the vector is `nullptr`.
     */
    explicit ShutdownAtExit(std::vector<std::shared_ptr<Channel>> channels)
        : channels_{std::move(channels)} {
        for (auto& ch : channels_) {
            RAPIDSMPF_EXPECTS(ch, "channel cannot be null", std::invalid_argument);
        }
    }

    /**
     * @brief Variadic convenience constructor.
     *
     * Enables `ShutdownAtExit{ch1, ch2, ...}` without explicitly creating a vector.
     * Each argument must be convertible to `std::shared_ptr<Channel>`. The order of
     * the arguments determines the shutdown order in the destructor.
     *
     * @tparam T Parameter pack of types convertible to `std::shared_ptr<Channel>`.
     * @param channels One or more channel handles.
     *
     * @throws std::invalid_argument If any of the provided channel pointers is `nullptr`.
     */
    template <class... T>
    explicit ShutdownAtExit(T&&... channels)
        requires(std::convertible_to<T, std::shared_ptr<Channel>> && ...)
        : ShutdownAtExit(
              std::vector<std::shared_ptr<Channel>>{std::forward<T>(channels)...}
          ) {}

    // Non-copyable, non-movable.
    ShutdownAtExit(ShutdownAtExit const&) = delete;
    ShutdownAtExit& operator=(ShutdownAtExit const&) = delete;
    ShutdownAtExit(ShutdownAtExit&&) = delete;
    ShutdownAtExit& operator=(ShutdownAtExit&&) = delete;

    /**
     * @brief Destructor that synchronously shuts down all channels.
     *
     * Calls `shutdown()` on each channel in the same order they were passed.
     */
    ~ShutdownAtExit() noexcept {
        for (auto& ch : channels_) {
            coro::sync_wait(ch->shutdown());
        }
    }

  private:
    std::vector<std::shared_ptr<Channel>> channels_;
};

}  // namespace rapidsmpf::streaming
