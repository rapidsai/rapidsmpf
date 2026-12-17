/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <deque>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

#include <coro/coro.hpp>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/spill_manager.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>
#include <rapidsmpf/streaming/core/fanout.hpp>
#include <rapidsmpf/streaming/core/message.hpp>
#include <rapidsmpf/streaming/core/spillable_messages.hpp>

namespace rapidsmpf::streaming::actor {
namespace {

/**
 * @brief Asynchronously send a message to multiple output channels.
 *
 * @param ctx The context to use.
 * @param msg The message to broadcast. Each channel receives a deep copy of the original
 * message.
 * @param chs_out The set of output channels to which the message is sent.
 * @param reservation_context Opaque telemetry attribution token for message copies
 * and the messages sent to the output channels.
 */
Actor send_to_channels(
    Context& ctx,
    Message&& msg,
    std::vector<std::shared_ptr<Channel>>& chs_out,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(!chs_out.empty(), "output channels cannot be empty");

    auto async_copy_and_send =
        [](Context& ctx_,
           Message const& msg_,
           std::size_t msg_sz_,
           Channel& ch_,
           ReservationContext reservation_context_) -> coro::task<bool> {
        co_await ctx_.executor()->schedule();
        auto const& cd = msg_.content_description();
        auto const mem_types = preference_leq(cd.principal_memory_type(), MEMORY_TYPES);
        auto res = ctx_.br()->reserve_or_fail(msg_sz_, mem_types, reservation_context_);
        co_return co_await ch_.send(msg_.copy(res), reservation_context_);
    };

    // async copy & send tasks for all channels except the last one
    std::vector<coro::task<bool>> async_send_tasks;
    async_send_tasks.reserve(chs_out.size() - 1);
    std::size_t msg_sz = msg.copy_cost();
    for (std::size_t i = 0; i < chs_out.size() - 1; i++) {
        async_send_tasks.emplace_back(
            async_copy_and_send(ctx, msg, msg_sz, *chs_out[i], reservation_context)
        );
    }

    // note that the send tasks may return false if the channel is shut down. But we can
    // safely ignore this in bounded fanout.
    coro_results(co_await coro::when_all(std::move(async_send_tasks)));

    // move the message to the last channel to avoid extra copy
    co_await chs_out.back()->send(std::move(msg), reservation_context);
}

/**
 * @brief Broadcast messages from one input channel to multiple output channels.
 *
 * @note Bounded fanout requires all the output channels to consume messages before
 * the next message is sent/consumed from the input channel.
 *
 * @param ctx The context to use.
 * @param ch_in The input channel to receive messages from.
 * @param chs_out The output channels to send messages to.
 * @param reservation_context Opaque telemetry attribution token for message copies
 * and the messages sent to the output channels.
 * @return An actor representing the bounded fanout operation.
 */
Actor bounded_fanout(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Channel> ch_in,
    std::vector<std::shared_ptr<Channel>> chs_out,
    ReservationContext reservation_context
) {
    ShutdownAtExit c1{ch_in};
    ShutdownAtExit c2{chs_out};
    co_await ctx->executor()->schedule();
    while (true) {
        auto msg = co_await ch_in->receive();
        if (msg.empty()) {
            break;
        }

        // filter out shut down channels to avoid making unnecessary copies
        std::erase_if(chs_out, [](auto&& ch) { return ch->is_shutdown(); });
        if (chs_out.empty()) {
            // all channels are shut down, so we can break & shutdown the input channel
            break;
        }
        co_await send_to_channels(*ctx, std::move(msg), chs_out, reservation_context);
    }

    std::vector<Actor> drain_tasks;
    drain_tasks.reserve(chs_out.size());
    for (auto& ch : chs_out) {
        drain_tasks.emplace_back(ch->drain(ctx->executor()));
    }
    coro_results(co_await coro::when_all(std::move(drain_tasks)));
}

/**
 * @brief Unbounded fanout implementation.
 *
 * The implementation follows a pull-based model, where the send tasks request data from
 * the recv task. There is one recv task that receives messages from the input channel,
 * and there are N send tasks that send messages to the output channels.
 *
 * Shared state (protected by `mtx`):
 * - `staged`: a deque of staged messages, ordered by message ID. Each entry holds the ID
 *   of the message in `spillable_msgs`, and a `remaining` count of live output channels
 *   that have not yet finished sending that message. `remaining` is only modified under
 *   the lock, but it is atomic so that send tasks can read it without the lock.
 * - `n_active_channels`: the number of live output channels. New messages start with
 *   `remaining = n_active_channels`.
 *
 * Each send task keeps a local cursor, the ID of the last message it sent, and
 * repeatedly:
 * 1. Under the lock, takes all its unsent messages as a batch: pointers to their
 *    `staged` entries. Nothing is decremented. The entries stay valid until this channel
 *    finishes them, because only entries with `remaining == 0` are popped, and
 *    `std::deque` keeps references valid across `push_back` and `pop_front`.
 * 2. Without the lock, sends the batch. Just before sending each message, it loads
 *    `remaining`. If it is 1, every other live channel has finished with the message, so
 *    no one else will read it again: it is extracted from `spillable_msgs` and sent
 *    without a copy. Otherwise it is deep-copied.
 * 3. Under the lock, decrements `remaining` for every message in the batch. Because
 *    copying channels decrement (release) only after their copy has completed, loading
 *    (acquire) `remaining == 1` guarantees that extracting cannot race a concurrent copy,
 *    and `remaining` cannot change again until this channel decrements it. A stale load
 *    above 1 only costs a copy. If two channels copy the same message concurrently,
 *    neither moves it. Whichever channel brings `remaining` to 0 discards the original;
 *    if that channel moved it, the discard is a no-op. Fully consumed entries are popped
 * from the front of `staged` (zeros only ever form a prefix).
 *
 * Moving is best-effort: no send task ever waits on another channel's progress, because
 * that would couple output channels to each other's consumers.
 *
 * The recv task waits until some live channel has finished the newest staged message
 * (`staged.back().remaining < n_active_channels`), or nothing is staged, and then pulls
 * the next message from the input channel.
 *
 * When a send task exits (normally, on a failed send, or on an exception), it decrements
 * `remaining` for every message it has not finished and decrements `n_active_channels`.
 * When no channels are live, the recv task stops.
 */
struct UnboundedFanout {
    using MessageId = SpillableMessages::MessageId;

    /// @brief A message staged for the output channels.
    struct StagedMessage {
        StagedMessage(MessageId id, std::size_t remaining)
            : id{id}, remaining{remaining} {}

        /// @brief ID of the message in `spillable_msgs`.
        MessageId id;
        /// @brief Number of live channels that have not yet finished this message.
        /// Modified only under `mtx`; may be read without it.
        std::atomic<std::size_t> remaining;

        /**
         * @brief Whether the calling channel is the only one that still needs this
         * message, and may therefore extract and move it instead of copying it.
         *
         * Must be called only by a channel that has not finished this message. Safe
         * without `mtx`: every other live channel has finished the message (copying
         * channels decrement only after their copy completed, and the acquire load
         * synchronizes with their release decrement), and `remaining` cannot change
         * again until the calling channel finishes the message. A stale value above 1
         * only costs a copy.
         *
         * @return True if the message can be moved.
         */
        [[nodiscard]] bool is_last_consumer() const noexcept {
            return remaining.load(std::memory_order_acquire) == 1;
        }
    };

    /**
     * @brief Constructor.
     *
     * Creates a dedicated spillable-messages container that spills the most recently
     * received messages first (LIFO), and registers a spill function for it with the
     * buffer resource's spill manager.
     *
     * @param buf_res The buffer resource to register the spill function with.
     * @param num_channels The number of output channels.
     */
    UnboundedFanout(std::shared_ptr<BufferResource> buf_res, std::size_t num_channels)
        : n_active_channels{num_channels},
          br{std::move(buf_res)},
          spillable_msgs{SpillableMessages::SpillOrder::LATEST_FIRST} {
        spill_function_id = br->spill_manager().add_spill_function(
            [this](
                std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
            ) -> std::size_t {
                return spillable_msgs.try_spill(br.get(), amount, mem_type, recorder);
            },
            // Priority 0 (higher than the Context's -1), so staged fanout messages are
            // spilled before channel messages. They wait for the slowest consumer and are
            // typically the coldest data.
            0
        );
    }

    /**
     * @brief Destructor. Removes the spill function.
     */
    ~UnboundedFanout() noexcept {
        br->spill_manager().remove_spill_function(spill_function_id);
    }

    UnboundedFanout(UnboundedFanout const&) = delete;
    UnboundedFanout& operator=(UnboundedFanout const&) = delete;
    UnboundedFanout(UnboundedFanout&&) = delete;
    UnboundedFanout& operator=(UnboundedFanout&&) = delete;

    /**
     * @brief Whether a channel has sent every staged message. Requires `mtx`.
     *
     * @param last_sent ID of the last message the channel sent, if any.
     */
    [[nodiscard]] bool caught_up(std::optional<MessageId> last_sent) const {
        return staged.empty()
               || (last_sent.has_value() && staged.back().id <= *last_sent);
    }

    /**
     * @brief Iterator to the first staged message a channel has not sent. Requires `mtx`.
     *
     * @param last_sent ID of the last message the channel sent, if any.
     */
    [[nodiscard]] auto first_unsent(std::optional<MessageId> last_sent) {
        if (!last_sent.has_value()) {
            return staged.begin();
        }
        return std::ranges::upper_bound(staged, *last_sent, {}, &StagedMessage::id);
    }

    /**
     * @brief Mark a staged message as finished by one channel. Requires `mtx`.
     *
     * If this was the last channel needing the message, the message is discarded. That
     * is a no-op if the channel moved it: `discard()` ignores IDs that no longer exist.
     *
     * @param entry The staged message.
     */
    void finish_message(StagedMessage& entry) {
        auto const prev = entry.remaining.fetch_sub(1, std::memory_order_release);
        RAPIDSMPF_EXPECTS(
            prev > 0, "staged message finished too often", std::logic_error
        );
        if (prev == 1) {
            spillable_msgs.discard(entry.id);
        }
    }

    /**
     * @brief Pop fully consumed messages from the front of `staged`. Requires `mtx`.
     */
    void pop_finished() {
        while (!staged.empty()
               && staged.front().remaining.load(std::memory_order_relaxed) == 0)
        {
            staged.pop_front();
        }
    }

    /**
     * @brief Mark every message of a fully sent batch as finished. Requires `mtx`.
     *
     * The batch's entries cannot have been popped: this channel has not finished them.
     *
     * @param batch The batch.
     */
    void commit_batch(std::span<StagedMessage* const> batch) {
        for (auto* entry : batch) {
            finish_message(*entry);
        }
        pop_finished();
    }

    /**
     * @brief Remove a channel: finish every message it has not finished. Requires `mtx`.
     *
     * This includes the channel's in-flight batch, possibly partially sent.
     *
     * @param last_sent ID of the last message the channel committed, if any.
     */
    void release_channel(std::optional<MessageId> last_sent) {
        for (auto it = first_unsent(last_sent); it != staged.end(); ++it) {
            finish_message(*it);
        }
        pop_finished();
        --n_active_channels;
    }

    /**
     * @brief RAII helper that removes a send task's channel exactly once, and notifies
     * the recv task to re-check whether it should pull more data or stop.
     */
    struct ReleaseChannelAtExit {
        UnboundedFanout* fanout;
        std::optional<MessageId> const& last_sent;
        bool released{false};

        ~ReleaseChannelAtExit() {
            coro::sync_wait(release());
        }

        Actor release() {
            if (released) {
                co_return;
            }
            released = true;
            {
                auto lock = co_await fanout->mtx.scoped_lock();
                fanout->release_channel(last_sent);
            }
            co_await fanout->request_data.notify_one();
        }
    };

    /**
     * @brief Send staged messages to an output channel.
     *
     * @param ctx The context to use.
     * @param ch_out The output channel to send messages to.
     * @param reservation_context Opaque telemetry attribution token for message copies
     * and the messages sent to the output channels.
     * @return A coroutine representing the task.
     */
    Actor send_task(
        Context& ctx,
        std::shared_ptr<Channel> ch_out,
        ReservationContext reservation_context
    ) {
        ShutdownAtExit ch_shutdown{ch_out};
        // ID of the last message this channel committed. Empty until the first commit.
        std::optional<MessageId> last_sent;
        // Entries of the in-flight batch. `staged` is not contiguous and its iterators
        // are invalidated by the recv task's push_back, so the batch holds pointers,
        // which stay valid until this channel finishes the messages.
        std::vector<StagedMessage*> batch;
        ReleaseChannelAtExit release{.fanout = this, .last_sent = last_sent};
        co_await ctx.executor()->schedule();

        while (true) {
            {
                auto lock = co_await mtx.scoped_lock();
                co_await data_ready.wait(lock, [&] {
                    return no_more_input || !caught_up(last_sent);
                });
                if (caught_up(last_sent)) {
                    // no more messages will be received, and all messages have been sent
                    break;
                }
                // Take all unsent messages. Nothing is decremented here, so the entries
                // stay valid until commit_batch() or release_channel().
                for (auto it = first_unsent(last_sent); it != staged.end(); ++it) {
                    batch.push_back(&*it);
                }
            }

            for (auto* entry : batch) {
                Message msg;
                if (entry->is_last_consumer()) {
                    msg = spillable_msgs.extract(entry->id);
                } else {
                    auto const cd = spillable_msgs.get_content_description(entry->id);
                    // Reserve memory for the output using the input message's memory
                    // type, or a lower-priority type if needed.
                    auto const mem_types =
                        preference_leq(cd.principal_memory_type(), MEMORY_TYPES);
                    auto res = ctx.br()->reserve_or_fail(
                        cd.content_size(), mem_types, reservation_context
                    );
                    msg = spillable_msgs.copy(entry->id, res);
                }
                if (!co_await ch_out->send(std::move(msg), reservation_context)) {
                    // Failed to send message. Could be that the channel is shut down.
                    // Release this channel so the remaining messages are not held for it.
                    co_await release.release();
                    co_return;
                }
            }

            bool request_more = false;
            {
                auto lock = co_await mtx.scoped_lock();
                // Read the ID first: commit_batch() may pop the batch's entries.
                last_sent = batch.back()->id;
                commit_batch(batch);
                batch.clear();
                request_more = !no_more_input && caught_up(last_sent);
            }
            if (request_more) {
                co_await request_data.notify_one();
            }
        }
        co_await release.release();
        co_await ch_out->drain(ctx.executor());
    }

    /**
     * @brief RAII helper class to set no_more_input to true and notify all send tasks to
     * wind down when the unbounded fanout state goes out of scope.
     */
    struct SetInputDoneAtExit {
        UnboundedFanout* fanout;

        ~SetInputDoneAtExit() {
            coro::sync_wait(set_input_done());
        }

        // forcibly set no_more_input to true and notify all send tasks to wind down
        Actor set_input_done() {
            {
                auto lock = co_await fanout->mtx.scoped_lock();
                fanout->no_more_input = true;
            }
            co_await fanout->data_ready.notify_all();
        }
    };

    /**
     * @brief Wait until a send task needs more data, or all send tasks have exited.
     *
     * @return Whether any output channel is still live.
     */
    auto wait_for_data_request() -> coro::task<bool> {
        auto lock = co_await mtx.scoped_lock();
        co_await request_data.wait(lock, [&] {
            // Some live channel has finished the newest staged message when its
            // remaining count is below the number of live channels.
            return n_active_channels == 0 || staged.empty()
                   || staged.back().remaining.load(std::memory_order_relaxed)
                          < n_active_channels;
        });
        co_return n_active_channels > 0;
    }

    /**
     * @brief Receive input messages, stage them, and notify send tasks.
     *
     * @param ctx The context to use.
     * @param ch_in The input channel to receive messages from.
     * @param reservation_context Opaque telemetry attribution token for staged messages.
     * @return A coroutine representing the task.
     */
    Actor recv_task(
        Context& ctx,
        std::shared_ptr<Channel> ch_in,
        ReservationContext reservation_context
    ) {
        ShutdownAtExit ch_in_shutdown{ch_in};
        SetInputDoneAtExit set_input_done{.fanout = this};
        co_await ctx.executor()->schedule();

        // no_more_input is only set by this task, so reading without lock is safe here
        while (!no_more_input) {
            if (!co_await wait_for_data_request()) {
                // all output channels are gone
                break;
            }

            auto msg = co_await ch_in->receive();

            {
                auto lock = co_await mtx.scoped_lock();
                if (msg.empty()) {
                    no_more_input = true;
                } else if (n_active_channels > 0) {
                    // To make staged input messages spillable, we insert them into this
                    // fanout's LIFO spillable_messages_ container while they are in
                    // transit.
                    auto const id =
                        spillable_msgs.insert(std::move(msg), reservation_context);
                    RAPIDSMPF_EXPECTS(
                        staged.empty() || id > staged.back().id,
                        "staged message IDs must be increasing",
                        std::logic_error
                    );
                    staged.emplace_back(id, n_active_channels);
                }
                // else: all output channels are gone; drop the message.
            }

            // notify send_tasks to copy & send messages
            co_await data_ready.notify_all();
        }

        co_await ch_in->drain(ctx.executor());
    }

    coro::mutex mtx;

    /// @brief recv task notifies send tasks to copy & send messages
    coro::condition_variable data_ready;

    /// @brief send tasks notify recv task to pull more data from the input channel
    coro::condition_variable request_data;

    /// @brief set to true when the input channel is fully consumed
    bool no_more_input{false};

    /// @brief Staged messages, ordered by ID. Fully consumed entries are popped from the
    /// front.
    std::deque<StagedMessage> staged;

    /// @brief Number of output channels whose send task has not exited.
    std::size_t n_active_channels;

    std::shared_ptr<BufferResource> br;
    /// @brief Staged messages, spilled latest-first.
    SpillableMessages spillable_msgs{SpillableMessages::SpillOrder::LATEST_FIRST};
    SpillManager::SpillFunctionID spill_function_id{};
};

/**
 * @brief Broadcast messages from one input channel to multiple output channels.
 *
 * In contrast to `bounded_fanout`, an unbounded fanout supports arbitrary
 * consumption orders of the output channels.
 *
 * @param ctx The context to use.
 * @param ch_in The input channel to receive messages from.
 * @param chs_out The output channels to send messages to.
 * @param reservation_context Opaque telemetry attribution token for message copies
 * and the messages sent to the output channels.
 * @return An actor representing the unbounded fanout operation.
 */
Actor unbounded_fanout(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Channel> ch_in,
    std::vector<std::shared_ptr<Channel>> chs_out,
    ReservationContext reservation_context
) {
    auto& executor = *ctx->executor();

    ShutdownAtExit ch_in_shutdown{ch_in};
    ShutdownAtExit chs_out_shutdown{chs_out};
    co_await executor.schedule();
    UnboundedFanout fanout(ctx->br(), chs_out.size());

    std::vector<Actor> tasks;
    tasks.reserve(chs_out.size() + 1);

    for (auto& ch_out : chs_out) {
        tasks.emplace_back(executor.schedule(
            fanout.send_task(*ctx, std::move(ch_out), reservation_context)
        ));
    }
    tasks.emplace_back(
        executor.schedule(fanout.recv_task(*ctx, std::move(ch_in), reservation_context))
    );

    coro_results(co_await coro::when_all(std::move(tasks)));
}

}  // namespace

Actor fanout(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Channel> ch_in,
    std::vector<std::shared_ptr<Channel>> chs_out,
    FanoutPolicy policy,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        chs_out.size() > 1,
        "fanout requires at least 2 output channels",
        std::invalid_argument
    );

    switch (policy) {
    case FanoutPolicy::BOUNDED:
        return bounded_fanout(
            std::move(ctx), std::move(ch_in), std::move(chs_out), reservation_context
        );
    case FanoutPolicy::UNBOUNDED:
        return unbounded_fanout(
            std::move(ctx), std::move(ch_in), std::move(chs_out), reservation_context
        );
    default:
        RAPIDSMPF_FAIL("Unknown broadcast policy", std::invalid_argument);
    }
}

}  // namespace rapidsmpf::streaming::actor
