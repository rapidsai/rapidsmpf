/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/streaming/chunks/packed_data.hpp>
#include <rapidsmpf/streaming/coll/allgather.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>

namespace rapidsmpf::streaming {

AllGather::AllGather(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    ReservationContext reservation_context
)
    : ctx_{std::move(ctx)},
      gatherer_{coll::AllGather(
          std::move(comm),
          op_id,
          ctx_->br().get(),
          [this]() {
              // Schedule waiters to resume on the executor.
              // This doesn't resume the frame immediately so we don't have to track
              // completion of this callback with a task_group.
              event_.set(ctx_->executor()->get());
          },
          reservation_context
      )} {}

AllGather::~AllGather() noexcept {
    RAPIDSMPF_EXPECTS_FATAL(
        event_.is_set(),
        "~AllGather: allgather not complete. Call insert_finished() and await wait() "
        "or extract_all() before destruction, or await aclose() in Python."
    );
}

[[nodiscard]] std::shared_ptr<Context> const& AllGather::ctx() const noexcept {
    return ctx_;
}

[[nodiscard]] std::shared_ptr<Communicator> const& AllGather::comm() const noexcept {
    return gatherer_.comm();
}

void AllGather::insert(std::uint64_t sequence_number, PackedData&& packed_data) {
    gatherer_.insert(sequence_number, std::move(packed_data));
}

void AllGather::insert_finished() {
    gatherer_.insert_finished();
}

bool AllGather::is_complete() const noexcept {
    return event_.is_set();
}

coro::task<void> AllGather::wait() {
    co_await event_;
    // The event is also set when the allgather fails; the underlying `wait()` then
    // returns immediately, rethrowing the error.
    gatherer_.wait();
}

coro::task<std::vector<PackedData>> AllGather::extract_all(AllGather::Ordered ordered) {
    // Wait until we're notified that everything is done.
    co_await event_;
    // And now this will not block.
    co_return gatherer_.wait_and_extract(ordered);
}

namespace actor {
Actor allgather(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    std::shared_ptr<Channel> ch_in,
    std::shared_ptr<Channel> ch_out,
    OpID op_id,
    AllGather::Ordered ordered,
    ReservationContext reservation_context
) {
    ShutdownAtExit c{ch_in, ch_out};
    co_await ctx->executor()->schedule();
    auto gatherer = AllGather(ctx, std::move(comm), op_id, reservation_context);
    while (true) {
        auto msg = co_await ch_in->receive();
        if (msg.empty()) {
            break;
        }
        gatherer.insert(msg.sequence_number(), msg.release<PackedData>());
    }
    gatherer.insert_finished();
    auto data = co_await gatherer.extract_all(ordered);
    std::uint64_t sequence{0};
    for (auto&& chunk : data) {
        co_await ch_out->send(
            to_message(sequence++, std::make_unique<PackedData>(std::move(chunk))),
            reservation_context
        );
    }
    co_await ch_out->drain(ctx->executor());
}
}  // namespace actor
}  // namespace rapidsmpf::streaming
