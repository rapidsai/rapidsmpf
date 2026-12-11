/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <functional>
#include <memory>
#include <ranges>
#include <utility>

#include <rapidsmpf/cuda_event.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/streaming/chunks/partition.hpp>
#include <rapidsmpf/streaming/coll/shuffler.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::streaming {

ShufflerAsync::ShufflerAsync(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    shuffler::PartID total_num_partitions,
    shuffler::Shuffler::PartitionOwner partition_owner,
    ReservationContext reservation_context
)
    : ctx_(std::move(ctx)),
      reservation_context_(reservation_context),
      shuffler_(
          std::move(comm),
          op_id,
          total_num_partitions,
          ctx_->br().get(),
          [this]() {
              // Schedule waiters to resume on the executor.
              // This doesn't resume the frame immediately so we don't have to track
              // completion of this callback with a task_group.
              event_.set(ctx_->executor()->get());
          },
          std::move(partition_owner),
          reservation_context
      ) {}

ShufflerAsync::~ShufflerAsync() noexcept {
    RAPIDSMPF_EXPECTS_FATAL(
        event_.is_set(),
        "~ShufflerAsync: shuffle not complete. Call insert_finished() and await wait() "
        "before destruction, or await aclose() in Python."
    );
}

std::span<shuffler::PartID const> ShufflerAsync::local_partitions() const {
    return shuffler_.local_partitions();
}

void ShufflerAsync::insert(std::unordered_map<shuffler::PartID, PackedData>&& chunks) {
    shuffler_.insert(std::move(chunks));
}

coro::task<void> ShufflerAsync::insert_async(
    std::unordered_map<shuffler::PartID, PackedData> chunks
) {
    auto const& comm = shuffler_.comm();
    // Split off the chunks that must be copied into a sendable memory type first: data
    // for another rank that isn't in one of its sendable types, in practice data on
    // disk. The rest is inserted right away, so it is sent while the copies wait.
    std::unordered_map<shuffler::PartID, PackedData> to_copy;
    for (auto it = chunks.begin(); it != chunks.end();) {
        auto const& [pid, packed_data] = *it;
        if (!packed_data.empty() && packed_data.data != nullptr) {
            auto const dst =
                shuffler_.partition_owner(comm, pid, shuffler_.total_num_partitions);
            if (dst != comm->rank()
                && !contains(
                    shuffler_.exchange().sendable_memory_types(dst),
                    packed_data.data->mem_type()
                ))
            {
                to_copy.insert(chunks.extract(it++));
                continue;
            }
        }
        ++it;
    }
    if (!chunks.empty()) {
        shuffler_.insert(std::move(chunks));
    }

    auto const& br = ctx_->br();
    for (auto it = to_copy.begin(); it != to_copy.end();) {
        auto& [pid, packed_data] = *it;
        auto const accepted = shuffler_.exchange().sendable_memory_types(
            shuffler_.partition_owner(comm, pid, shuffler_.total_num_partitions)
        );
        auto const size = packed_data.data->size;
        // Try every sendable type without waiting, in the order
        // `BufferResource::ensure_memory_type()` uses.
        auto res =
            br->try_reserve(size, accepted | std::views::reverse, reservation_context_);
        if (!res.has_value()) {
            // None has room: wait for the one with the least overbooking (a heuristic,
            // the snapshot may be stale). HOST is always sendable and reservable.
            auto const available = br->memory_available_for_reservation();
            auto candidates =
                accepted | std::views::reverse
                | std::views::filter([&](MemoryType t) { return br->is_reservable(t); });
            auto const wait_type = *std::ranges::max_element(
                candidates, std::less{}, [&](MemoryType t) { return available[t]; }
            );
            // The copy is released once sent, so the move doesn't add memory in the end.
            res = co_await reserve_memory(
                ctx_,
                size,
                /* net_memory_delta = */ 0,
                wait_type,
                std::nullopt,
                reservation_context_
            );
        }
        packed_data.data = br->move(std::move(packed_data.data), *res);
        // Insert each copy right away, so it is sent while the next one waits.
        std::unordered_map<shuffler::PartID, PackedData> copied;
        copied.insert(to_copy.extract(it++));
        shuffler_.insert(std::move(copied));
    }
}

void ShufflerAsync::insert_finished() {
    shuffler_.insert_finished();
}

coro::task<void> ShufflerAsync::wait() {
    co_await event_;
    // The event is also set when the shuffle fails; the underlying `wait()` then returns
    // immediately, rethrowing the error.
    shuffler_.wait();
}

std::vector<PackedData> ShufflerAsync::extract(shuffler::PartID pid) {
    return shuffler_.extract(pid);
}

namespace actor {

Actor shuffler(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Communicator> comm,
    std::shared_ptr<Channel> ch_in,
    std::shared_ptr<Channel> ch_out,
    OpID op_id,
    shuffler::PartID total_num_partitions,
    shuffler::Shuffler::PartitionOwner partition_owner,
    ReservationContext reservation_context
) {
    co_await ctx->executor()->schedule();
    ShutdownAtExit c{ch_in, ch_out};
    ShufflerAsync shuffler_async(
        ctx,
        std::move(comm),
        op_id,
        total_num_partitions,
        std::move(partition_owner),
        reservation_context
    );

    while (true) {
        auto msg = co_await ch_in->receive();
        if (msg.empty()) {
            break;
        }
        auto partition_map = msg.release<PartitionMapChunk>();
        co_await shuffler_async.insert_async(std::move(partition_map.data));
    }

    shuffler_async.insert_finished();
    co_await shuffler_async.wait();

    for (auto pid : shuffler_async.local_partitions()) {
        auto chunks = shuffler_async.extract(pid);
        co_await ch_out->send(
            to_message(
                pid,
                std::make_unique<PartitionVectorChunk>(
                    PartitionVectorChunk{.data = std::move(chunks)}
                )
            ),
            reservation_context
        );
    }
    co_await ch_out->drain(ctx->executor());
}

}  // namespace actor
}  // namespace rapidsmpf::streaming
