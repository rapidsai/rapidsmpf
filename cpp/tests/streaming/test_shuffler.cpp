/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <ranges>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rapidsmpf/communicator/single.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/pinned_memory_resource.hpp>
#include <rapidsmpf/shuffler/shuffler.hpp>
#include <rapidsmpf/streaming/chunks/partition.hpp>
#include <rapidsmpf/streaming/coll/shuffler.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/leaf_actor.hpp>

#include "../fake_communicator.hpp"
#include "../utils.hpp"
#include "base_streaming_fixture.hpp"

using namespace rapidsmpf;
using namespace rapidsmpf::streaming;
namespace actor = rapidsmpf::streaming::actor;

class BaseStreamingShuffle : public BaseStreamingFixture {};

TEST_F(BaseStreamingShuffle, zero_owned_partitions_completes) {
    auto comm = GlobalEnvironment->comm_;
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Need at least 2 ranks so that some rank owns 0 partitions";
    }
    constexpr Rank owner = 0;
    auto collapse = [](std::shared_ptr<Communicator> const&,
                       shuffler::PartID,
                       shuffler::PartID) -> Rank { return owner; };
    constexpr OpID op_id = 0;
    constexpr shuffler::PartID total = 4;
    auto shuffler = std::make_unique<ShufflerAsync>(ctx, comm, op_id, total, collapse);

    shuffler->insert_finished();
    coro::sync_wait(shuffler->wait());

    auto local_pids = shuffler->local_partitions();
    if (comm->rank() == owner) {
        EXPECT_EQ(local_pids.size(), total);
    } else {
        EXPECT_TRUE(local_pids.empty());
    }
}

TEST_F(BaseStreamingShuffle, concurrent_wait) {
    auto comm = GlobalEnvironment->comm_;
    constexpr OpID op_id = 0;
    ShufflerAsync shuffler(ctx, comm, op_id, 4);
    std::atomic<int> num_waited{0};

    auto waiter = [&]() -> coro::task<void> {
        co_await shuffler.wait();
        num_waited.fetch_add(1);
    };
    auto finisher = [&]() -> coro::task<void> {
        shuffler.insert_finished();
        co_await shuffler.wait();
        num_waited.fetch_add(1);
    };

    // The finisher may run before the waiters suspend, in which case they find the
    // event already set. Both orders are valid.
    std::vector<coro::task<void>> pipeline{};
    pipeline.push_back(ctx->executor()->schedule(waiter()));
    pipeline.push_back(ctx->executor()->schedule(waiter()));
    pipeline.push_back(ctx->executor()->schedule(finisher()));
    run_actor_network(std::move(pipeline));
    EXPECT_EQ(num_waited.load(), 3);

    // Awaiting a completed shuffle returns immediately.
    coro::sync_wait(shuffler.wait());
    for (auto pid : shuffler.local_partitions()) {
        EXPECT_TRUE(shuffler.extract(pid).empty());
    }
}

TEST_F(BaseStreamingShuffle, progress_error_is_rethrown) {
    auto comm = std::make_shared<FakeCommunicator>(
        GlobalEnvironment->comm_, FakeCommunicator::Mode::FailAll
    );
    constexpr OpID op_id = 0;
    constexpr shuffler::PartID total = 2;
    auto shuffler = std::make_unique<ShufflerAsync>(ctx, comm, op_id, total);

    // Awaiting completion does not hang: the failure wakes up the awaiters, which
    // rethrow it, every time.
    shuffler->insert_finished();
    for (int i = 0; i < 2; ++i) {
        EXPECT_THAT([&] { coro::sync_wait(shuffler->wait()); }, ThrowsInjectedFailure());
    }
    auto local_pids = shuffler->local_partitions();
    ASSERT_FALSE(local_pids.empty());
    for (auto pid : local_pids) {
        EXPECT_THAT(
            [&] { std::ignore = shuffler->extract(pid); }, ThrowsInjectedFailure()
        );
    }
    // Destroying the failed shuffler is not fatal. No communication was posted, so the
    // communicator is not aborted, but the `op_id` must not be reused.
    shuffler.reset();
    EXPECT_FALSE(comm->is_aborted());
}

class StreamingShuffler : public BaseStreamingShuffle,
                          public ::testing::WithParamInterface<int> {
  public:
    static constexpr size_t num_partitions = 10;
    static constexpr size_t num_rows = 1000;
    static constexpr size_t num_chunks = 5;
    static constexpr OpID op_id = 0;

    shuffler::Shuffler::PartitionOwner partition_owner = shuffler::Shuffler::round_robin;

    void SetUp() override {
        BaseStreamingShuffle::SetUpWithThreads(GetParam());
    }

    void TearDown() override {
        BaseStreamingShuffle::TearDown();
    }
};

INSTANTIATE_TEST_SUITE_P(
    StreamingShuffler,
    StreamingShuffler,
    ::testing::Values(1, 2, 4),
    [](testing::TestParamInfo<StreamingShuffler::ParamType> const& info) {
        return "nthreads_" + std::to_string(info.param);
    }
);

// Verifies end-to-end correctness of the streaming shuffler actor.
//
// Each rank sends num_chunks messages, where each message is a PartitionMapChunk covering
// all num_partitions partitions. The data for partition j in chunk c_idx on rank r is a
// contiguous integer sequence whose values encode both the rank and the row range, making
// them globally unique and independently verifiable.
//
// After shuffling, each local partition should have received exactly num_chunks * nranks
// packed-data items (one per (rank, chunk) pair). The items are sorted by their first
// element — which equals rank * num_rows + row_start — to reconstruct rank-major,
// chunk-minor order, and then validated against the expected row range from `pieces`.
TEST_P(StreamingShuffler, basic_shuffler) {
    auto comm = GlobalEnvironment->comm_;
    // split a span [0, num_rows) into num_partitions * num_chunks contiguous pieces.
    auto const pieces = rapidsmpf::chunk_indices(num_rows, num_partitions * num_chunks);

    // each rank contributes num_chunks messages, each covering num_partitions pieces.
    const int64_t base = static_cast<int64_t>(comm->rank()) * num_rows;
    std::vector<Message> input_chunks;  // Message contains a PartitionMapChunk
    for (size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        std::unordered_map<shuffler::PartID, PackedData> chunks;
        chunks.reserve(num_partitions);
        for (size_t j = 0; j < num_partitions; ++j) {
            auto [start, end] = pieces[chunk_idx * num_partitions + j];
            // end > start is guaranteed.
            chunks.emplace(
                static_cast<shuffler::PartID>(j),
                generate_packed_data<int64_t>(
                    end - start, base + static_cast<int64_t>(start), stream, *br
                )
            );
        }
        input_chunks.emplace_back(
            to_message(chunk_idx, std::make_unique<PartitionMapChunk>(std::move(chunks)))
        );
    }
    EXPECT_EQ(input_chunks.size(), num_chunks);

    // Create and run the streaming pipeline.
    std::vector<Message> output_chunks;
    {
        std::vector<Actor> actors;
        auto ch1 = ctx->create_channel();
        actors.push_back(actor::push_to_channel(ctx, ch1, std::move(input_chunks)));

        auto ch2 = ctx->create_channel();
        actors.emplace_back(
            actor::shuffler(ctx, comm, ch1, ch2, op_id, num_partitions, partition_owner)
        );

        actors.push_back(actor::pull_from_channel(ctx, ch2, output_chunks));

        run_actor_network(std::move(actors));
    }

    auto local_pids =
        shuffler::Shuffler::local_partitions(comm, num_partitions, partition_owner);

    // Since all partitions are non-empty, each local partition ID should a corresponding
    // output chunk.
    EXPECT_EQ(local_pids.size(), output_chunks.size());
    const size_t n_ranks = static_cast<size_t>(comm->nranks());
    for (auto& chunk : output_chunks) {
        auto pid = chunk.sequence_number();
        std::erase_if(local_pids, [pid](auto& p) { return p == pid; });

        auto p_vec = chunk.release<PartitionVectorChunk>();
        // for each local pid, it should receive num_chunks * nranks chunks.
        ASSERT_EQ(p_vec.data.size(), num_chunks * n_ranks);

        // since values are offset by rank, if we sort packed data by their first element,
        // then it will be in rank & chunk-index order.
        std::ranges::sort(p_vec.data, [](auto& a, auto& b) {
            std::int64_t oa{}, ob{};
            std::memcpy(&oa, a.metadata->data(), sizeof(std::int64_t));
            std::memcpy(&ob, b.metadata->data(), sizeof(std::int64_t));
            return oa < ob;
        });

        // p_vec.data is sorted by first element, so entries are ordered
        // (rank=0,chunk=0), (rank=0,chunk=1), ..., (rank=1,chunk=0), ...
        // i.e. flat index r*num_chunks + c_idx.
        for (size_t r = 0; r < n_ranks; ++r) {
            auto r_base = static_cast<int64_t>(r) * num_rows;  // rank-base offset
            for (size_t c_idx = 0; c_idx < num_chunks; ++c_idx) {
                const auto [start, end] = pieces[c_idx * num_partitions + pid];
                SCOPED_TRACE(
                    "pid=" + std::to_string(pid) + ", rank=" + std::to_string(r)
                    + ", chunk_idx=" + std::to_string(c_idx)
                );
                validate_packed_data<int64_t>(
                    std::move(p_vec.data[r * num_chunks + c_idx]),
                    end - start,
                    r_base + static_cast<int64_t>(start),
                    stream,
                    *br
                );
            }
        }
    }
    EXPECT_TRUE(local_pids.empty());
}

class ShufflerAsyncTest
    : public BaseStreamingShuffle,
      public ::testing::WithParamInterface<std::tuple<std::size_t, std::uint32_t>> {
  protected:
    std::size_t n_inserts;
    std::uint32_t n_partitions;

    static constexpr OpID op_id = 0;
    static constexpr std::size_t n_elements = 100;

    void SetUp() override {
        std::tie(n_inserts, n_partitions) = GetParam();

        BaseStreamingShuffle::SetUpWithThreads(4);
    }

    void TearDown() override {
        BaseStreamingShuffle::TearDown();
    }
};

INSTANTIATE_TEST_SUITE_P(
    StreamingShuffler,
    ShufflerAsyncTest,
    ::testing::Combine(
        ::testing::Values(1, 10),  // number of inserts
        ::testing::Values(1, 10, 100)  // number of partitions
    ),
    [](const testing::TestParamInfo<ShufflerAsyncTest::ParamType>& info) {
        return "ninserts_" + std::to_string(std::get<0>(info.param)) + "_nparts_"
               + std::to_string(std::get<1>(info.param));
    }
);

TEST_P(ShufflerAsyncTest, insert_wait_extract) {
    auto comm = GlobalEnvironment->comm_;
    auto shuffler = std::make_unique<ShufflerAsync>(ctx, comm, op_id, n_partitions);

    for (std::size_t i = 0; i < n_inserts; ++i) {
        std::unordered_map<shuffler::PartID, PackedData> data;
        data.reserve(n_partitions);
        for (shuffler::PartID pid = 0; pid < n_partitions; ++pid) {
            data.emplace(pid, generate_packed_data(n_elements, 0, stream, *br));
        }
        shuffler->insert(std::move(data));
    }

    shuffler->insert_finished();
    coro::sync_wait(shuffler->wait());

    auto local_pids = shuffler::Shuffler::local_partitions(
        comm, n_partitions, &shuffler::Shuffler::round_robin
    );

    std::vector<shuffler::PartID> finished_pids;
    std::size_t n_chunks_received = 0;
    for (auto pid : local_pids) {
        auto chunks = shuffler->extract(pid);
        n_chunks_received += chunks.size();
        finished_pids.push_back(pid);
    }

    EXPECT_EQ(n_inserts * local_pids.size() * comm->nranks(), n_chunks_received);
    EXPECT_EQ(local_pids, finished_pids);
}

// `insert_async()` moves data for another rank out of disk before inserting it. The
// parameter is the only addressable memory type with room: the others have a limit of
// zero, and pinned memory is disabled unless it is the parameter. The inputs are on
// disk. The timeout is long enough that it never forces progress, so a waiting insert
// only resumes when memory is released.
class ShufflerAsyncInsertAsync : public BaseStreamingShuffle,
                                 public ::testing::WithParamInterface<MemoryType> {
  protected:
    static constexpr std::size_t n_elements = 100;

    void SetUp() override {
        if (GetParam() == MemoryType::PINNED_HOST
            && !is_pinned_memory_resources_supported())
        {
            GTEST_SKIP() << "pinned memory is not supported";
        }
    }

    /// @param limit The limit of the parameter's memory type, unlimited by default.
    void set_up(std::optional<std::int64_t> limit = std::nullopt) {
        std::unordered_map<MemoryType, std::int64_t> memory_limits;
        for (auto mem_type : ADDRESSABLE_MEMORY_TYPES) {
            if (mem_type != GetParam()) {
                memory_limits[mem_type] = 0;
            } else if (limit.has_value()) {
                memory_limits[mem_type] = *limit;
            }
        }
        auto env_vars = config::get_environment_variables();
        env_vars["num_streaming_threads"] = "2";
        env_vars["memory_reserve_timeout"] = "1 min";
        br = BufferResource::create(
            mr_cuda,
            GetParam() == MemoryType::PINNED_HOST
                ? std::optional<PinnedPoolProperties>{PinnedPoolProperties{}}
                : PinnedMemoryDisabled,
            std::move(memory_limits),
            std::chrono::milliseconds{1},
            std::make_shared<StreamPool>(16),
            Statistics::disabled(),
            temp_dir.path()
        );
        ctx = std::make_shared<Context>(
            config::Options(std::move(env_vars)), GlobalEnvironment->comm_->logger(), br
        );
    }

    TempDir temp_dir;
};

INSTANTIATE_TEST_SUITE_P(
    StreamingShuffler,
    ShufflerAsyncInsertAsync,
    ::testing::ValuesIn(ADDRESSABLE_MEMORY_TYPES),
    [](testing::TestParamInfo<MemoryType> const& info) {
        return std::string{to_string(info.param)};
    }
);

TEST_P(ShufflerAsyncInsertAsync, inserts_disk_backed_data) {
    set_up();
    auto comm = GlobalEnvironment->comm_;
    auto const total = safe_cast<shuffler::PartID>(2 * comm->nranks());
    ShufflerAsync shuffler(ctx, comm, /* op_id = */ 0, total);

    // Every rank inserts a disk-backed chunk into every partition. The offset encodes
    // the inserting rank and the partition.
    auto offset = [](Rank rank, shuffler::PartID pid) {
        return safe_cast<int>(rank) * 1000 + safe_cast<int>(pid) * 10;
    };
    std::unordered_map<shuffler::PartID, PackedData> chunks;
    for (shuffler::PartID pid = 0; pid < total; ++pid) {
        chunks.emplace(
            pid,
            generate_packed_data(
                n_elements,
                offset(comm->rank(), pid),
                br->stream_pool()->get_stream(),
                *br,
                MemoryType::DISK
            )
        );
    }
    coro::sync_wait(shuffler.insert_async(std::move(chunks)));
    shuffler.insert_finished();
    coro::sync_wait(shuffler.wait());

    for (auto pid : shuffler.local_partitions()) {
        auto extracted = shuffler.extract(pid);
        ASSERT_EQ(extracted.size(), safe_cast<std::size_t>(comm->nranks()));
        std::vector<int> offsets;
        for (auto& packed_data : extracted) {
            int first;
            std::memcpy(&first, packed_data.metadata->data(), sizeof(first));
            offsets.push_back(first);
            // Local data is inserted as is. Remote data was sent, and received into
            // the only memory type with room.
            EXPECT_EQ(
                packed_data.data->mem_type(),
                first / 1000 == safe_cast<int>(comm->rank()) ? MemoryType::DISK
                                                             : GetParam()
            );
            EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                std::move(packed_data), n_elements, first, stream, *br
            ));
        }
        std::ranges::sort(offsets);
        for (Rank rank = 0; rank < comm->nranks(); ++rank) {
            EXPECT_EQ(offsets[safe_cast<std::size_t>(rank)], offset(rank, pid));
        }
    }
}

TEST_P(ShufflerAsyncInsertAsync, waits_for_memory_instead_of_overbooking) {
    auto comm = GlobalEnvironment->comm_;
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Need at least 2 ranks so that the inserted data is remote";
    }
    constexpr std::int64_t limit = 1 << 20;
    set_up(limit);

    // Partition `r` belongs to rank `r`. Every rank inserts into the next rank's
    // partition, so all its data is remote.
    auto const total = safe_cast<shuffler::PartID>(comm->nranks());
    auto const pid = safe_cast<shuffler::PartID>((comm->rank() + 1) % comm->nranks());
    std::unordered_map<shuffler::PartID, PackedData> chunks;
    chunks.emplace(
        pid,
        generate_packed_data(
            n_elements,
            safe_cast<int>(pid),
            br->stream_pool()->get_stream(),
            *br,
            MemoryType::DISK
        )
    );

    // Hold all but one byte of the parameter's memory, so the move out of disk has to
    // wait, and the parameter is still the memory type with the least overbooking to
    // wait for. Take it before the shuffler exists, so no received data takes memory in
    // between.
    auto const available = br->memory_available(GetParam());
    ASSERT_EQ(available, limit);
    std::optional<MemoryReservation> hold =
        br->reserve(
              GetParam(), safe_cast<std::size_t>(available - 1), AllowOverbooking::NO
        )
            .first;
    ASSERT_EQ(hold->size(), safe_cast<std::size_t>(available - 1));
    ShufflerAsync shuffler(ctx, comm, /* op_id = */ 0, total);

    std::atomic<bool> inserted{false};
    std::vector<Actor> actors;
    actors.push_back(
        [](ShufflerAsync& shuffler,
           std::unordered_map<shuffler::PartID, PackedData> chunks,
           std::atomic<bool>& inserted) -> Actor {
            co_await shuffler.insert_async(std::move(chunks));
            inserted = true;

            shuffler.insert_finished();
            co_await shuffler.wait();
        }(shuffler, std::move(chunks), inserted)
    );
    actors.push_back(
        [](std::shared_ptr<Context> ctx,
           MemoryType mem_type,
           std::optional<MemoryReservation>& hold,
           std::atomic<bool> const& inserted) -> Actor {
            auto const& memory = ctx->memory(mem_type);
            // Wait until the insert waits for the parameter's memory. An insert that
            // doesn't wait there finishes instead, or waits for another memory type
            // until the timeout, and fails the expectation below rather than hanging.
            while (memory->size() == 0 && !inserted) {
                co_await ctx->executor()->yield();
            }
            EXPECT_FALSE(inserted);
            hold.reset();
        }(ctx, GetParam(), hold, inserted)
    );
    run_actor_network(std::move(actors));
    EXPECT_TRUE(inserted);

    auto const local_pid = safe_cast<shuffler::PartID>(comm->rank());
    auto extracted = shuffler.extract(local_pid);
    ASSERT_EQ(extracted.size(), 1);
    EXPECT_EQ(extracted[0].data->mem_type(), GetParam());
    EXPECT_NO_FATAL_FAILURE(validate_packed_data(
        std::move(extracted[0]), n_elements, safe_cast<int>(local_pid), stream, *br
    ));
}
