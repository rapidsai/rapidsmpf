/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/coll/utils.hpp>
#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill.hpp>
#include <rapidsmpf/statistics.hpp>

#include "environment.hpp"
#include "fake_communicator.hpp"
#include "utils.hpp"

using namespace rapidsmpf::coll;

extern Environment* GlobalEnvironment;

class BaseAllGatherTest : public ::testing::Test {
  protected:
    void SetUp() override {
        stream = cuda::stream_ref{cudaStreamLegacy};
        br = rapidsmpf::BufferResource::create(rmm::mr::cuda_memory_resource{});
    }

    void TearDown() override {
        br = nullptr;
    }

    cuda::stream_ref stream{cudaStreamLegacy};
    std::shared_ptr<rapidsmpf::BufferResource> br;
};

TEST_F(BaseAllGatherTest, timeout) {
    AllGather allgather{GlobalEnvironment->comm_, 0, br.get()};
    EXPECT_THROW(
        std::ignore = allgather.wait_and_extract(
            AllGather::Ordered::NO, std::chrono::milliseconds{20}
        ),
        std::runtime_error
    );
    allgather.insert_finished();
    std::vector<rapidsmpf::PackedData> result;
    EXPECT_NO_THROW(
        result =
            allgather.wait_and_extract(AllGather::Ordered::NO, std::chrono::seconds{30})
    );
    EXPECT_EQ(result.size(), 0);
}

class AllGatherTest
    : public BaseAllGatherTest,
      public ::testing::WithParamInterface<std::tuple<int, int, AllGather::Ordered>> {
  protected:
    void SetUp() override {
        BaseAllGatherTest::SetUp();
        std::tie(n_elements, n_inserts, ordered) = GetParam();
    }

    int n_elements;
    int n_inserts;
    AllGather::Ordered ordered;
};

// Parameterized test for different element counts
INSTANTIATE_TEST_SUITE_P(
    AllGather,
    AllGatherTest,
    ::testing::Combine(
        ::testing::Values(0, 1, 10, 100),  // n_elements
        ::testing::Values(0, 1, 10),  // n_inserts
        ::testing::Values(AllGather::Ordered::NO, AllGather::Ordered::YES)  // ordered
    ),
    [](const ::testing::TestParamInfo<AllGatherTest::ParamType>& info) {
        return "n_elements_" + std::to_string(std::get<0>(info.param)) + "n_inserts"
               + std::to_string(std::get<1>(info.param)) + "_"
               + (std::get<2>(info.param) == AllGather::Ordered::YES ? "ordered"
                                                                     : "unordered");
    }
);

constexpr auto gen_offset(int i, int r) {
    return i * 10 + r;
};

TEST_P(AllGatherTest, basic_allgather) {
    AllGather allgather{GlobalEnvironment->comm_, 0, br.get()};
    auto const& comm = allgather.comm();
    auto this_rank = comm->rank();

    for (int i = 0; i < n_inserts; i++) {
        auto packed_data =
            generate_packed_data(n_elements, gen_offset(i, this_rank), stream, *br);
        allgather.insert(i, std::move(packed_data));
    }

    allgather.insert_finished();

    std::vector<rapidsmpf::PackedData> results;
    EXPECT_NO_THROW(
        results = allgather.wait_and_extract(ordered, std::chrono::seconds{30})
    );
    if (n_inserts > 0) {
        EXPECT_EQ(n_inserts * comm->nranks(), results.size());

        if (ordered == AllGather::Ordered::YES) {
            // results vector should be ordered by rank and insertion order. Values should
            // look like:
            // rank0    |0... |10...|... * n_inserts
            // rank1    |1... |11...|... * n_inserts
            // ...
            // rank n-1 |(n-1)... |...   * n_inserts
            for (int r = 0; r < comm->nranks(); r++) {
                for (int i = 0; i < n_inserts; i++) {
                    auto& result = results[r * n_inserts + i];
                    int exp_offset = gen_offset(i, r);
                    EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                        std::move(result), n_elements, exp_offset, stream, *br
                    ));
                }
            }
        } else {  // unordered
            std::vector<int> exp_offsets;
            for (int i = 0; i < n_inserts * comm->nranks(); i++) {
                exp_offsets.emplace_back(gen_offset(i % n_inserts, i / n_inserts));
            }

            for (auto&& result : results) {
                if (n_elements == 0) {
                    EXPECT_EQ(result.metadata->size(), 0);
                    continue;
                }
                int offset = *reinterpret_cast<int*>(result.metadata->data());
                auto it = std::ranges::find(exp_offsets, offset);
                EXPECT_NE(it, exp_offsets.end());
                exp_offsets.erase(it);
                EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                    std::move(result), n_elements, offset, stream, *br
                ));
            }
            if (n_elements != 0) {
                EXPECT_TRUE(exp_offsets.empty());
            }
        }
    } else {  // n_inserts == 0. No data is inserted.
        EXPECT_EQ(0, results.size());
    }
}

// The reservations made by an AllGather carry the context it was constructed with. They
// come from spilling, which the spill manager runs on the calling thread, and, with more
// than one rank, from the receive buffers that the progress thread allocates.
TEST_F(BaseAllGatherTest, reservation_context_is_recorded) {
    auto const context = rapidsmpf::ReservationContextCreator{}.create();
    constexpr int n_elements = 100;
    constexpr int n_inserts = 4;
    auto const& comm = GlobalEnvironment->comm_;

    // Generate the data first, since `generate_packed_data()` makes its own reservations
    // without a context.
    std::vector<rapidsmpf::PackedData> inputs;
    for (int i = 0; i < n_inserts; i++) {
        inputs.push_back(
            generate_packed_data(n_elements, gen_offset(i, comm->rank()), stream, *br)
        );
    }

    br->start_memory_event_recording();
    {
        AllGather allgather{comm, 0, br.get(), nullptr, context};
        for (int i = 0; i < n_inserts; i++) {
            allgather.insert(i, std::move(inputs[static_cast<std::size_t>(i)]));
        }
        allgather.insert_finished();

        // The progress thread moves the chunks between internal buffers, and a chunk is
        // briefly in none of them. Retry until a device chunk has been spilled.
        std::size_t spilled = 0;
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
        while (spilled == 0 && std::chrono::steady_clock::now() < deadline) {
            spilled = br->spill_manager().spill(1, rapidsmpf::MemoryType::DEVICE);
            if (spilled == 0) {
                std::this_thread::yield();
            }
        }
        EXPECT_GT(spilled, 0);

        auto results =
            allgather.wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30});
        EXPECT_EQ(results.size(), static_cast<std::size_t>(n_inserts * comm->nranks()));
    }
    auto batch = br->stop_memory_event_recording();

    ASSERT_FALSE(batch.reservation_events.empty());
    EXPECT_EQ(batch.dropped_reservation_event_count, 0);
    std::int64_t delta_sum = 0;
    for (auto const& event : batch.reservation_events) {
        EXPECT_EQ(event.reservation_context, context);
        delta_sum += event.byte_delta;
    }
    EXPECT_EQ(delta_sum, 0);

    // A direct `SpillManager::spill()` has no scope, so only the owner is known.
    ASSERT_FALSE(batch.spill_events.empty());
    EXPECT_EQ(batch.dropped_spill_event_count, 0);
    std::uint64_t spilled_bytes = 0;
    for (auto const& event : batch.spill_events) {
        EXPECT_EQ(event.reason, rapidsmpf::SpillReason::UNKNOWN);
        EXPECT_FALSE(event.trigger.is_attributed());
        EXPECT_EQ(event.owner, context);
        EXPECT_EQ(event.source_type, rapidsmpf::MemoryType::DEVICE);
        spilled_bytes += event.bytes;
    }
    EXPECT_GT(spilled_bytes, 0);
}

TEST_F(BaseAllGatherTest, payload_statistics) {
    auto const& comm = GlobalEnvironment->comm_;
    ClearedStatistics statistics{comm->progress_thread()->statistics()};
    constexpr int n_elements = 7;
    constexpr int n_inserts = 3;

    AllGather allgather{comm, 0, br.get()};
    for (int i = 0; i < n_inserts; ++i) {
        allgather.insert(
            i, generate_packed_data(n_elements, gen_offset(i, comm->rank()), stream, *br)
        );
    }
    allgather.insert_finished();
    auto results =
        allgather.wait_and_extract(AllGather::Ordered::NO, std::chrono::seconds{30});
    EXPECT_EQ(results.size(), static_cast<std::size_t>(n_inserts * comm->nranks()));

    auto const expected_count =
        static_cast<std::size_t>(n_inserts * (comm->nranks() - 1));
    if (expected_count == 0) {
        EXPECT_THROW(statistics->get_stat("allgather-payload-send"), std::out_of_range);
        EXPECT_THROW(statistics->get_stat("allgather-payload-recv"), std::out_of_range);
    } else {
        auto const expected_message_size = n_elements * sizeof(int);
        auto const expected_bytes = expected_count * expected_message_size;
        auto const send = statistics->get_stat("allgather-payload-send");
        auto const recv = statistics->get_stat("allgather-payload-recv");
        EXPECT_EQ(send.count(), expected_count);
        EXPECT_EQ(send.value(), expected_bytes);
        EXPECT_EQ(send.max(), expected_message_size);
        EXPECT_EQ(recv.count(), expected_count);
        EXPECT_EQ(recv.value(), expected_bytes);
        EXPECT_EQ(recv.max(), expected_message_size);
    }
}

class AllGatherOrderedTest : public BaseAllGatherTest,
                             public ::testing::WithParamInterface<AllGather::Ordered> {};

// Parameterized test for different element counts
INSTANTIATE_TEST_SUITE_P(
    AllGatherOrdered,
    AllGatherOrderedTest,
    ::testing::Values(AllGather::Ordered::NO, AllGather::Ordered::YES),  // ordered,
    [](auto const& info) {
        return info.param == AllGather::Ordered::YES ? "ordered" : "unordered";
    }
);

TEST_P(AllGatherOrderedTest, allgatherv) {
    AllGather allgather{GlobalEnvironment->comm_, 0, br.get()};
    auto const& comm = allgather.comm();
    auto ordered = GetParam();
    auto this_rank = comm->rank();
    constexpr int n_inserts = 4;
    auto n_ranks = comm->nranks();

    for (int i = 0; i < n_inserts; i++) {
        auto packed_data =
            generate_packed_data(this_rank, gen_offset(i, this_rank), stream, *br);
        allgather.insert(i, std::move(packed_data));
    }

    allgather.insert_finished();

    std::vector<rapidsmpf::PackedData> results;
    EXPECT_NO_THROW(
        results = allgather.wait_and_extract(ordered, std::chrono::seconds{30})
    );

    if (ordered == AllGather::Ordered::YES) {
        auto it = results.begin();
        for (int r = 0; r < n_ranks; r++) {
            for (int i = 0; i < n_inserts; i++) {
                auto& result = *it;
                EXPECT_EQ(r, static_cast<int>(result.metadata->size() / sizeof(int)));
                EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                    std::move(result), r, gen_offset(i, r), stream, *br
                ));
                it++;
            }
        }
    } else {  // unordered
        for (auto&& result : results) {
            int n_elements = static_cast<int>(result.metadata->size() / sizeof(int));
            int offset =
                n_elements > 0 ? *reinterpret_cast<int*>(result.metadata->data()) : 0;
            EXPECT_NO_FATAL_FAILURE(
                validate_packed_data(std::move(result), n_elements, offset, stream, *br)
            );
        }
    }
}

TEST_F(BaseAllGatherTest, inserts_disk_backed_data) {
    auto const& comm = GlobalEnvironment->comm_;
    TempDir temp_dir;
    auto disk_br = create_br(temp_dir.path());
    AllGather allgather{comm, 0, disk_br.get()};
    auto this_rank = comm->rank();
    constexpr int n_inserts = 3;
    constexpr int n_elements = 100;

    for (int i = 0; i < n_inserts; i++) {
        allgather.insert(
            i,
            generate_packed_data(
                n_elements,
                gen_offset(i, this_rank),
                stream,
                *disk_br,
                rapidsmpf::MemoryType::DISK
            )
        );
    }
    allgather.insert_finished();

    auto results =
        allgather.wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30});
    ASSERT_EQ(results.size(), n_inserts * comm->nranks());
    auto it = results.begin();
    for (int r = 0; r < comm->nranks(); r++) {
        for (int i = 0; i < n_inserts; i++) {
            EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                std::move(*it++), n_elements, gen_offset(i, r), stream, *disk_br
            ));
        }
    }
}

TEST_P(AllGatherOrderedTest, non_uniform_inserts) {
    AllGather allgather{GlobalEnvironment->comm_, 0, br.get()};
    auto const& comm = allgather.comm();
    auto ordered = GetParam();
    auto this_rank = comm->rank();
    auto n_inserts = this_rank;
    auto n_ranks = comm->nranks();

    constexpr int n_elements = 5;

    // call insert this_rank times
    for (int i = 0; i < n_inserts; i++) {
        auto packed_data =
            generate_packed_data(n_elements, gen_offset(i, this_rank), stream, *br);
        allgather.insert(i, std::move(packed_data));
    }

    allgather.insert_finished();

    std::vector<rapidsmpf::PackedData> results;
    EXPECT_NO_THROW(
        results = allgather.wait_and_extract(ordered, std::chrono::seconds{30})
    );

    // results should be a triangular number of elements
    EXPECT_EQ((n_ranks - 1) * n_ranks / 2, results.size());

    if (ordered == AllGather::Ordered::YES) {
        auto it = results.begin();
        for (int r = 0; r < n_ranks; r++) {
            for (int i = 0; i < r; i++) {
                auto& result = *it;
                EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                    std::move(result), n_elements, gen_offset(i, r), stream, *br
                ));
                it++;
            }
        }
    } else {  // unordered
        for (auto&& result : results) {
            if (result.data->size > 0) {
                int offset = *reinterpret_cast<int*>(result.metadata->data());
                EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                    std::move(result), n_elements, offset, stream, *br
                ));
            }
        }
    }
}

TEST_F(BaseAllGatherTest, insert_after_progress_error_throws) {
    auto comm = std::make_shared<FakeCommunicator>(
        GlobalEnvironment->comm_, FakeCommunicator::Mode::FailAll
    );
    {
        AllGather allgather{comm, 0, br.get()};
        EXPECT_THAT(
            [&] {
                std::ignore = allgather.wait_and_extract(
                    AllGather::Ordered::NO, std::chrono::seconds{30}
                );
            },
            ThrowsInjectedFailure()
        );
        // A failed allgather rejects data, which it would never send, every time.
        finish_progress_iteration(*comm->progress_thread());
        for (int i = 0; i < 2; ++i) {
            EXPECT_THAT(
                [&] { allgather.insert(0, generate_packed_data(10, 0, stream, *br)); },
                ThrowsInjectedFailure()
            );
            EXPECT_THAT([&] { allgather.insert_finished(); }, ThrowsInjectedFailure());
        }
    }
    // Destroying the failed allgather after a rejected `insert_finished()` is not fatal.
}

TEST_F(BaseAllGatherTest, progress_error_is_rethrown) {
    auto comm = std::make_shared<FakeCommunicator>(
        GlobalEnvironment->comm_, FakeCommunicator::Mode::FailWithInFlight
    );
    auto const state = comm->state();
    std::atomic<int> callback_count{0};
    {
        AllGather allgather{comm, 0, br.get(), [&]() { ++callback_count; }};
        // Without `insert_finished()`: destroying a failed allgather is not fatal.
        allgather.insert(0, generate_packed_data(10, 0, stream, *br));
        // The error is rethrown by every call, not only the first one.
        for (int i = 0; i < 2; ++i) {
            EXPECT_THAT(
                [&] {
                    std::ignore = allgather.wait_and_extract(
                        AllGather::Ordered::NO, std::chrono::seconds{30}
                    );
                },
                ThrowsInjectedFailure()
            );
        }
        // The finished callback is invoked on failure, to wake up asynchronous waiters.
        EXPECT_TRUE(eventually([&] { return callback_count.load() > 0; }));
        EXPECT_EQ(callback_count.load(), 1);
    }
    // The failed allgather is destroyed, but not its in-flight communication, which
    // is kept alive by the communicator. The communicator is aborted, since that
    // communication may still match later messages.
    EXPECT_GT(state->live.load(), 0);
    EXPECT_EQ(state->freed_in_flight.load(), 0);
    EXPECT_TRUE(comm->is_aborted());
    comm->complete_futures();
    comm.reset();
    EXPECT_EQ(state->live.load(), 0);
}

// Test that reusing an OpID after a completed allgather doesn't cause cross-matching of
// messages between the old and new collective.
//
// On rank 0 we inject a stream-ordered delay into device allocations so that received
// chunks stay "not ready" in the event loop's to_receive_ queue. The event loop keeps
// running (the host is not blocked). With small messages, other ranks can post via eager
// protocols, complete, and move on to the next allgather. Its control messages will then
// be matched on rank 0 by the blocked previous allgather, unless we correctly stop
// polling once we've seen all control messages.
TEST_F(BaseAllGatherTest, opid_reuse) {
    auto const& comm = GlobalEnvironment->comm_;
    if (comm->nranks() == 1) {
        GTEST_SKIP() << "OpID reuse test requires multiple ranks";
    }

    constexpr int n_elements = 10;
    constexpr int n_inserts = 2;
    auto this_rank = comm->rank();

    // On rank 0, wrap the device MR with a delayed version.
    std::shared_ptr<rapidsmpf::BufferResource> delay_br;
    std::unique_ptr<AllGather> allgather;
    constexpr rapidsmpf::OpID op_id = 0;
    if (this_rank == 0) {
        // Recreate the buffer resource and allgather with the delayed MR.
        delay_br = rapidsmpf::BufferResource::create(
            DelayedMemoryResource{br->device_mr(), std::chrono::milliseconds(500)}
        );
        allgather =
            std::make_unique<AllGather>(GlobalEnvironment->comm_, op_id, delay_br.get());
    } else {
        allgather =
            std::make_unique<AllGather>(GlobalEnvironment->comm_, op_id, br.get());
    }

    for (int i = 0; i < n_inserts; i++) {
        allgather->insert(
            i, generate_packed_data(n_elements, gen_offset(i, this_rank), stream, *br)
        );
    }

    allgather->insert_finished();
    std::vector<rapidsmpf::PackedData> results1;
    EXPECT_NO_THROW(
        results1 =
            allgather->wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30})
    );
    // OK, it should be safe to reuse the opid now.
    allgather = std::make_unique<AllGather>(GlobalEnvironment->comm_, op_id, br.get());

    constexpr int second_offset = 1000;
    for (int i = 0; i < n_inserts; i++) {
        allgather->insert(
            i,
            generate_packed_data(
                n_elements, gen_offset(i + second_offset, this_rank), stream, *br
            )
        );
    }
    allgather->insert_finished();
    std::vector<rapidsmpf::PackedData> results2;
    EXPECT_NO_THROW(
        results2 =
            allgather->wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30})
    );
    ASSERT_EQ(static_cast<std::size_t>(n_inserts * comm->nranks()), results1.size());
    for (auto&& result : results1) {
        int offset = *reinterpret_cast<int*>(result.metadata->data());
        EXPECT_NO_FATAL_FAILURE(
            validate_packed_data(std::move(result), n_elements, offset, stream, *br)
        );
    }

    ASSERT_EQ(static_cast<std::size_t>(n_inserts * comm->nranks()), results2.size());

    // Every result must carry data from the second allgather.
    for (auto&& result : results2) {
        int offset = *reinterpret_cast<int*>(result.metadata->data());
        EXPECT_GE(offset, second_offset);
        EXPECT_NO_FATAL_FAILURE(
            validate_packed_data(std::move(result), n_elements, offset, stream, *br)
        );
    }
}

// Test that PostBox::spill() tracks the remaining spill need correctly across iterations,
// rather than passing the original amount to lower_bound every time.
//
// With chunks [20, 80, 90] and a request for 100 bytes: the first iteration spills 90
// (the largest chunk, since none covers 100 alone). The second must search for a chunk
// >= 10 and pick the 20-byte chunk, totalling 110.
TEST(PostBox, spill_uses_remaining_amount) {
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    auto mr = std::make_unique<rmm::mr::cuda_memory_resource>();
    auto br = rapidsmpf::BufferResource::create(*mr);

    rapidsmpf::coll::detail::PostBox postbox;

    auto make_chunk = [&](std::size_t size) {
        auto metadata =
            std::make_unique<std::vector<std::uint8_t>>(std::size_t{1}, std::uint8_t{0});
        auto res = br->reserve_or_fail(size, rapidsmpf::MemoryType::DEVICE);
        auto data = br->make_buffer(size, stream, res);
        return rapidsmpf::coll::detail::Chunk::from_packed_data(
            0,
            0,
            rapidsmpf::coll::detail::Chunk::INVALID_RANK,
            rapidsmpf::PackedData{std::move(metadata), std::move(data)}
        );
    };

    postbox.insert(make_chunk(20));
    postbox.insert(make_chunk(80));
    postbox.insert(make_chunk(90));

    EXPECT_EQ(
        postbox.spill(
            br.get(),
            100,
            rapidsmpf::MemoryType::DEVICE,
            rapidsmpf::preference_lt(
                rapidsmpf::MemoryType::DEVICE, rapidsmpf::MEMORY_TYPES
            ),
            rapidsmpf::SpillRecorder{*br}
        ),
        110UL
    );
}

namespace {

// Insert a device chunk of @p size bytes into @p postbox.
void insert_device_chunk(
    rapidsmpf::coll::detail::PostBox& postbox,
    rapidsmpf::BufferResource& br,
    std::size_t size
) {
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    auto metadata =
        std::make_unique<std::vector<std::uint8_t>>(std::size_t{1}, std::uint8_t{0});
    auto res = br.reserve_or_fail(size, rapidsmpf::MemoryType::DEVICE);
    auto data = br.make_buffer(size, stream, res);
    postbox.insert(
        rapidsmpf::coll::detail::Chunk::from_packed_data(
            0,
            0,
            rapidsmpf::coll::detail::Chunk::INVALID_RANK,
            rapidsmpf::PackedData{std::move(metadata), std::move(data)}
        )
    );
}

}  // namespace

// Chunks waiting to be sent must never be spilled to disk, only data at rest may.
TEST(PostBox, spill_to_addressable_targets_never_uses_disk) {
    TempDir temp_dir;
    auto br = create_br(temp_dir.path(), 0);
    rapidsmpf::coll::detail::PostBox postbox;
    insert_device_chunk(postbox, *br, 100);

    // No addressable target has room: spill() must leave the chunk in place, not throw.
    std::size_t spilled{0};
    EXPECT_NO_THROW(
        spilled = postbox.spill(
            br.get(),
            100,
            rapidsmpf::MemoryType::DEVICE,
            rapidsmpf::preference_lt(
                rapidsmpf::MemoryType::DEVICE, rapidsmpf::ADDRESSABLE_MEMORY_TYPES
            ),
            rapidsmpf::SpillRecorder{*br}
        )
    );
    EXPECT_EQ(spilled, 0UL);
    auto chunks = postbox.extract();
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks[0]->memory_type(), rapidsmpf::MemoryType::DEVICE);
    postbox.insert(std::move(chunks[0]));

    // Allowing all memory types, the chunk now spills to disk.
    EXPECT_EQ(
        postbox.spill(
            br.get(),
            100,
            rapidsmpf::MemoryType::DEVICE,
            rapidsmpf::preference_lt(
                rapidsmpf::MemoryType::DEVICE, rapidsmpf::MEMORY_TYPES
            ),
            rapidsmpf::SpillRecorder{*br}
        ),
        100UL
    );
    chunks = postbox.extract();
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks[0]->memory_type(), rapidsmpf::MemoryType::DISK);
}

TEST_F(BaseAllGatherTest, null_arguments_throw) {
    auto const& comm = GlobalEnvironment->comm_;
    EXPECT_THROW(AllGather(nullptr, 0, br.get(), nullptr), std::logic_error);
    EXPECT_THROW(AllGather(comm, 0, nullptr, nullptr), std::logic_error);
}

// A chunk spilled to disk keeps its payload and its file is removed once restored.
TEST(PostBox, spill_to_disk_preserves_payload) {
    constexpr std::size_t n_elements = 16;
    constexpr std::size_t data_size = n_elements * sizeof(int);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    TempDir temp_dir;  // Declared before `br` so it outlives the buffer resource.
    auto br = create_br(temp_dir.path());
    rapidsmpf::coll::detail::PostBox postbox;

    postbox.insert(
        rapidsmpf::coll::detail::Chunk::from_packed_data(
            0,
            0,
            rapidsmpf::coll::detail::Chunk::INVALID_RANK,
            generate_packed_data(n_elements, 5, stream, *br)
        )
    );

    EXPECT_EQ(
        postbox.spill(
            br.get(),
            data_size,
            rapidsmpf::MemoryType::DEVICE,
            rapidsmpf::preference_lt(
                rapidsmpf::MemoryType::DEVICE, rapidsmpf::MEMORY_TYPES
            ),
            rapidsmpf::SpillRecorder{*br}
        ),
        data_size
    );

    auto chunks = postbox.extract();
    ASSERT_EQ(chunks.size(), 1);
    auto packed_data = chunks[0]->release();
    // Spilling prefers host over disk, so move the payload to disk explicitly.
    packed_data = move_to_disk(std::move(packed_data), *br);
    ASSERT_EQ(packed_data.data->mem_type(), rapidsmpf::MemoryType::DISK);
    EXPECT_FALSE(
        packed_data.data->get_storage<rapidsmpf::Buffer::DiskBufferT>()->is_empty()
    );
    auto const disk_dir = br->disk_resource()->directory();

    std::vector<rapidsmpf::PackedData> spilled;
    spilled.emplace_back(std::move(packed_data));
    auto restored = rapidsmpf::unspill_partitions(
        std::move(spilled), br.get(), rapidsmpf::AllowOverbooking::NO
    );
    ASSERT_EQ(restored.size(), 1);
    EXPECT_TRUE(std::filesystem::is_empty(disk_dir));
    EXPECT_NO_FATAL_FAILURE(
        validate_packed_data(std::move(restored[0]), n_elements, 5, stream, *br)
    );
}

// A spill whose target allocation fails leaves the chunk, and its payload, in place.
TEST(PostBox, failed_spill_keeps_the_chunk) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    constexpr std::size_t n_elements = exceeds_capped_pinned_pool / sizeof(int);
    constexpr std::size_t data_size = n_elements * sizeof(int);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    // PINNED_HOST is the first spill target, and its allocation fails.
    auto br = create_br_with_capped_pinned_pool();
    rapidsmpf::coll::detail::PostBox postbox;
    postbox.insert(
        rapidsmpf::coll::detail::Chunk::from_packed_data(
            0,
            0,
            rapidsmpf::coll::detail::Chunk::INVALID_RANK,
            generate_packed_data(n_elements, 5, stream, *br)
        )
    );

    try {
        std::ignore = postbox.spill(
            br.get(),
            data_size,
            rapidsmpf::MemoryType::DEVICE,
            rapidsmpf::preference_lt(
                rapidsmpf::MemoryType::DEVICE, rapidsmpf::MEMORY_TYPES
            ),
            rapidsmpf::SpillRecorder{*br}
        );
        GTEST_SKIP() << "the capped pinned pool served " << data_size << " bytes";
    } catch (cuda::cuda_error const&) {
    }

    auto chunks = postbox.extract();
    ASSERT_EQ(chunks.size(), 1);
    EXPECT_EQ(chunks[0]->memory_type(), rapidsmpf::MemoryType::DEVICE);
    EXPECT_NO_FATAL_FAILURE(
        validate_packed_data(chunks[0]->release(), n_elements, 5, stream, *br)
    );
}

TEST_F(BaseAllGatherTest, forces_receive_allocations_without_memory) {
    constexpr int n_elements = 10;
    constexpr int n_inserts = 3;
    // No device or host memory is available, so every receive allocation has to wait
    // for the timeout and is then forced by overbooking host memory. Forced receives
    // are forwarded, so they must not be moved to disk although disk is available.
    TempDir temp_dir;
    auto full_br = rapidsmpf::BufferResource::create(
        rmm::mr::cuda_memory_resource{},
        rapidsmpf::PinnedMemoryDisabled,
        {{rapidsmpf::MemoryType::DEVICE, 0}, {rapidsmpf::MemoryType::HOST, 0}},
        std::nullopt,
        std::make_shared<rapidsmpf::StreamPool>(1),
        rapidsmpf::Statistics::disabled(),
        temp_dir.path(),
        std::chrono::milliseconds{1}
    );
    AllGather allgather{GlobalEnvironment->comm_, 0, full_br.get()};
    auto const& comm = allgather.comm();
    for (int i = 0; i < n_inserts; i++) {
        allgather.insert(
            i, generate_packed_data(n_elements, gen_offset(i, comm->rank()), stream, *br)
        );
    }
    allgather.insert_finished();
    auto results =
        allgather.wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30});
    ASSERT_EQ(results.size(), n_inserts * comm->nranks());
    for (int r = 0; r < comm->nranks(); r++) {
        for (int i = 0; i < n_inserts; i++) {
            auto& result = results[r * n_inserts + i];
            EXPECT_NE(result.data->mem_type(), rapidsmpf::MemoryType::DISK);
            EXPECT_NO_FATAL_FAILURE(validate_packed_data(
                std::move(result), n_elements, gen_offset(i, r), stream, *br
            ));
        }
    }
}

// Spilling from HOST moves data at rest (waiting for extraction) to disk, but never the
// chunks still waiting to be sent, since sendable memory types exclude disk.
TEST_F(BaseAllGatherTest, spill_from_host_skips_pending_sends) {
    using rapidsmpf::MemoryType;
    constexpr std::size_t n_elements = 16;
    constexpr std::size_t data_size = n_elements * sizeof(int);
    auto const& comm = GlobalEnvironment->comm_;
    TempDir temp_dir;
    auto disk_br = create_br(temp_dir.path());
    AllGather allgather{comm, 0, disk_br.get()};
    auto& spill_manager = disk_br->spill_manager();

    // Chunk 0 is handled by the progress thread and ends up waiting for extraction, where
    // it is spilled to disk. Poll until a chunk is spilled.
    allgather.insert(
        0, generate_packed_data(n_elements, 0, stream, *disk_br, MemoryType::HOST)
    );
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    std::size_t spilled{0};
    while (spilled == 0 && std::chrono::steady_clock::now() < deadline) {
        spilled = spill_manager.spill(data_size, MemoryType::HOST);
        std::this_thread::yield();
    }
    ASSERT_EQ(spilled, data_size);

    // Chunk 1 is stuck waiting to be sent while the progress thread is paused. Since
    // there is no sendable memory type below HOST, spilling must leave it in place.
    comm->progress_thread()->pause();
    allgather.insert(
        1, generate_packed_data(n_elements, 1, stream, *disk_br, MemoryType::HOST)
    );
    EXPECT_EQ(spill_manager.spill(data_size, MemoryType::HOST), 0UL);
    comm->progress_thread()->resume();

    allgather.insert_finished();
    auto results =
        allgather.wait_and_extract(AllGather::Ordered::YES, std::chrono::seconds{30});
    ASSERT_EQ(results.size(), 2 * comm->nranks());
    // Exactly one chunk, the one at rest, was moved to disk.
    auto const n_disk = std::count_if(results.begin(), results.end(), [](auto const& r) {
        return r.data->mem_type() == MemoryType::DISK;
    });
    EXPECT_EQ(n_disk, 1);
    // The pending send survived the spill in host memory.
    EXPECT_EQ(results[comm->rank() * 2 + 1].data->mem_type(), MemoryType::HOST);
}

// Chunks at rest in host memory spill to disk, and a full target gives a partial spill.
TEST(PostBox, spill_from_host_to_disk) {
    using namespace rapidsmpf;
    constexpr std::size_t n_elements = 16;
    constexpr std::size_t data_size = n_elements * sizeof(int);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    TempDir temp_dir;
    auto br = create_br(temp_dir.path());
    coll::detail::PostBox postbox;

    for (int i = 0; i < 2; ++i) {
        postbox.insert(
            coll::detail::Chunk::from_packed_data(
                0,
                0,
                coll::detail::Chunk::INVALID_RANK,
                generate_packed_data(n_elements, i, stream, *br, MemoryType::HOST)
            )
        );
    }

    // There is no device data to spill.
    EXPECT_EQ(
        postbox.spill(
            br.get(),
            data_size,
            MemoryType::DEVICE,
            preference_lt(MemoryType::DEVICE, MEMORY_TYPES),
            rapidsmpf::SpillRecorder{*br}
        ),
        0UL
    );
    // Spilling one chunk's worth from HOST moves exactly one chunk to disk.
    EXPECT_EQ(
        postbox.spill(
            br.get(),
            data_size,
            MemoryType::HOST,
            preference_lt(MemoryType::HOST, MEMORY_TYPES),
            rapidsmpf::SpillRecorder{*br}
        ),
        data_size
    );
    auto chunks = postbox.extract();
    ASSERT_EQ(chunks.size(), 2);
    std::size_t n_disk{0};
    for (auto& chunk : chunks) {
        n_disk += chunk->memory_type() == MemoryType::DISK;
    }
    EXPECT_EQ(n_disk, 1UL);
}

// Without a disk resource, HOST has no spill target and nothing is spilled.
TEST(PostBox, spill_from_host_without_target) {
    using namespace rapidsmpf;
    constexpr std::size_t n_elements = 16;
    constexpr std::size_t data_size = n_elements * sizeof(int);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    auto host_br = create_br();
    coll::detail::PostBox host_postbox;
    host_postbox.insert(
        coll::detail::Chunk::from_packed_data(
            0,
            0,
            coll::detail::Chunk::INVALID_RANK,
            generate_packed_data(n_elements, 0, stream, *host_br, MemoryType::HOST)
        )
    );
    std::size_t spilled{0};
    EXPECT_NO_THROW(
        spilled = host_postbox.spill(
            host_br.get(),
            data_size,
            MemoryType::HOST,
            preference_lt(MemoryType::HOST, MEMORY_TYPES),
            rapidsmpf::SpillRecorder{*host_br}
        )
    );
    EXPECT_EQ(spilled, 0UL);
}
