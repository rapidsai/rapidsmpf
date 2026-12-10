/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <cstring>
#include <numeric>

#include <cuda_runtime_api.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <coro/latch.hpp>

#include <rapidsmpf/communicator/single.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/streaming/chunks/packed_data.hpp>
#include <rapidsmpf/streaming/coll/allgather.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/leaf_actor.hpp>

#include "../fake_communicator.hpp"
#include "../utils.hpp"
#include "base_streaming_fixture.hpp"

using namespace rapidsmpf;

class StreamingAllGather
    : public BaseStreamingFixture,
      public ::testing::WithParamInterface<std::tuple<int, MemoryType>> {
  public:
    void SetUp() override {
        BaseStreamingFixture::SetUpWithThreads(std::get<0>(GetParam()));
    }

    void TearDown() override {
        BaseStreamingFixture::TearDown();
    }
};

INSTANTIATE_TEST_SUITE_P(
    StreamingAllGather,
    StreamingAllGather,
    ::testing::Combine(
        ::testing::Values(1, 4), ::testing::Values(MemoryType::HOST, MemoryType::DEVICE)
    ),
    [](testing::TestParamInfo<StreamingAllGather::ParamType> const& info) {
        return "nthreads_" + std::to_string(std::get<0>(info.param)) + "_mem_type_"
               + (std::get<1>(info.param) == MemoryType::HOST ? "HOST" : "DEVICE");
    }
);

TEST_P(StreamingAllGather, basic) {
    auto mem_type = std::get<1>(GetParam());
    auto comm = GlobalEnvironment->comm_;
    auto allgather = streaming::AllGather(ctx, comm, OpID{0});

    int size = comm->nranks();
    int rank = comm->rank();

    constexpr int n_inserts{100};

    coro::latch latch(n_inserts);
    auto insert = [&](int insertion_id, std::uint64_t sequence) -> coro::task<void> {
        std::vector<int> data(size);
        for (int i = 0; i < size; i++) {
            data[i] = (n_inserts * rank + insertion_id) * size + i;
        }

        auto br = ctx->br();
        auto buf = br->make_buffer(
            br->stream_pool()->get_stream(),
            br->reserve_or_fail(data.size() * sizeof(int), mem_type)
        );
        buf->write_access([&](std::byte* buf_data, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
                buf_data, data.data(), data.size() * sizeof(int), stream
            ));
        });
        // Wait for the copy to complete before the local `data` source goes out of
        // scope.
        buf->latest_write_event().host_wait();
        auto meta = std::make_unique<std::vector<std::uint8_t>>(sizeof(int));
        std::memcpy(meta->data(), &size, sizeof(int));
        allgather.insert(sequence, PackedData{std::move(meta), std::move(buf)});
        latch.count_down();
        co_return;
    };
    auto insert_finished = [&]() -> coro::task<void> {
        co_await latch;
        allgather.insert_finished();
    };
    std::vector<int> result(size * size * n_inserts);

    auto extract = [&]() -> coro::task<void> {
        auto data = co_await allgather.extract_all(streaming::AllGather::Ordered::YES);
        std::size_t offset{0};
        for (auto& pd : data) {
            RAPIDSMPF_EXPECTS(
                pd.metadata->size() == sizeof(int), "Invalid metadata buffer size"
            );
            int msize;
            std::memcpy(&msize, pd.metadata->data(), sizeof(int));
            RAPIDSMPF_EXPECTS(msize == size, "Corrupted metadata value");
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
                result.data() + offset, pd.data->data(), pd.data->size, pd.data->stream()
            ));
            offset += msize;
            pd.data->stream().sync();
        }
    };

    std::vector<coro::task<void>> pipeline{};
    // Insertions can all run concurrently.
    for (int i = 0; i < n_inserts; i++) {
        pipeline.push_back(ctx->executor()->schedule(insert(i, i)));
    }
    pipeline.push_back(ctx->executor()->schedule(insert_finished()));
    pipeline.push_back(ctx->executor()->schedule(extract()));
    streaming::run_actor_network(std::move(pipeline));
    auto expected = iota_vector<int>(size * size * n_inserts);
    EXPECT_EQ(expected, result);
}

TEST_P(StreamingAllGather, concurrent_wait) {
    auto comm = GlobalEnvironment->comm_;
    auto allgather = streaming::AllGather(ctx, comm, OpID{0});
    std::atomic<int> num_waited{0};
    std::size_t num_extracted{1};

    auto waiter = [&]() -> coro::task<void> {
        co_await allgather.wait();
        num_waited.fetch_add(1);
    };
    auto finisher = [&]() -> coro::task<void> {
        allgather.insert_finished();
        co_return;
    };
    auto extract = [&]() -> coro::task<void> {
        auto data = co_await allgather.extract_all(streaming::AllGather::Ordered::YES);
        num_extracted = data.size();
    };

    // The finisher may run before the waiters suspend, in which case they find the
    // event already set. Both orders are valid.
    // Not complete before this rank called `insert_finished()`.
    EXPECT_FALSE(allgather.is_complete());
    std::vector<coro::task<void>> pipeline{};
    pipeline.push_back(ctx->executor()->schedule(waiter()));
    pipeline.push_back(ctx->executor()->schedule(waiter()));
    pipeline.push_back(ctx->executor()->schedule(extract()));
    pipeline.push_back(ctx->executor()->schedule(finisher()));
    streaming::run_actor_network(std::move(pipeline));
    EXPECT_TRUE(allgather.is_complete());
    EXPECT_EQ(num_waited.load(), 2);
    EXPECT_EQ(num_extracted, 0);

    // Awaiting a completed allgather returns immediately.
    coro::sync_wait(allgather.wait());
}

TEST_P(StreamingAllGather, streaming_actor) {
    auto mem_type = std::get<1>(GetParam());

    auto ch_in = ctx->create_channel();
    auto ch_out = ctx->create_channel();

    auto comm = GlobalEnvironment->comm_;
    int size = comm->nranks();
    int rank = comm->rank();

    constexpr int n_inserts{100};
    std::vector<streaming::Message> input_messages;
    for (int insertion_id = 0; insertion_id < n_inserts; insertion_id++) {
        std::vector<int> data(size);
        for (int i = 0; i < size; i++) {
            data[i] = (n_inserts * rank + insertion_id) * size + i;
        }

        auto br = ctx->br();
        auto buf = br->make_buffer(
            br->stream_pool()->get_stream(),
            br->reserve_or_fail(data.size() * sizeof(int), mem_type)
        );
        buf->write_access([&](std::byte* buf_data, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
                buf_data, data.data(), data.size() * sizeof(int), stream
            ));
        });
        // Wait for the copy to complete before the local `data` source goes out of
        // scope.
        buf->latest_write_event().host_wait();
        auto meta = std::make_unique<std::vector<std::uint8_t>>(sizeof(int));
        std::memcpy(meta->data(), &size, sizeof(int));
        input_messages.emplace_back(
            streaming::to_message(
                insertion_id,
                std::make_unique<PackedData>(std::move(meta), std::move(buf))
            )
        );
    }
    std::vector<streaming::Message> output_messages;
    std::vector<coro::task<void>> pipeline{};
    pipeline.push_back(ctx->executor()->schedule(
        streaming::actor::push_to_channel(ctx, ch_in, std::move(input_messages))
    ));
    pipeline.push_back(ctx->executor()->schedule(
        streaming::actor::allgather(ctx, comm, ch_in, ch_out, OpID{0})
    ));
    pipeline.push_back(ctx->executor()->schedule(
        streaming::actor::pull_from_channel(ctx, ch_out, output_messages)
    ));
    streaming::run_actor_network(std::move(pipeline));
    std::vector<int> actual(size * size * n_inserts);
    std::size_t offset{0};
    for (auto& msg : output_messages) {
        auto pd = msg.release<PackedData>();
        RAPIDSMPF_EXPECTS(
            pd.metadata->size() == sizeof(int), "Invalid metadata buffer size"
        );
        int msize;
        std::memcpy(&msize, pd.metadata->data(), sizeof(int));
        RAPIDSMPF_EXPECTS(msize == size, "Corrupted metadata value");
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
            actual.data() + offset, pd.data->data(), pd.data->size, pd.stream()
        ));
        offset += msize;
        pd.stream().sync();
    }
    auto expected = iota_vector<int>(size * size * n_inserts);
    EXPECT_EQ(expected, actual);
}

TEST_P(StreamingAllGather, progress_error_is_rethrown) {
    auto comm = std::make_shared<FakeCommunicator>(
        GlobalEnvironment->comm_, FakeCommunicator::Mode::FailAll
    );
    streaming::AllGather op(ctx, comm, OpID{0});
    // Awaiting completion does not hang: the failure wakes up the awaiters, which
    // rethrow it, every time. Without `insert_finished()`, which rejects the call once
    // the operation failed.
    for (int i = 0; i < 2; ++i) {
        EXPECT_THAT([&] { coro::sync_wait(op.wait()); }, ThrowsInjectedFailure());
    }
    // A failed allgather is complete, so that it may be destroyed.
    EXPECT_TRUE(op.is_complete());
}
