/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/coll/sparse_alltoall.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill_manager.hpp>

#include "environment.hpp"
#include "fake_communicator.hpp"
#include "utils.hpp"

extern Environment* GlobalEnvironment;

namespace {

std::pair<std::vector<rapidsmpf::Rank>, std::vector<rapidsmpf::Rank>> ring_peers(
    std::shared_ptr<rapidsmpf::Communicator> const& comm
) {
    if (comm->nranks() == 1) {
        return {{}, {}};
    }
    auto const rank = comm->rank();
    auto const nranks = comm->nranks();
    return {
        {static_cast<rapidsmpf::Rank>((rank + nranks - 1) % nranks)},
        {static_cast<rapidsmpf::Rank>((rank + 1) % nranks)}
    };
}

void CUDART_CB sleep_on_stream(void* user_data) {
    auto* delay = static_cast<std::chrono::milliseconds*>(user_data);
    std::this_thread::sleep_for(*delay);
    delete delay;
}

rapidsmpf::PackedData make_payload(
    int metadata_value,
    int payload_value,
    rapidsmpf::MemoryType mem_type,
    rapidsmpf::BufferResource& br,
    cuda::stream_ref stream
) {
    auto metadata = std::make_unique<std::vector<std::uint8_t>>(sizeof(int));
    std::memcpy(metadata->data(), &metadata_value, sizeof(int));

    auto data = br.make_buffer(stream, br.reserve_or_fail(sizeof(int), mem_type));
    data->write_access([&](std::byte* ptr, cuda::stream_ref op_stream) {
        if (mem_type == rapidsmpf::MemoryType::DEVICE) {
            RAPIDSMPF_CUDA_TRY(
                rapidsmpf::cuda_memcpy_async(
                    ptr, &payload_value, sizeof(payload_value), op_stream
                )
            );
        } else {
            std::memcpy(ptr, &payload_value, sizeof(payload_value));
        }
    });
    // Wait for the copy to complete before the local `data` source goes out of
    // scope.
    data->latest_write_event().host_wait();
    return {std::move(metadata), std::move(data)};
}

int decode_metadata(rapidsmpf::PackedData const& packed_data) {
    int result;
    std::memcpy(&result, packed_data.metadata->data(), sizeof(result));
    return result;
}

int decode_payload(rapidsmpf::PackedData const& packed_data) {
    int result = -1;
    if (packed_data.data->mem_type() == rapidsmpf::MemoryType::DEVICE) {
        RAPIDSMPF_CUDA_TRY(
            rapidsmpf::cuda_memcpy_async(
                &result,
                packed_data.data->data(),
                sizeof(result),
                packed_data.data->stream()
            )
        );
        packed_data.data->stream().sync();
    } else {
        std::memcpy(&result, packed_data.data->data(), sizeof(result));
    }
    return result;
}

}  // namespace

class SparseAlltoallTest : public ::testing::Test {
  protected:
    void SetUp() override {
        br = rapidsmpf::BufferResource::create(rmm::mr::cuda_memory_resource{});
    }

    std::shared_ptr<rapidsmpf::BufferResource> br;
};

TEST_F(SparseAlltoallTest, progress_error_is_rethrown) {
    auto comm = std::make_shared<FakeCommunicator>(
        GlobalEnvironment->comm_, FakeCommunicator::Mode::FailWithInFlight
    );
    auto const state = comm->state();
    std::atomic<int> callback_count{0};
    {
        rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), {1}, {1}, [&]() {
            ++callback_count;
        });
        exchange.insert_finished();
        // The error is rethrown by every call, not only the first one.
        for (int i = 0; i < 2; ++i) {
            EXPECT_THAT(
                [&] { exchange.wait(std::chrono::seconds{30}); }, ThrowsInjectedFailure()
            );
        }
        EXPECT_THAT([&] { std::ignore = exchange.extract(1); }, ThrowsInjectedFailure());
        // The finished callback is invoked on failure, to wake up asynchronous waiters.
        EXPECT_TRUE(eventually([&] { return callback_count.load() > 0; }));
        EXPECT_EQ(callback_count.load(), 1);
        // A caller driven by the callback learns of the failure from `wait`, which
        // returns immediately.
        EXPECT_THAT(
            [&] { exchange.wait(std::chrono::milliseconds{0}); }, ThrowsInjectedFailure()
        );
    }
    // The failed collective is destroyed, but not its in-flight communication, which
    // is kept alive by the communicator. The communicator is aborted, since that
    // communication may still match later messages.
    EXPECT_GT(state->live.load(), 0);
    EXPECT_EQ(state->freed_in_flight.load(), 0);
    EXPECT_TRUE(comm->is_aborted());
    comm->complete_futures();
    comm.reset();
    EXPECT_EQ(state->live.load(), 0);
}

TEST_F(SparseAlltoallTest, validate_constructor) {
    auto const& comm = GlobalEnvironment->comm_;
    auto const self = comm->rank();
    auto const size = comm->nranks();
    EXPECT_THROW(
        std::ignore = rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {self}, {}),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {size}, {}),
        std::out_of_range
    );
    EXPECT_THROW(
        std::ignore = rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {}, {self}),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {}, {size}),
        std::out_of_range
    );
    EXPECT_THROW(
        std::ignore =
            rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {self, self}, {self}),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore =
            rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {self}, {self, self}),
        std::invalid_argument
    );
    if (comm->nranks() > 1) {
        auto peer = (self + 1) % size;
        EXPECT_THROW(
            std::ignore =
                rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {peer, peer}, {}),
            std::invalid_argument
        );
        EXPECT_THROW(
            std::ignore =
                rapidsmpf::coll::SparseAlltoall(comm, 0, br.get(), {}, {peer, peer}),
            std::invalid_argument
        );
    }
}

class SparseAlltoallMemoryTest
    : public SparseAlltoallTest,
      public ::testing::WithParamInterface<std::tuple<rapidsmpf::MemoryType, bool>> {};

INSTANTIATE_TEST_SUITE_P(
    SparseAlltoall,
    SparseAlltoallMemoryTest,
    ::testing::Combine(
        ::testing::Values(rapidsmpf::MemoryType::HOST, rapidsmpf::MemoryType::DEVICE),
        ::testing::Bool()
    ),
    [](auto const& info) {
        return std::string(
                   std::get<0>(info.param) == rapidsmpf::MemoryType::HOST ? "host"
                                                                          : "device"
               )
               + (std::get<1>(info.param) ? "_with_self" : "_remote");
    }
);

TEST_P(SparseAlltoallMemoryTest, basic_ring_exchange) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = ring_peers(comm);
    if (std::get<1>(GetParam())) {
        srcs.push_back(comm->rank());
        dsts.push_back(comm->rank());
    }
    int callback_count{0};
    std::mutex mutex;
    std::condition_variable cv;
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts, [&]() {
        {
            std::lock_guard lk{mutex};
            callback_count++;
        }
        cv.notify_one();
    });

    auto const mem_type = std::get<0>(GetParam());
    for (auto dst : dsts) {
        for (int i = 0; i < 3; ++i) {
            exchange.insert(
                dst,
                make_payload(
                    comm->rank() * 10 + i,
                    comm->rank() * 100 + i,
                    mem_type,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
    }
    exchange.insert_finished();
    {
        std::unique_lock lk{mutex};
        cv.wait_for(lk, std::chrono::seconds{30}, [&]() { return callback_count > 0; });
    }
    EXPECT_EQ(callback_count, 1);
    for (auto src : srcs) {
        auto received = exchange.extract(src);
        ASSERT_EQ(received.size(), 3);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(decode_metadata(received[i]), src * 10 + i);
            EXPECT_EQ(decode_payload(received[i]), src * 100 + i);
        }
    }
}

// Exercise the same behavior with remote peers and with only local data.
class SparseAlltoallPeerTest : public SparseAlltoallTest,
                               public ::testing::WithParamInterface<bool> {
  protected:
    auto peers(std::shared_ptr<rapidsmpf::Communicator> const& comm) {
        return GetParam()
                   ? std::pair<
                         std::vector<rapidsmpf::Rank>,
                         std::vector<rapidsmpf::Rank>>{{comm->rank()}, {comm->rank()}}
                   : ring_peers(comm);
    }
};

INSTANTIATE_TEST_SUITE_P(
    SparseAlltoall, SparseAlltoallPeerTest, ::testing::Bool(), [](auto const& info) {
        return info.param ? "self" : "remote";
    }
);

TEST_P(SparseAlltoallPeerTest, inserts_disk_backed_data) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = peers(comm);
    TempDir temp_dir;
    auto disk_br = create_br(temp_dir.path());
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, disk_br.get(), srcs, dsts);

    if (!dsts.empty()) {
        for (int i = 0; i < 3; ++i) {
            exchange.insert(
                dsts.front(),
                move_to_disk(
                    make_payload(
                        comm->rank() * 10 + i,
                        comm->rank() * 100 + i,
                        rapidsmpf::MemoryType::DEVICE,
                        *disk_br,
                        disk_br->stream_pool()->get_stream()
                    ),
                    *disk_br
                )
            );
        }
    }
    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});
    if (!srcs.empty()) {
        auto const src = srcs.front();
        auto received = exchange.extract(src);
        ASSERT_EQ(received.size(), 3);
        for (int i = 0; i < 3; ++i) {
            if (GetParam()) {
                EXPECT_EQ(received[i].data->mem_type(), rapidsmpf::MemoryType::DISK);
                received[i].data = disk_br->ensure_memory_type(
                    std::move(received[i].data), std::array{rapidsmpf::MemoryType::HOST}
                );
            }
            EXPECT_EQ(decode_metadata(received[i]), src * 10 + i);
            EXPECT_EQ(decode_payload(received[i]), src * 100 + i);
        }
    }
}

// Retained chunks can spill to host memory without corrupting their contents.
TEST_P(SparseAlltoallPeerTest, spill_ready_chunks) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = peers(comm);
    constexpr int n_messages = 3;

    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);
    if (!dsts.empty()) {
        for (int i = 0; i < n_messages; ++i) {
            exchange.insert(
                dsts.front(),
                make_payload(
                    comm->rank() * 10 + i,
                    comm->rank() * 100 + i,
                    rapidsmpf::MemoryType::DEVICE,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
    }
    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});

    // Ask for more than is available, so everything spillable is spilled.
    auto const spilled =
        br->spill_manager().spill(1 << 20, rapidsmpf::MemoryType::DEVICE);
    if (srcs.empty()) {
        EXPECT_EQ(spilled, 0);
        return;
    }
    // The received chunks must all have been (and only be) device resident before.
    EXPECT_EQ(spilled, n_messages * sizeof(int));

    auto const src = srcs.front();
    auto received = exchange.extract(src);
    ASSERT_EQ(received.size(), n_messages);
    for (int i = 0; i < n_messages; ++i) {
        EXPECT_EQ(received[i].data->mem_type(), rapidsmpf::MemoryType::HOST);
        EXPECT_EQ(decode_metadata(received[i]), src * 10 + i);
        EXPECT_EQ(decode_payload(received[i]), src * 100 + i);
    }
}

TEST_P(SparseAlltoallPeerTest, payload_statistics) {
    auto const& comm = GlobalEnvironment->comm_;
    ClearedStatistics statistics{comm->progress_thread()->statistics()};
    auto [srcs, dsts] = peers(comm);
    constexpr int n_messages = 3;

    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);
    if (!dsts.empty()) {
        for (int i = 0; i < n_messages; ++i) {
            exchange.insert(
                dsts.front(),
                make_payload(
                    i,
                    comm->rank() * 100 + i,
                    rapidsmpf::MemoryType::HOST,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
    }
    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});

    if (GetParam() || comm->nranks() == 1) {
        EXPECT_THROW(
            statistics->get_stat("sparsealltoall-payload-send"), std::out_of_range
        );
        EXPECT_THROW(
            statistics->get_stat("sparsealltoall-payload-recv"), std::out_of_range
        );
    } else {
        auto const expected_bytes = n_messages * sizeof(int);
        auto const send = statistics->get_stat("sparsealltoall-payload-send");
        auto const recv = statistics->get_stat("sparsealltoall-payload-recv");
        EXPECT_EQ(send.count(), n_messages);
        EXPECT_EQ(send.value(), expected_bytes);
        EXPECT_EQ(send.max(), sizeof(int));
        EXPECT_EQ(recv.count(), n_messages);
        EXPECT_EQ(recv.value(), expected_bytes);
        EXPECT_EQ(recv.max(), sizeof(int));
    }
}

TEST_F(SparseAlltoallTest, zero_message_edge_and_callback) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = ring_peers(comm);
    int callback_count{0};
    std::mutex mutex;
    std::condition_variable cv;

    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts, [&]() {
        {
            std::lock_guard lk{mutex};
            callback_count++;
        }
        cv.notify_one();
    });
    exchange.insert_finished();
    {
        std::unique_lock lk{mutex};
        cv.wait_for(lk, std::chrono::seconds{30}, [&]() { return callback_count > 0; });
    }
    EXPECT_EQ(callback_count, 1);
    if (!srcs.empty()) {
        auto received = exchange.extract(srcs.front());
        EXPECT_TRUE(received.empty());
    }
}

TEST_F(SparseAlltoallTest, asymmetric_peer_sets) {
    auto const& comm = GlobalEnvironment->comm_;
    if (comm->nranks() < 3) {
        GTEST_SKIP() << "requires at least 3 ranks";
    }

    std::vector<rapidsmpf::Rank> srcs;
    std::vector<rapidsmpf::Rank> dsts;
    switch (comm->rank()) {
    case 0:
        srcs = {2};
        dsts = {1, 2};
        break;
    case 1:
        srcs = {0};
        dsts = {2};
        break;
    case 2:
        srcs = {0, 1};
        dsts = {0};
        break;
    default:
        srcs = {};
        dsts = {};
        break;
    }

    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);
    for (auto dst : dsts) {
        exchange.insert(
            dst,
            make_payload(
                comm->rank() * 10 + dst,
                comm->rank() * 100 + dst,
                rapidsmpf::MemoryType::DEVICE,
                *br,
                br->stream_pool()->get_stream()
            )
        );
    }

    exchange.insert_finished();
    if (!dsts.empty()) {
        EXPECT_THROW(
            exchange.insert(
                dsts.front(),
                make_payload(
                    1,
                    1,
                    rapidsmpf::MemoryType::HOST,
                    *br,
                    br->stream_pool()->get_stream()
                )
            ),
            std::logic_error
        );
    }
    exchange.wait(std::chrono::seconds{30});

    for (auto src : srcs) {
        auto received = exchange.extract(src);
        ASSERT_EQ(received.size(), 1);
        EXPECT_EQ(decode_metadata(received.front()), src * 10 + comm->rank());
        EXPECT_EQ(decode_payload(received.front()), src * 100 + comm->rank());
    }
    EXPECT_THROW(std::ignore = exchange.extract(comm->rank()), std::logic_error);
}

TEST_F(SparseAlltoallTest, ordered_by_sender_insertion_with_stream_reordering) {
    auto const& comm = GlobalEnvironment->comm_;
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "requires at least 2 ranks";
    }

    auto [srcs, dsts] = ring_peers(comm);
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);

    cuda::stream_ref const delayed_stream = br->stream_pool()->get_stream(1);
    cuda::stream_ref const fast_stream = br->stream_pool()->get_stream(2);
    RAPIDSMPF_CUDA_TRY(cudaLaunchHostFunc(
        delayed_stream.get(), sleep_on_stream, new std::chrono::milliseconds(100)
    ));

    exchange.insert(
        dsts.front(),
        make_payload(
            comm->rank() * 10,
            comm->rank() * 100,
            rapidsmpf::MemoryType::DEVICE,
            *br,
            delayed_stream
        )
    );
    exchange.insert(
        dsts.front(),
        make_payload(
            comm->rank() * 10 + 1,
            comm->rank() * 100 + 1,
            rapidsmpf::MemoryType::DEVICE,
            *br,
            fast_stream
        )
    );

    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});

    auto received = exchange.extract(srcs.front());
    ASSERT_EQ(received.size(), 2);
    auto const src = srcs.front();
    EXPECT_EQ(decode_metadata(received[0]), src * 10);
    EXPECT_EQ(decode_payload(received[0]), src * 100);
    EXPECT_EQ(decode_metadata(received[1]), src * 10 + 1);
    EXPECT_EQ(decode_payload(received[1]), src * 100 + 1);
}

TEST_P(SparseAlltoallPeerTest, concurrent_insertions) {
    auto const& comm = GlobalEnvironment->comm_;
    if (!GetParam() && comm->nranks() < 2) {
        GTEST_SKIP() << "requires at least 2 ranks";
    }

    auto [srcs, dsts] = peers(comm);
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);

    constexpr int num_threads = 4;
    constexpr int messages_per_thread = 16;
    constexpr int total_messages = num_threads * messages_per_thread;

    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    auto const dst = dsts.front();
    for (int thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
        threads.emplace_back([&, thread_idx]() {
            for (int i = 0; i < messages_per_thread; ++i) {
                auto const sequence = thread_idx * messages_per_thread + i;
                exchange.insert(
                    dst,
                    make_payload(
                        sequence,
                        comm->rank() * total_messages + sequence,
                        rapidsmpf::MemoryType::HOST,
                        *br,
                        br->stream_pool()->get_stream()
                    )
                );
            }
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});

    auto received = exchange.extract(srcs.front());
    ASSERT_EQ(received.size(), total_messages);

    std::ranges::sort(received, std::less{}, &decode_metadata);

    auto const src = srcs.front();
    for (int i = 0; i < total_messages; ++i) {
        EXPECT_EQ(decode_metadata(received[i]), i);
        EXPECT_EQ(decode_payload(received[i]), src * total_messages + i);
    }
}

TEST_F(SparseAlltoallTest, invalid_usage) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = ring_peers(comm);
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);

    EXPECT_THROW(
        exchange.insert(
            comm->rank(),
            make_payload(
                1, 2, rapidsmpf::MemoryType::DEVICE, *br, br->stream_pool()->get_stream()
            )
        ),
        std::logic_error
    );

    if (!srcs.empty()) {
        EXPECT_THROW(std::ignore = exchange.extract(srcs.front()), std::logic_error);
    }
    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});
    if (!srcs.empty()) {
        EXPECT_THROW(std::ignore = exchange.extract(comm->rank()), std::logic_error);
        std::ignore = exchange.extract(srcs.front());
        EXPECT_TRUE(exchange.extract(srcs.front()).empty());
    }
}

TEST_P(SparseAlltoallPeerTest, tag_reuse_after_wait) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = peers(comm);

    for (int iteration = 0; iteration < 2; ++iteration) {
        rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), srcs, dsts);
        if (!dsts.empty()) {
            exchange.insert(
                dsts.front(),
                make_payload(
                    iteration,
                    comm->rank() * 1000 + iteration,
                    rapidsmpf::MemoryType::DEVICE,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
        exchange.insert_finished();
        exchange.wait(std::chrono::seconds{30});
        if (!srcs.empty()) {
            auto received = exchange.extract(srcs.front());
            ASSERT_EQ(received.size(), 1);
            EXPECT_EQ(decode_metadata(received.front()), iteration);
            EXPECT_EQ(decode_payload(received.front()), srcs.front() * 1000 + iteration);
        }
    }
}

TEST_F(SparseAlltoallTest, simultaneous_different_tags) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = ring_peers(comm);
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "requires at least 2 ranks";
    }

    rapidsmpf::coll::SparseAlltoall exchange0(comm, 0, br.get(), srcs, dsts);
    rapidsmpf::coll::SparseAlltoall exchange1(comm, 1, br.get(), srcs, dsts);

    if (!dsts.empty()) {
        auto const dst = dsts.front();
        for (int i = 0; i < 2; ++i) {
            exchange0.insert(
                dst,
                make_payload(
                    100 + i,
                    comm->rank() * 1000 + 100 + i,
                    rapidsmpf::MemoryType::DEVICE,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
            exchange1.insert(
                dst,
                make_payload(
                    200 + i,
                    comm->rank() * 1000 + 200 + i,
                    rapidsmpf::MemoryType::DEVICE,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
    }

    exchange0.insert_finished();
    exchange1.insert_finished();
    exchange0.wait(std::chrono::seconds{30});
    exchange1.wait(std::chrono::seconds{30});

    if (!srcs.empty()) {
        auto const src = srcs.front();
        auto received0 = exchange0.extract(src);
        auto received1 = exchange1.extract(src);
        ASSERT_EQ(received0.size(), 2);
        ASSERT_EQ(received1.size(), 2);
        for (int i = 0; i < 2; ++i) {
            EXPECT_EQ(decode_metadata(received0[i]), 100 + i);
            EXPECT_EQ(decode_payload(received0[i]), src * 1000 + 100 + i);
            EXPECT_EQ(decode_metadata(received1[i]), 200 + i);
            EXPECT_EQ(decode_payload(received1[i]), src * 1000 + 200 + i);
        }
    }
}

// The reservations made by a SparseAlltoall carry the context it was constructed with:
// the receive buffers allocated by the progress thread and the spill of received chunks.
TEST_P(SparseAlltoallPeerTest, reservation_context_is_recorded) {
    auto const context = rapidsmpf::ReservationContextCreator{}.create();
    constexpr int n_messages = 3;
    auto const& comm = GlobalEnvironment->comm_;
    if (!GetParam() && comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    auto [srcs, dsts] = peers(comm);

    // Generate the payloads first, since `make_payload()` makes its own reservations
    // without a context.
    std::vector<rapidsmpf::PackedData> payloads;
    for (int i = 0; i < n_messages; ++i) {
        payloads.push_back(make_payload(
            comm->rank() * 10 + i,
            comm->rank() * 100 + i,
            rapidsmpf::MemoryType::DEVICE,
            *br,
            br->stream_pool()->get_stream()
        ));
    }

    br->start_memory_event_recording();
    {
        rapidsmpf::coll::SparseAlltoall exchange(
            comm, 0, br.get(), srcs, dsts, nullptr, context
        );
        for (auto& payload : payloads) {
            exchange.insert(dsts.front(), std::move(payload));
        }
        exchange.insert_finished();
        exchange.wait(std::chrono::seconds{30});
        EXPECT_EQ(
            br->spill_manager().spill(1 << 20, rapidsmpf::MemoryType::DEVICE),
            n_messages * sizeof(int)
        );
        EXPECT_EQ(exchange.extract(srcs.front()).size(), n_messages);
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

    EXPECT_EQ(batch.dropped_spill_event_count, 0);
    std::uint64_t spilled_bytes = 0;
    for (auto const& event : batch.spill_events) {
        EXPECT_EQ(event.reason, rapidsmpf::SpillReason::UNKNOWN);
        EXPECT_EQ(event.owner, context);
        EXPECT_EQ(event.source_type, rapidsmpf::MemoryType::DEVICE);
        spilled_bytes += event.bytes;
    }
    EXPECT_EQ(spilled_bytes, n_messages * sizeof(int));
}

TEST_F(SparseAlltoallTest, forces_receive_allocations_without_memory) {
    auto const& comm = GlobalEnvironment->comm_;
    auto [srcs, dsts] = ring_peers(comm);
    // No device or host memory is available, so every receive allocation has to wait
    // for the timeout and is then forced by overbooking host memory.
    auto full_br = rapidsmpf::BufferResource::create(
        rmm::mr::cuda_memory_resource{},
        rapidsmpf::PinnedMemoryDisabled,
        {{rapidsmpf::MemoryType::DEVICE, 0}, {rapidsmpf::MemoryType::HOST, 0}},
        std::nullopt,
        std::make_shared<rapidsmpf::StreamPool>(1),
        rapidsmpf::Statistics::disabled(),
        std::nullopt,
        std::chrono::milliseconds{1}
    );
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, full_br.get(), srcs, dsts);
    if (!dsts.empty()) {
        for (int i = 0; i < 3; ++i) {
            exchange.insert(
                dsts.front(),
                make_payload(
                    comm->rank() * 10 + i,
                    comm->rank() * 100 + i,
                    rapidsmpf::MemoryType::DEVICE,
                    *br,
                    br->stream_pool()->get_stream()
                )
            );
        }
    }
    exchange.insert_finished();
    exchange.wait(std::chrono::seconds{30});
    if (!srcs.empty()) {
        auto received = exchange.extract(srcs.front());
        ASSERT_EQ(received.size(), 3);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(received[i].data->mem_type(), rapidsmpf::MemoryType::HOST);
            EXPECT_EQ(decode_metadata(received[i]), srcs.front() * 10 + i);
            EXPECT_EQ(decode_payload(received[i]), srcs.front() * 100 + i);
        }
    }
}

TEST_F(SparseAlltoallTest, self_extract_with_pending_writes) {
    auto const& comm = GlobalEnvironment->comm_;
    auto const self = comm->rank();
    rapidsmpf::coll::SparseAlltoall exchange(comm, 0, br.get(), {self}, {self});
    auto first = make_payload(
        0, 1, rapidsmpf::MemoryType::DEVICE, *br, br->stream_pool()->get_stream(1)
    );
    auto second = make_payload(
        1, 2, rapidsmpf::MemoryType::DEVICE, *br, br->stream_pool()->get_stream(2)
    );
    std::vector<rapidsmpf::PackedData> received;
    {
        StreamBlocker blocker{first.data->stream()};
        first.data->write_access([](std::byte* ptr, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(cudaMemsetAsync(ptr, 0, sizeof(int), stream.get()));
        });
        EXPECT_FALSE(first.data->is_latest_write_done());
        exchange.insert(self, std::move(first));
        exchange.insert(self, std::move(second));
        EXPECT_THROW(std::ignore = exchange.extract(self), std::logic_error);
        exchange.insert_finished();
        exchange.wait(std::chrono::seconds{30});
        received = exchange.extract(self);
        EXPECT_EQ(received.size(), 2);
        if (received.size() == 2) {
            // Local extraction preserves stream ordering without waiting for the write.
            EXPECT_FALSE(received[0].data->is_latest_write_done());
            EXPECT_EQ(decode_metadata(received[0]), 0);
            EXPECT_EQ(decode_metadata(received[1]), 1);
        }
    }
    ASSERT_EQ(received.size(), 2);
    EXPECT_EQ(decode_payload(received[0]), 0);
    EXPECT_EQ(decode_payload(received[1]), 2);
    EXPECT_TRUE(exchange.extract(self).empty());
    EXPECT_THROW(
        exchange.insert(
            self,
            make_payload(
                2, 3, rapidsmpf::MemoryType::HOST, *br, br->stream_pool()->get_stream()
            )
        ),
        std::logic_error
    );
}

TEST_F(SparseAlltoallTest, self_empty_and_unextracted_cleanup) {
    auto const& comm = GlobalEnvironment->comm_;
    auto const self = comm->rank();
    auto const available = br->memory_available(rapidsmpf::MemoryType::DEVICE);
    for (int n_messages : {0, 3}) {
        std::atomic<int> callbacks{0};
        {
            rapidsmpf::coll::SparseAlltoall exchange(
                comm, 0, br.get(), {self}, {self}, [&] { ++callbacks; }
            );
            for (int i = 0; i < n_messages; ++i) {
                exchange.insert(
                    self,
                    make_payload(
                        i,
                        i,
                        rapidsmpf::MemoryType::DEVICE,
                        *br,
                        br->stream_pool()->get_stream()
                    )
                );
            }
            exchange.insert_finished();
            exchange.wait(std::chrono::seconds{30});
            EXPECT_TRUE(eventually([&] { return callbacks.load() == 1; }));
            if (n_messages == 0) {
                EXPECT_TRUE(exchange.extract(self).empty());
            }
        }
        EXPECT_EQ(callbacks.load(), 1);
        EXPECT_EQ(br->memory_available(rapidsmpf::MemoryType::DEVICE), available);
    }
}
