/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/disk_handoff.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/rank_topology.hpp>
#include <rapidsmpf/statistics.hpp>

#include "environment.hpp"
#include "utils.hpp"

using namespace rapidsmpf;
using namespace rapidsmpf::communicator;

using AllocationMode = MetadataPayloadExchange::AllocationMode;
using AllocateBufferFn = MetadataPayloadExchange::AllocateBufferFn;
using ReceiveBufferPolicy = MetadataPayloadExchange::ReceiveBufferPolicy;
using OnForcedReceiveFn = MetadataPayloadExchange::OnForcedReceiveFn;

class MetadataPayloadExchangeTest : public ::testing::Test {
  protected:
    void SetUp() override {
        comm = GlobalEnvironment->comm_.get();
        exchange_comm = GlobalEnvironment->comm_;
        mr = std::make_unique<rmm::mr::cuda_memory_resource>();
        br = BufferResource::create(*mr);
        stream = cuda::stream_ref{cudaStreamLegacy};

        reset_exchange(
            [this](BufferResource*, std::size_t size, AllocationMode) {
                return allocate_receive_buffer(size);
            },
            std::chrono::hours{1}
        );

        GlobalEnvironment->barrier();
    }

    /// Replace the exchange under test with one using the given allocation settings.
    void reset_exchange(
        AllocateBufferFn allocate_fn,
        Duration allocation_timeout,
        OpID op_id = OpID{42},
        BufferResource* exchange_br = nullptr,
        std::optional<std::vector<Rank>> peers = std::nullopt,
        OnForcedReceiveFn on_forced_receive = MoveForcedReceiveToDisk{}
    ) {
        finish_and_wait();
        comm_interface = std::make_unique<TagMetadataPayloadExchange>(
            exchange_comm,
            op_id,
            peers.value_or(all_remote_ranks(*exchange_comm)),
            ReceiveBufferPolicy{std::move(allocate_fn), std::move(on_forced_receive)},
            allocation_timeout,
            exchange_br != nullptr ? exchange_br : br.get()
        );
    }

    /// Finish the exchange under test, if any, and progress it until it is idle.
    void finish_and_wait() {
        if (comm_interface == nullptr) {
            return;
        }
        comm_interface->finish();
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (!comm_interface->is_idle() && Clock::now() < deadline) {
            comm_interface->progress();
            EXPECT_TRUE(comm_interface->recv().empty()) << "uncollected received message";
            EXPECT_TRUE(comm_interface->release_sent().empty())
                << "uncollected sent message";
            std::this_thread::yield();
        }
        EXPECT_TRUE(comm_interface->is_idle()) << "the exchange did not become idle";
    }

    /// Progress until @p n messages have been received.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> receive(
        std::size_t n
    ) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        while (ret.size() < n) {
            comm_interface->progress();
            std::ranges::move(comm_interface->recv(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    /// Send @p n messages of @p data_size bytes to the next rank, message `i` with
    /// metadata `{i}`, and progress until @p n messages have been received or a
    /// deadline passes.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> send_and_receive(
        int n, std::size_t data_size
    ) {
        Rank const next_rank = (comm->rank() + 1) % comm->nranks();
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
        for (int i = 0; i < n; ++i) {
            messages.push_back(
                create_test_message(next_rank, {static_cast<std::uint8_t>(i)}, data_size)
            );
        }
        comm_interface->send(std::move(messages));
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (ret.size() < safe_cast<std::size_t>(n) && Clock::now() < deadline) {
            comm_interface->progress();
            std::ranges::move(comm_interface->recv(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    /// Progress until @p n retained messages have been released, or a deadline passes.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> release_sent(
        std::size_t n
    ) {
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> ret;
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        while (ret.size() < n && Clock::now() < deadline) {
            comm_interface->progress();
            std::ranges::move(comm_interface->release_sent(), std::back_inserter(ret));
            std::this_thread::yield();
        }
        return ret;
    }

    /// The outcome of `force_receive_until_progress_throws()` on this rank.
    struct ForcedReceiveThrowResult {
        /// Whether this rank received the forced message.
        bool is_receiver{false};
        /// The message of the exception thrown by `progress()` on the receiver, or
        /// `std::nullopt` if nothing was thrown within the deadline.
        std::optional<std::string> what;
    };

    /// Send one message from rank 0 to rank 1, whose receive buffer is forced and
    /// handled by the given `on_forced_receive`, and progress rank 1 until `progress()`
    /// throws an `Exception`.
    ///
    /// The exchange is one-directional, so no rank stops progressing while another
    /// still depends on it: rank 0 progresses until its send has completed, while rank
    /// 1 progresses until it throws, and then keeps progressing the communicator until
    /// rank 0 acknowledges that its send has completed. Other ranks take no part. So
    /// nothing is in flight when the exchanges are destroyed. As a
    /// safety net, the exchanges use a communicator of their own, since destroying an
    /// exchange with communication in flight may abort its communicator.
    template <typename Exception>
    ForcedReceiveThrowResult force_receive_until_progress_throws(
        OnForcedReceiveFn on_forced_receive
    ) {
        finish_and_wait();
        comm_interface.reset();
        exchange_comm = GlobalEnvironment->new_comm();
        EXPECT_NE(exchange_comm, nullptr);
        if (exchange_comm == nullptr) {
            return {};
        }
        // The ranks of the new communicator may differ from those of `comm`.
        Rank const rank = exchange_comm->rank();
        constexpr Rank sender = 0;
        constexpr Rank receiver = 1;
        constexpr std::size_t data_size = 64;
        std::vector<Rank> peers;
        if (rank == sender) {
            peers = {receiver};
        } else if (rank == receiver) {
            peers = {sender};
        }

        reset_exchange(
            [&](BufferResource*,
                std::size_t size,
                AllocationMode mode) -> std::unique_ptr<Buffer> {
                if (mode == AllocationMode::MAY_FAIL) {
                    return nullptr;
                }
                return allocate_receive_buffer(size);
            },
            std::chrono::milliseconds{10},
            OpID{43},
            nullptr,
            std::move(peers),
            std::move(on_forced_receive)
        );
        GlobalEnvironment->barrier();

        // The deadlines only exist to avoid a hang, so they are far longer than the
        // expected wait.
        ForcedReceiveThrowResult result{.is_receiver = rank == receiver};
        auto const deadline = Clock::now() + std::chrono::seconds{30};
        // Tells the receiver that the send has completed. Not used by the exchange.
        Tag const ack_tag{OpID{43}, 2};
        auto const progress_until_complete = [&](auto& future) {
            while (!exchange_comm->test(future) && Clock::now() < deadline) {
                std::this_thread::yield();
            }
            EXPECT_TRUE(exchange_comm->test(future)) << "the ack did not complete";
        };
        if (rank == sender) {
            // Retain the message, so its release shows that its payload send has
            // completed, and progress until the metadata send has completed too. The
            // receiver progresses meanwhile, so the send can complete also when it
            // needs the receiver.
            auto message = create_test_message(receiver, {0x01}, data_size);
            comm_interface->send(
                std::make_unique<MetadataPayloadExchange::Message>(
                    receiver,
                    message->release_metadata(),
                    message->release_data(),
                    MetadataPayloadExchange::AfterSend::RETAIN
                )
            );
            std::size_t num_released{0};
            while ((num_released == 0 || !comm_interface->is_idle())
                   && Clock::now() < deadline)
            {
                comm_interface->progress();
                num_released += comm_interface->release_sent().size();
                std::this_thread::yield();
            }
            EXPECT_EQ(num_released, 1);
            EXPECT_TRUE(comm_interface->is_idle()) << "the send did not complete";
            auto ack = exchange_comm->send(
                std::make_unique<std::vector<std::uint8_t>>(1), receiver, ack_tag
            );
            progress_until_complete(ack);
        } else if (rank == receiver) {
            while (!result.what.has_value() && Clock::now() < deadline) {
                try {
                    comm_interface->progress();
                } catch (Exception const& e) {
                    result.what = e.what();
                }
                std::this_thread::yield();
            }
            // The exchange is no longer progressed after the throw, so progress the
            // communicator until the sender has seen its send complete, in case the
            // send still needs the receiver, e.g. for a rendezvous acknowledgement.
            auto ack = exchange_comm->recv_sync_host_data(
                sender, ack_tag, std::make_unique<std::vector<std::uint8_t>>(1)
            );
            progress_until_complete(ack);
        }
        GlobalEnvironment->barrier();
        comm_interface.reset();
        GlobalEnvironment->barrier();
        return result;
    }

    void TearDown() override {
        finish_and_wait();
        GlobalEnvironment->barrier();
    }

    std::unique_ptr<MetadataPayloadExchange::Message> create_test_message(
        Rank peer_rank, std::vector<std::uint8_t> metadata, std::size_t data_size = 0
    ) {
        std::unique_ptr<Buffer> data_buffer = nullptr;
        if (data_size > 0) {
            data_buffer = br->make_buffer(
                stream, br->reserve_or_fail(data_size, MemoryType::DEVICE)
            );
            // Fill with test data
            std::vector<std::uint8_t> test_data(data_size);
            std::iota(test_data.begin(), test_data.end(), 0);
            data_buffer->write_access(
                [&test_data](std::byte* ptr, cuda::stream_ref stream) {
                    RAPIDSMPF_CUDA_TRY(
                        cuda_memcpy_async(ptr, test_data.data(), test_data.size(), stream)
                    );
                }
            );
            data_buffer->stream().sync();
        }

        return std::make_unique<MetadataPayloadExchange::Message>(
            peer_rank, std::move(metadata), std::move(data_buffer)
        );
    }

    /// Create a buffer resource that can spill to disk under @p temp_dir.
    std::shared_ptr<BufferResource> make_disk_br(
        TempDir const& temp_dir,
        std::int64_t disk_limit = std::numeric_limits<std::int64_t>::max(),
        std::shared_ptr<Statistics> statistics = Statistics::disabled()
    ) {
        return BufferResource::create(
            *mr,
            PinnedMemoryDisabled,
            {{MemoryType::DISK, disk_limit}},
            std::nullopt,
            std::make_shared<StreamPool>(1),
            std::move(statistics),
            temp_dir.path()
        );
    }

    /// The receive buffer allocator used by `SetUp()`.
    AllocateBufferFn default_allocate() {
        return [this](BufferResource*, std::size_t size, AllocationMode) {
            return allocate_receive_buffer(size);
        };
    }

    /// Attach a rank topology to @p disk_br and use it for a new exchange that hands
    /// over DISK payloads. Collective.
    void use_disk_handoff(
        BufferResource& disk_br,
        std::optional<std::vector<Rank>> peers = std::nullopt,
        OpID op_id = OpID{42}
    ) {
        create_and_attach_rank_topology(
            GlobalEnvironment->comm_, disk_br.shared_from_this()
        );
        reset_exchange(
            default_allocate(), std::chrono::hours{1}, op_id, &disk_br, std::move(peers)
        );
        comm_interface = with_disk_handoff(std::move(comm_interface), &disk_br);
        GlobalEnvironment->barrier();
    }

    /// Create a message whose payload of @p data_size test bytes is on disk.
    std::unique_ptr<MetadataPayloadExchange::Message> make_disk_message(
        BufferResource& disk_br,
        Rank peer_rank,
        std::vector<std::uint8_t> metadata,
        std::size_t data_size,
        MetadataPayloadExchange::AfterSend after_send =
            MetadataPayloadExchange::AfterSend::DISCARD
    ) {
        auto msg = create_test_message(peer_rank, std::move(metadata), data_size);
        auto reservation = disk_br.reserve_or_fail(data_size, MemoryType::DISK);
        auto on_disk = disk_br.move(msg->release_data(), reservation);
        on_disk->stream().sync();
        return std::make_unique<MetadataPayloadExchange::Message>(
            peer_rank, msg->release_metadata(), std::move(on_disk), after_send
        );
    }

    /// A message with an empty DISK payload.
    std::unique_ptr<MetadataPayloadExchange::Message> make_empty_disk_message(
        BufferResource& disk_br,
        Rank peer_rank,
        std::vector<std::uint8_t> metadata,
        MetadataPayloadExchange::AfterSend after_send =
            MetadataPayloadExchange::AfterSend::DISCARD
    ) {
        auto reservation = disk_br.reserve_or_fail(0, MemoryType::DISK);
        return std::make_unique<MetadataPayloadExchange::Message>(
            peer_rank,
            std::move(metadata),
            disk_br.make_buffer(0, stream, reservation),
            after_send
        );
    }

    /// Check that @p buffer is on disk and holds the test bytes.
    void verify_disk_content(
        BufferResource& disk_br, std::unique_ptr<Buffer> buffer, std::size_t size
    ) {
        ASSERT_NE(buffer, nullptr);
        ASSERT_EQ(buffer->mem_type(), MemoryType::DISK);
        auto reservation = disk_br.reserve_or_fail(size, MemoryType::HOST);
        auto in_memory = disk_br.move(std::move(buffer), reservation);
        in_memory->stream().sync();
        verify_data_content(in_memory.get(), size);
    }

    std::unique_ptr<Buffer> allocate_receive_buffer(std::size_t size) {
        return br->make_buffer(stream, br->reserve_or_fail(size, MemoryType::DEVICE));
    }

    void wait_for_communication_complete() {
        while (!comm_interface->is_idle()) {
            comm_interface->progress();
            std::this_thread::yield();
        }
    }

    void verify_data_content(Buffer const* buffer, std::size_t expected_size) {
        ASSERT_NE(buffer, nullptr);
        EXPECT_EQ(buffer->size, expected_size);

        std::vector<std::uint8_t> received_data(expected_size);
        RAPIDSMPF_CUDA_TRY(
            cuda_memcpy_async(received_data.data(), buffer->data(), expected_size, stream)
        );
        stream.sync();

        for (std::size_t i = 0; i < expected_size; ++i) {
            EXPECT_EQ(received_data[i], static_cast<std::uint8_t>(i % 256));
        }
    }

    Communicator* comm;
    std::unique_ptr<rmm::mr::cuda_memory_resource> mr;
    cuda::stream_ref stream{cudaStreamLegacy};
    std::shared_ptr<BufferResource> br;
    /// @brief The communicator of the exchange under test.
    std::shared_ptr<Communicator> exchange_comm;
    std::unique_ptr<MetadataPayloadExchange> comm_interface;
};

TEST_F(MetadataPayloadExchangeTest, InitialState) {
    // Communication interface should start in idle state
    EXPECT_TRUE(comm_interface->is_idle());
    EXPECT_FALSE(comm_interface->is_finished());
}

TEST_F(MetadataPayloadExchangeTest, IsFinishedAfterFinish) {
    comm_interface->finish();
    EXPECT_TRUE(comm_interface->is_finished());
    // Calling `finish()` again has no effect.
    comm_interface->finish();
    EXPECT_TRUE(comm_interface->is_finished());
}

TEST_F(MetadataPayloadExchangeTest, BroadcastData) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    std::vector<std::uint8_t> test_metadata = {0xDE, 0xAD, 0xBE, 0xEF};
    constexpr std::size_t data_size = 2048;

    if (comm->rank() == 0) {
        // Rank 0 sends to all other ranks
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
        for (int r = 1; r < comm->nranks(); ++r) {
            messages.push_back(create_test_message(Rank{r}, test_metadata, data_size));
        }

        EXPECT_TRUE(comm_interface->is_idle());
        comm_interface->send(std::move(messages));
        EXPECT_FALSE(comm_interface->is_idle());

        // Rank 0 should not receive any messages
        for (int i = 0; i < 5; ++i) {
            comm_interface->progress();
            auto recvd = comm_interface->recv();
            EXPECT_TRUE(recvd.empty());
            if (comm_interface->is_idle())
                break;
            std::this_thread::yield();
        }

        wait_for_communication_complete();
        EXPECT_TRUE(comm_interface->is_idle());
    } else {
        // Other ranks only receive one message from rank 0
        std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
        while (received_messages.empty()) {
            comm_interface->progress();
            auto messages = comm_interface->recv();
            std::ranges::move(messages, std::back_inserter(received_messages));

            if (received_messages.empty()) {
                std::this_thread::yield();
            }
        }

        EXPECT_EQ(received_messages.size(), 1);
        auto& msg = received_messages[0];
        EXPECT_EQ(msg->peer_rank(), Rank{0});
        EXPECT_EQ(msg->metadata(), test_metadata);
        ASSERT_NE(msg->data(), nullptr);
        verify_data_content(msg->data(), data_size);

        wait_for_communication_complete();
        EXPECT_TRUE(comm_interface->is_idle());
    }
}

TEST_F(MetadataPayloadExchangeTest, SetDataOnAlreadySetData) {
    // Test that set_data throws when data is already set
    std::vector<std::uint8_t> test_metadata = {0x01};
    constexpr std::size_t data_size = 256;

    // Create a message with data already set
    auto message = create_test_message(Rank{0}, test_metadata, data_size);

    // Try to set data again - should throw
    auto buffer = allocate_receive_buffer(128);
    EXPECT_THROW(message->set_data(std::move(buffer)), std::logic_error);
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveMetadataOnly) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0x01, 0x02, 0x03, 0x04};

    // All ranks send metadata-only message to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata));

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(messages));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    EXPECT_EQ(msg->data(), nullptr);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveZeroSizedMetadataOnly) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {};

    // All ranks send metadata-only message with empty metadata to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata));

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(messages));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_TRUE(msg->metadata().empty());
    EXPECT_EQ(msg->metadata(), test_metadata);
    EXPECT_EQ(msg->data(), nullptr);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveSingleMessage) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0xAA, 0xBB, 0xCC, 0xDD};
    constexpr std::size_t data_size = 512;

    // All ranks send single message to next rank using send method
    auto message = create_test_message(next_rank, test_metadata, data_size);

    EXPECT_TRUE(comm_interface->is_idle());
    comm_interface->send(std::move(message));
    EXPECT_FALSE(comm_interface->is_idle());

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    verify_data_content(msg->data(), data_size);

    wait_for_communication_complete();

    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, SendReceiveWithData) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    std::vector<std::uint8_t> test_metadata = {0x10, 0x20, 0x30, 0x40};
    constexpr std::size_t data_size = 1024;

    // All ranks send message with data to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(create_test_message(next_rank, test_metadata, data_size));

    comm_interface->send(std::move(messages));

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.empty()) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    EXPECT_EQ(received_messages.size(), 1);
    auto& msg = received_messages[0];
    EXPECT_EQ(msg->peer_rank(), prev_rank);
    EXPECT_EQ(msg->metadata(), test_metadata);
    verify_data_content(msg->data(), data_size);

    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, MultipleMessages) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }

    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 5;

    // All ranks send multiple messages to next rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;

    for (int i = 0; i < num_messages; ++i) {
        std::vector<std::uint8_t> metadata = {
            static_cast<std::uint8_t>(i),
            static_cast<std::uint8_t>(i + 1),
            static_cast<std::uint8_t>(i + 2)
        };
        std::size_t data_size =
            (i % 2 == 0)
                ? 0
                : (i + 1) * 100;  // Alternate between metadata-only and with-data
        messages.push_back(create_test_message(next_rank, metadata, data_size));
    }

    comm_interface->send(std::move(messages));

    // All ranks receive from previous rank
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received_messages;
    while (received_messages.size() < num_messages) {
        comm_interface->progress();
        auto messages = comm_interface->recv();
        std::ranges::move(messages, std::back_inserter(received_messages));

        if (received_messages.empty()) {
            std::this_thread::yield();
        }
    }

    // All ranks should get all messages from previous rank
    EXPECT_EQ(received_messages.size(), num_messages);

    for (int i = 0; i < static_cast<int>(received_messages.size()); ++i) {
        auto& msg = received_messages[i];
        EXPECT_EQ(msg->peer_rank(), prev_rank);

        // Check metadata
        std::vector<std::uint8_t> expected_metadata = {
            static_cast<std::uint8_t>(i),
            static_cast<std::uint8_t>(i + 1),
            static_cast<std::uint8_t>(i + 2)
        };
        EXPECT_EQ(msg->metadata(), expected_metadata);

        // Check data presence and content
        if (i % 2 == 0) {
            EXPECT_EQ(msg->data(), nullptr);  // Even indices are metadata-only
        } else {
            EXPECT_NE(msg->data(), nullptr);  // Odd indices have data
            std::size_t expected_size = (i + 1) * 100;
            verify_data_content(msg->data(), expected_size);  // Odd indices have data
        }
    }

    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RetriesDeferredAllocation) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    Rank prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t num_failures = 10;

    // Fail the first allocations, then succeed. No timeout, so no overbooking. The
    // payload sizes are distinct, so the requested sizes show the allocation order.
    std::vector<std::size_t> requested_sizes;
    int num_overbooked{0};
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_overbooked;
            }
            requested_sizes.push_back(size);
            if (requested_sizes.size() <= num_failures) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::minutes{10}
    );
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank, {static_cast<std::uint8_t>(i)}, safe_cast<std::size_t>(i + 1) * 64
        ));
    }
    comm_interface->send(std::move(messages));

    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->peer_rank(), prev_rank);
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_data_content(received[i]->data(), safe_cast<std::size_t>(i + 1) * 64);
    }
    // Buffers are allocated in message order: no later message is attempted before
    // the earlier ones got their buffers.
    EXPECT_GT(requested_sizes.size(), num_failures);
    EXPECT_TRUE(std::ranges::is_sorted(requested_sizes));
    EXPECT_EQ(num_overbooked, 0);
    finish_and_wait();
}

namespace {

/// @brief A buffer resource whose device and host memory sit exactly at their limits.
///
/// No receive buffer fits until something is spilled. The periodic spill thread finds
/// no deficit at the limits, so only headroom requests spill. Its period, by default an
/// hour, also sets the allocator's first wait before a new sweep, twice the period.
std::shared_ptr<BufferResource> br_at_limits(
    rmm::mr::cuda_memory_resource& mr,
    std::shared_ptr<Statistics> statistics = Statistics::disabled(),
    Duration periodic_spill_check = std::chrono::hours{1}
) {
    auto br = BufferResource::create(
        mr,
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 0}, {MemoryType::HOST, 0}},
        periodic_spill_check,
        std::make_shared<StreamPool>(16),
        std::move(statistics)
    );
    br->set_memory_limit(
        MemoryType::DEVICE,
        safe_cast<std::int64_t>(br->device_mr_adaptor().current_allocated())
    );
    br->set_memory_limit(
        MemoryType::HOST,
        br->memory_limit(MemoryType::HOST) - br->memory_available(MemoryType::HOST)
    );
    return br;
}

}  // namespace

TEST_F(MetadataPayloadExchangeTest, RequestsHeadroomForReceives) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr int num_messages = 4;
    constexpr std::size_t data_size = 1024;

    auto recv_br = br_at_limits(*mr);
    // Frees device memory by raising its limit, as spilling device data would.
    std::atomic<int> device_spills{0};
    std::atomic<int> host_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type != MemoryType::DEVICE) {
                ++host_spills;
                return 0;
            }
            ++device_spills;
            recv_br->set_memory_limit(
                MemoryType::DEVICE,
                recv_br->memory_limit(MemoryType::DEVICE)
                    + safe_cast<std::int64_t>(amount)
            );
            return amount;
        },
        /* priority = */ 0
    );

    // The allocator never spills, and the timeout is an hour: only its headroom
    // requests make room.
    communicator::HeadroomRequestingAllocator allocator;
    std::atomic<int> num_forced{0};
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
            }
            return allocator(resource, size, mode);
        },
        std::chrono::hours{1},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    auto received = send_and_receive(num_messages, data_size);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        EXPECT_EQ(received[i]->data()->mem_type(), MemoryType::DEVICE);
        verify_data_content(received[i]->data(), data_size);
    }
    EXPECT_EQ(num_forced, 0);
    EXPECT_GE(device_spills, 1);
    // Every device round freed memory, so host was never asked.
    EXPECT_EQ(host_spills, 0);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(MetadataPayloadExchangeTest, RequestsHeadroomInEveryMemoryType) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr int num_messages = 4;
    constexpr std::size_t data_size = 1024;

    // Device has nothing to spill, host frees memory by raising its limit.
    auto recv_br = br_at_limits(*mr);
    std::atomic<int> device_spills{0};
    std::atomic<int> host_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type == MemoryType::DEVICE) {
                ++device_spills;
                return 0;
            }
            ++host_spills;
            recv_br->set_memory_limit(
                mem_type,
                recv_br->memory_limit(mem_type) + safe_cast<std::int64_t>(amount)
            );
            return amount;
        },
        /* priority = */ 0
    );

    communicator::HeadroomRequestingAllocator allocator;
    std::atomic<int> num_forced{0};
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
            }
            return allocator(resource, size, mode);
        },
        std::chrono::hours{1},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    auto received = send_and_receive(num_messages, data_size);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        EXPECT_EQ(received[i]->data()->mem_type(), MemoryType::HOST);
        verify_data_content(received[i]->data(), data_size);
    }
    EXPECT_EQ(num_forced, 0);
    EXPECT_GE(device_spills, 1);
    EXPECT_GE(host_spills, 1);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(MetadataPayloadExchangeTest, RequestsHeadroomAgainOnceDataIsSpillable) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr std::size_t data_size = 1024;

    // A short period, so that a memory type that had nothing to spill is asked again
    // soon.
    auto recv_br =
        br_at_limits(*mr, Statistics::disabled(), std::chrono::milliseconds{1});
    // Device has nothing to spill at first, as if its data were still on its way to
    // a consumer, and then frees memory by raising its limit. Host has nothing.
    std::atomic<int> device_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type != MemoryType::DEVICE || device_spills++ == 0) {
                return 0;
            }
            recv_br->set_memory_limit(
                MemoryType::DEVICE,
                recv_br->memory_limit(MemoryType::DEVICE)
                    + safe_cast<std::int64_t>(amount)
            );
            return amount;
        },
        /* priority = */ 0
    );

    // The timeout is an hour, so the message only arrives if device is asked again.
    communicator::HeadroomRequestingAllocator allocator;
    std::atomic<int> num_forced{0};
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
            }
            return allocator(resource, size, mode);
        },
        std::chrono::hours{1},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    auto received = send_and_receive(1, data_size);
    if (received.empty()) {
        ADD_FAILURE() << "the message did not arrive at the limits";
        // Without the limit, the stuck receive fits and the exchange can finish.
        recv_br->set_memory_limit(MemoryType::DEVICE, 1LL << 40);
        received = receive(1);
    }
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DEVICE);
    verify_data_content(received[0]->data(), data_size);
    EXPECT_EQ(num_forced, 0);
    EXPECT_GE(device_spills, 2);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(
    MetadataPayloadExchangeTest, RequestsHeadroomInTheNextMemoryTypeWithoutAnInterval
) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr std::size_t data_size = 1024;

    // No pause between periodic spill checks: a type with nothing to spill must still
    // let the next type be asked before it is asked again.
    auto recv_br = br_at_limits(*mr, Statistics::disabled(), Duration{0});
    // Device has nothing to spill, host frees memory by raising its limit.
    std::atomic<int> host_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type == MemoryType::DEVICE) {
                return 0;
            }
            ++host_spills;
            recv_br->set_memory_limit(
                mem_type,
                recv_br->memory_limit(mem_type) + safe_cast<std::int64_t>(amount)
            );
            return amount;
        },
        /* priority = */ 0
    );

    // The timeout is an hour, so the message only arrives if host is asked.
    communicator::HeadroomRequestingAllocator allocator;
    std::atomic<int> num_forced{0};
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
            }
            return allocator(resource, size, mode);
        },
        std::chrono::hours{1},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    auto received = send_and_receive(1, data_size);
    if (received.empty()) {
        ADD_FAILURE() << "the message did not arrive at the limits";
        // Without the limit, the stuck receive fits and the exchange can finish.
        recv_br->set_memory_limit(MemoryType::DEVICE, 1LL << 40);
        received = receive(1);
    }
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::HOST);
    verify_data_content(received[0]->data(), data_size);
    EXPECT_EQ(num_forced, 0);
    EXPECT_GE(host_spills, 1);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(MetadataPayloadExchangeTest, RequestsHeadroomRarelyWhenNothingFrees) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr std::size_t data_size = 1024;

    // A short interval, so that a type with nothing to spill is asked again during the
    // stall, but with a wait that doubles up to the 100 ms `memory_reserve_timeout`.
    auto recv_br =
        br_at_limits(*mr, Statistics::disabled(), std::chrono::milliseconds{1});
    // Finds nothing to spill.
    std::atomic<int> device_spills{0};
    std::atomic<int> host_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t, MemoryType mem_type) -> std::size_t {
            ++(mem_type == MemoryType::DEVICE ? device_spills : host_spills);
            return 0;
        },
        /* priority = */ 0
    );

    // Forced buffers come from the unlimited `br`, see
    // `RequestsHeadroomOnceWhenNothingFrees`.
    communicator::HeadroomRequestingAllocator allocator;
    communicator::HeadroomRequestingAllocator forced_allocator;
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                return forced_allocator(br.get(), size, mode);
            }
            return allocator(resource, size, mode);
        },
        std::chrono::milliseconds{200},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    auto const start = std::chrono::steady_clock::now();
    auto received = send_and_receive(1, data_size);
    auto const stall = std::chrono::steady_clock::now() - start;
    ASSERT_EQ(received.size(), 1);
    verify_data_content(received[0]->data(), data_size);
    // The waits between sweeps are 2, 4, 8, 16, 32 and 64 ms and then 100 ms each, so a
    // type is asked at most six times in the first 126 ms and once per 100 ms after
    // that.
    // Re-asking every interval would ask about once per millisecond.
    auto const max_rounds = 7 + static_cast<int>(stall / std::chrono::milliseconds{100});
    EXPECT_GE(device_spills, 1);
    EXPECT_LE(device_spills, max_rounds);
    EXPECT_LE(host_spills, max_rounds);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(MetadataPayloadExchangeTest, RequestsHeadroomOnceWhenNothingFrees) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    constexpr int num_messages = 3;
    constexpr std::size_t data_size = 1024;

    auto const statistics = Statistics::create();
    auto recv_br = br_at_limits(*mr, statistics);
    // Finds nothing to spill.
    std::atomic<int> device_spills{0};
    std::atomic<int> host_spills{0};
    auto const fid = recv_br->spill_manager().add_spill_function(
        [&](std::size_t, MemoryType mem_type) -> std::size_t {
            ++(mem_type == MemoryType::DEVICE ? device_spills : host_spills);
            return 0;
        },
        /* priority = */ 0
    );

    // Forced buffers come from the unlimited `br`, through a second allocator since an
    // allocator allocates from one buffer resource. `recv_br` then stays at its limits
    // and its periodic checks never call the spill function. Every call is then a
    // spill for a headroom request of the allocator.
    communicator::HeadroomRequestingAllocator allocator;
    communicator::HeadroomRequestingAllocator forced_allocator;
    std::atomic<int> num_forced{0};
    reset_exchange(
        [&](BufferResource* resource, std::size_t size, AllocationMode mode) {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
                return forced_allocator(br.get(), size, mode);
            }
            return allocator(resource, size, mode);
        },
        std::chrono::milliseconds{50},
        OpID{42},
        recv_br.get()
    );
    GlobalEnvironment->barrier();

    // The timeout still forces every message through.
    auto received = send_and_receive(num_messages, data_size);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        verify_data_content(received[i]->data(), data_size);
    }
    EXPECT_EQ(num_forced, num_messages);
    // A sweep asks each type once. The next sweep starts once an allocation of
    // `allocator` succeeds, which none does here, or after a wait of twice the
    // hour-long interval: each type is asked at most once, however often `progress()`
    // retries the allocation.
    EXPECT_LE(device_spills, 1);
    EXPECT_LE(host_spills, 1);
    // The requests themselves are made in `progress()`, so they are counted by now:
    // device is asked when the first allocation fails, and host only once the device
    // spill has completed.
    auto const requests = statistics->get_stat("receive-headroom-requests").count();
    EXPECT_GE(requests, 1U);
    EXPECT_LE(requests, 2U);
    received.clear();
    finish_and_wait();
    comm_interface.reset();
    recv_br->spill_manager().remove_spill_function(fid);
}

TEST_F(MetadataPayloadExchangeTest, ReceivesPayloadsCompletingOutOfOrder) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    // Alternate large and small payloads, so a small payload can finish transferring
    // before the large one in front of it.
    constexpr int num_messages = 16;
    constexpr std::size_t large_size = 16 << 20;
    constexpr std::size_t small_size = 64;
    auto payload_size = [&](int i) { return i % 2 == 0 ? large_size : small_size; };

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank, {static_cast<std::uint8_t>(i)}, payload_size(i)
        ));
    }
    comm_interface->send(std::move(messages));

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> received;
    auto const deadline = Clock::now() + std::chrono::seconds{30};
    while (received.size() < num_messages && Clock::now() < deadline) {
        comm_interface->progress();
        std::ranges::move(comm_interface->recv(), std::back_inserter(received));
        std::this_thread::yield();
    }
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        ASSERT_NE(received[i]->data(), nullptr);
        EXPECT_EQ(received[i]->data()->size, payload_size(i));
    }
    verify_data_content(received[1]->data(), small_size);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, OverbooksOnTimeout) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr int num_messages = 3;

    // Allocation only succeeds when overbooking is allowed, so every message has to
    // wait for the timeout and is then overbooked, one at a time, in order.
    int num_overbooked{0};
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            ++num_overbooked;
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10}
    );
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(
            create_test_message(next_rank, {static_cast<std::uint8_t>(i)}, 128)
        );
    }
    comm_interface->send(std::move(messages));

    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_data_content(received[i]->data(), 128);
    }
    EXPECT_EQ(num_overbooked, num_messages);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, ThrowsOnTimeoutWithoutOverbooking) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    // The failed exchange may be destroyed without having observed the completion of
    // its send, which aborts its communicator, so give it one of its own.
    finish_and_wait();
    comm_interface.reset();
    exchange_comm = GlobalEnvironment->new_comm();
    ASSERT_NE(exchange_comm, nullptr);
    // The ranks of the new communicator may differ from those of `comm`.
    Rank next_rank = (exchange_comm->rank() + 1) % exchange_comm->nranks();
    Rank prev_rank =
        (exchange_comm->rank() - 1 + exchange_comm->nranks()) % exchange_comm->nranks();
    constexpr std::size_t data_size = 128;
    // Use a separate operation ID, since the payload is drained by hand below.
    OpID const op_id{43};

    // The allocator does not allow forcing an allocation, so it throws when forced.
    int num_forced{0};
    reset_exchange(
        [&](BufferResource*,
            std::size_t,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MUST_SUCCEED) {
                ++num_forced;
                throw std::runtime_error("forcing an allocation is not allowed");
            }
            return nullptr;
        },
        std::chrono::milliseconds{10},
        op_id
    );
    GlobalEnvironment->barrier();

    comm_interface->send(create_test_message(next_rank, {0x01}, data_size));
    // Progress until the timeout throws. The deadline only exists to avoid a hang if
    // progress() never throws, so it is far longer than the expected wait.
    bool threw = false;
    auto const deadline = Clock::now() + std::chrono::seconds{30};
    while (!threw && Clock::now() < deadline) {
        try {
            comm_interface->progress();
        } catch (std::runtime_error const&) {
            threw = true;
        }
        std::this_thread::yield();
    }
    EXPECT_TRUE(threw) << "progress() did not throw within the deadline";
    EXPECT_EQ(num_forced, 1);

    // Receive the payload that the exchange gave up on, so it isn't left unmatched, and
    // acknowledge it. Keep progressing `exchange_comm` until our own payload is
    // acknowledged, so that our send is delivered also when the UCX worker is only
    // progressed by its communicator (polling mode).
    auto const progress_until_complete = [&](auto& future) {
        while (!exchange_comm->test(future)) {
            std::this_thread::yield();
        }
    };
    Tag const ack_tag{op_id, 2};
    auto acked = exchange_comm->recv_sync_host_data(
        next_rank, ack_tag, std::make_unique<std::vector<std::uint8_t>>(1)
    );
    auto payload =
        exchange_comm->recv(prev_rank, Tag{op_id, 1}, allocate_receive_buffer(data_size));
    progress_until_complete(payload);
    std::ignore = exchange_comm->wait(std::move(payload));
    auto ack = exchange_comm->send(
        std::make_unique<std::vector<std::uint8_t>>(1), prev_rank, ack_tag
    );
    progress_until_complete(acked);
    progress_until_complete(ack);
    // Our send has delivered its data, so destroying the exchange and its send buffers is
    // safe.
    comm_interface.reset();
    GlobalEnvironment->barrier();
}

TEST_F(MetadataPayloadExchangeTest, MovesForcedReceiveToDisk) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t forced_size = 64;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);

    // Only the first message has to wait for the timeout, so only its payload is moved
    // to disk. The later messages wait behind it, but their allocations never fail, so
    // they are never forced and stay in device memory.
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (size == forced_size && mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10},
        OpID{42},
        disk_br.get()
    );
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank,
            {static_cast<std::uint8_t>(i)},
            forced_size * safe_cast<std::size_t>(i + 1)
        ));
    }
    comm_interface->send(std::move(messages));

    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
    }

    auto on_disk = received[0]->release_data();
    ASSERT_NE(on_disk, nullptr);
    EXPECT_EQ(on_disk->mem_type(), MemoryType::DISK);
    auto host_res = disk_br->reserve_or_fail(forced_size, MemoryType::HOST);
    auto in_memory = disk_br->move(std::move(on_disk), host_res);
    in_memory->stream().sync();
    verify_data_content(in_memory.get(), forced_size);
    for (int i = 1; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->data()->mem_type(), MemoryType::DEVICE);
        verify_data_content(
            received[i]->data(), forced_size * safe_cast<std::size_t>(i + 1)
        );
    }
    finish_and_wait();
}

// The reservation that moves a forced payload to disk carries the exchange's context.
TEST_F(MetadataPayloadExchangeTest, MovesForcedReceiveToDiskWithReservationContext) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 64;
    auto const context = ReservationContextCreator{}.create();

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10},
        OpID{42},
        disk_br.get(),
        std::nullopt,
        MoveForcedReceiveToDisk{context}
    );
    GlobalEnvironment->barrier();

    // The message is created from `br`, so only the move to disk is recorded on
    // `disk_br`.
    auto message = create_test_message(next_rank, {0x01}, data_size);
    disk_br->start_reservation_event_recording();
    comm_interface->send(std::move(message));
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DISK);
    auto batch = disk_br->stop_reservation_event_recording();
    finish_and_wait();

    ASSERT_FALSE(batch.events.empty());
    EXPECT_EQ(batch.dropped_event_count, 0);
    std::int64_t delta_sum = 0;
    for (auto const& event : batch.events) {
        EXPECT_EQ(event.reservation_context, context);
        EXPECT_EQ(event.memory_type, MemoryType::DISK);
        delta_sum += event.byte_delta;
    }
    EXPECT_EQ(delta_sum, 0);
}

TEST_F(MetadataPayloadExchangeTest, KeepsForcedReceiveInMemoryWithoutDiskSpace) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 64;

    // No disk space can be reserved, so the forced payload is delivered in memory.
    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir, 0);
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10},
        OpID{42},
        disk_br.get()
    );
    GlobalEnvironment->barrier();

    comm_interface->send(create_test_message(next_rank, {0x01}, data_size));
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DEVICE);
    verify_data_content(received[0]->data(), data_size);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, SendableMemoryTypes) {
    for (Rank rank = 0; rank < comm->nranks(); ++rank) {
        EXPECT_TRUE(
            std::ranges::equal(
                comm_interface->sendable_memory_types(rank), ADDRESSABLE_MEMORY_TYPES
            )
        );
    }
}

TEST_F(MetadataPayloadExchangeTest, SendableMemoryTypesWithTopology) {
    // All ranks of the test run on one node, so they can read each other's spill files.
    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);
    for (Rank rank : all_remote_ranks(*comm)) {
        EXPECT_TRUE(
            std::ranges::equal(comm_interface->sendable_memory_types(rank), MEMORY_TYPES)
        );
    }
    finish_and_wait();

    // Without a disk resource, nobody can read this rank's spill files.
    auto no_disk_br = BufferResource::create(*mr);
    use_disk_handoff(*no_disk_br);
    for (Rank rank : all_remote_ranks(*comm)) {
        EXPECT_TRUE(
            std::ranges::equal(
                comm_interface->sendable_memory_types(rank), ADDRESSABLE_MEMORY_TYPES
            )
        );
    }
    finish_and_wait();
    // Only rank 0 has a disk resource: the exchange is wrapped on every rank, but rank 0
    // cannot send DISK to ranks that have nowhere to adopt the file into.
    auto mixed_br =
        comm->rank() == 0 ? make_disk_br(temp_dir) : BufferResource::create(*mr);
    use_disk_handoff(*mixed_br);
    EXPECT_NE(dynamic_cast<DiskHandoffExchange*>(comm_interface.get()), nullptr);
    for (Rank rank : all_remote_ranks(*comm)) {
        EXPECT_TRUE(
            std::ranges::equal(
                comm_interface->sendable_memory_types(rank), ADDRESSABLE_MEMORY_TYPES
            )
        );
        // Even an empty DISK payload is not sendable there.
        if (comm->rank() == 0) {
            EXPECT_THROW(
                comm_interface->send(make_empty_disk_message(*mixed_br, rank, {0})),
                std::invalid_argument
            );
        }
    }
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, SendsDiskPayloadByPath) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 4096;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);

    auto msg = make_disk_message(*disk_br, next_rank, {0x07}, data_size);
    auto const sent_path = msg->data()->get_storage<Buffer::DiskBufferT>()->path();
    comm_interface->send(std::move(msg));

    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->metadata(), std::vector<std::uint8_t>{0x07});
    ASSERT_NE(received[0]->data(), nullptr);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DISK);
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);

    // Once every rank has received, the sent file has been taken over by its receiver.
    GlobalEnvironment->barrier();
    EXPECT_FALSE(std::filesystem::exists(sent_path));
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, SendsEmptyDiskPayload) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_empty_disk_message(*disk_br, next_rank, {0}));
    messages.push_back(make_empty_disk_message(
        *disk_br, next_rank, {1}, MetadataPayloadExchange::AfterSend::RETAIN
    ));
    comm_interface->send(std::move(messages));

    // Both arrive with an empty DISK payload, in order.
    auto received = receive(2);
    ASSERT_EQ(received.size(), 2);
    for (std::uint8_t i = 0; i < 2; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{i});
        ASSERT_NE(received[i]->data(), nullptr);
        EXPECT_EQ(received[i]->data()->mem_type(), MemoryType::DISK);
        EXPECT_EQ(received[i]->data()->size, 0);
    }

    // The retained message is returned with its empty DISK payload.
    auto released = release_sent(1);
    ASSERT_EQ(released.size(), 1);
    EXPECT_EQ(released[0]->metadata(), std::vector<std::uint8_t>{1});
    ASSERT_NE(released[0]->data(), nullptr);
    EXPECT_EQ(released[0]->data()->mem_type(), MemoryType::DISK);
    EXPECT_EQ(released[0]->data()->size, 0);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, SenderKeepsNothingAfterSend) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 4096;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);
    auto const disk_dir = disk_br->disk_resource()->directory();
    auto const own_prefix = disk_dir.filename().string();

    auto msg = make_disk_message(*disk_br, next_rank, {0x07}, data_size);
    auto const sent_path = msg->data()->get_storage<Buffer::DiskBufferT>()->path();
    comm_interface->send(std::move(msg));

    // The file left this rank's directory when `send()` returned: it is in the
    // receiver's directory, under a name that starts with this rank's directory name.
    EXPECT_FALSE(std::filesystem::exists(sent_path));
    for (auto const& entry : std::filesystem::directory_iterator{disk_dir}) {
        EXPECT_FALSE(entry.path().filename().string().starts_with(own_prefix + "-"))
            << entry.path();
    }

    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);

    // Without any barrier: destroying the disk resource does not wait for anyone, and
    // removes the directory, since every file in it was adopted and released.
    finish_and_wait();
    comm_interface.reset();
    received.clear();
    disk_br.reset();
    EXPECT_FALSE(std::filesystem::exists(disk_dir));
}

TEST_F(MetadataPayloadExchangeTest, RetainsDiskPayload) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 4096;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);

    auto msg = make_disk_message(
        *disk_br, next_rank, {0x07}, data_size, MetadataPayloadExchange::AfterSend::RETAIN
    );
    auto const sent_path = msg->data()->get_storage<Buffer::DiskBufferT>()->path();
    comm_interface->send(std::move(msg));

    auto received = receive(1);
    auto sent = release_sent(1);
    ASSERT_EQ(received.size(), 1);
    ASSERT_EQ(sent.size(), 1);

    // The retained message keeps its own file, and the receiver got another one.
    ASSERT_NE(sent[0]->data(), nullptr);
    EXPECT_EQ(sent[0]->data()->get_storage<Buffer::DiskBufferT>()->path(), sent_path);
    ASSERT_NE(received[0]->data(), nullptr);
    EXPECT_NE(received[0]->data()->get_storage<Buffer::DiskBufferT>()->path(), sent_path);
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);
    GlobalEnvironment->barrier();
    EXPECT_TRUE(std::filesystem::exists(sent_path));
    verify_disk_content(*disk_br, sent[0]->release_data(), data_size);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, KeepsOrderWithDiskPayloads) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 1024;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);

    // DISK, DEVICE, metadata only, DISK.
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_disk_message(*disk_br, next_rank, {0}, data_size));
    messages.push_back(create_test_message(next_rank, {1}, 2 * data_size));
    messages.push_back(create_test_message(next_rank, {2}));
    messages.push_back(make_disk_message(*disk_br, next_rank, {3}, 3 * data_size));
    comm_interface->send(std::move(messages));

    auto received = receive(4);
    ASSERT_EQ(received.size(), 4);
    for (std::uint8_t i = 0; i < 4; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{i});
    }
    verify_disk_content(*disk_br, received[0]->release_data(), data_size);
    EXPECT_EQ(received[1]->data()->mem_type(), MemoryType::DEVICE);
    verify_data_content(received[1]->data(), 2 * data_size);
    EXPECT_EQ(received[2]->data(), nullptr);
    verify_disk_content(*disk_br, received[3]->release_data(), 3 * data_size);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RejectsForeignDiskPayload) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    auto other_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);

    EXPECT_THROW(
        comm_interface->send(make_disk_message(*other_br, next_rank, {0x01}, 64)),
        std::invalid_argument
    );
    EXPECT_TRUE(comm_interface->is_idle());
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, OnlyTheAdapterSendsDiskPayloads) {
    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);

    // Without a topology, the exchange is not wrapped.
    auto plain = std::make_unique<TagMetadataPayloadExchange>(
        exchange_comm,
        OpID{44},
        std::vector<Rank>{},
        ReceiveBufferPolicy{default_allocate()},
        std::chrono::hours{1},
        disk_br.get()
    );
    auto const* plain_ptr = plain.get();
    auto wrapped = with_disk_handoff(std::move(plain), disk_br.get());
    EXPECT_EQ(wrapped.get(), plain_ptr);

    // The tag exchange itself never sends DISK payloads, even with a topology attached.
    create_and_attach_rank_topology(GlobalEnvironment->comm_, disk_br);
    for (Rank rank : all_remote_ranks(*comm)) {
        EXPECT_TRUE(
            std::ranges::equal(
                wrapped->sendable_memory_types(rank), ADDRESSABLE_MEMORY_TYPES
            )
        );
    }
    EXPECT_THROW(
        std::ignore = DiskHandoffExchange(nullptr, disk_br.get()), std::invalid_argument
    );
    wrapped->finish();
    EXPECT_TRUE(wrapped->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, FailedAdoptionRemovesHandedOverFiles) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 1024;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    use_disk_handoff(*disk_br);
    auto const& dir = disk_br->disk_resource()->directory();
    auto handed_over = [&] {
        std::vector<std::filesystem::path> ret;
        for (auto const& entry : std::filesystem::directory_iterator(dir)) {
            if (entry.path().native().ends_with(".handoff")) {
                ret.push_back(entry.path());
            }
        }
        std::ranges::sort(ret);
        return ret;
    };

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_disk_message(*disk_br, next_rank, {0}, data_size));
    messages.push_back(make_disk_message(*disk_br, next_rank, {1}, data_size));
    comm_interface->send(std::move(messages));
    // `send()` moved the files before it returned, so after the barrier the files sent
    // to this rank are in its directory.
    GlobalEnvironment->barrier();

    // Hide one of them, so that this rank fails to adopt it.
    auto const marked = handed_over();
    ASSERT_EQ(marked.size(), 2);
    auto const hidden = dir / "hidden";
    std::filesystem::rename(marked[0], hidden);

    // Receive until idle. The failing `recv()` drops its batch.
    comm_interface->finish();
    bool failed = false;
    auto const deadline = Clock::now() + std::chrono::seconds{30};
    while (!comm_interface->is_idle() && Clock::now() < deadline) {
        comm_interface->progress();
        try {
            std::ignore = comm_interface->recv();
        } catch (std::invalid_argument const&) {
            failed = true;
        }
        std::ignore = comm_interface->release_sent();
    }
    EXPECT_TRUE(failed);
    EXPECT_TRUE(comm_interface->is_idle());

    // The other file was removed with the failed batch or adopted by a later one.
    EXPECT_TRUE(handed_over().empty());
    std::filesystem::remove(hidden);
}

TEST_F(MetadataPayloadExchangeTest, RejectedSendLeavesNoHandedOverFiles) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 1024;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    // Without peers, the wrapped exchange rejects every send, after the adapter handed
    // over the files.
    use_disk_handoff(*disk_br, std::vector<Rank>{}, OpID{44});

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_disk_message(*disk_br, next_rank, {0}, data_size));
    messages.push_back(make_disk_message(
        *disk_br, next_rank, {1}, data_size, MetadataPayloadExchange::AfterSend::RETAIN
    ));
    messages.push_back(create_test_message(next_rank, {2}, data_size));
    EXPECT_THROW(comm_interface->send(std::move(messages)), std::invalid_argument);
    // Every rank has moved its files back from its destination's directory.
    GlobalEnvironment->barrier();

    // No file is left handed over, so dropping the messages removes every file.
    auto const& dir = disk_br->disk_resource()->directory();
    for (auto const& entry : std::filesystem::directory_iterator(dir)) {
        EXPECT_FALSE(entry.path().native().ends_with(".handoff")) << entry.path();
    }
    messages.clear();
    EXPECT_TRUE(std::filesystem::is_empty(dir));
    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, RejectsDiskBackedSend) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank next_rank = (comm->rank() + 1) % comm->nranks();

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    auto data =
        disk_br->make_buffer(stream, disk_br->reserve_or_fail(64, MemoryType::DISK));
    EXPECT_THROW(
        comm_interface->send(
            std::make_unique<MetadataPayloadExchange::Message>(
                next_rank, std::vector<std::uint8_t>{0x01}, std::move(data)
            )
        ),
        std::invalid_argument
    );
    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, AllRemoteRanks) {
    auto const ranks = all_remote_ranks(*comm);
    ASSERT_EQ(ranks.size(), safe_cast<std::size_t>(comm->nranks() - 1));
    EXPECT_TRUE(std::ranges::is_sorted(ranks));
    EXPECT_EQ(std::ranges::find(ranks, comm->rank()), ranks.end());
}

TEST_F(MetadataPayloadExchangeTest, RejectsInvalidPeers) {
    AllocateBufferFn const allocate_fn =
        [this](BufferResource*, std::size_t size, AllocationMode) {
            return allocate_receive_buffer(size);
        };
    auto const make = [&](std::vector<Rank> peers) {
        return TagMetadataPayloadExchange(
            GlobalEnvironment->comm_,
            OpID{44},
            std::move(peers),
            ReceiveBufferPolicy{allocate_fn},
            std::chrono::hours{1},
            br.get()
        );
    };
    EXPECT_THROW(make({comm->rank()}), std::invalid_argument);
    EXPECT_THROW(make({-1}), std::out_of_range);
    EXPECT_THROW(make({comm->nranks()}), std::out_of_range);
    if (comm->nranks() > 1) {
        Rank const next_rank = (comm->rank() + 1) % comm->nranks();
        EXPECT_THROW(make({next_rank, next_rank}), std::invalid_argument);
    }
}

TEST_F(MetadataPayloadExchangeTest, RejectsSendToNonPeer) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    reset_exchange(
        [this](BufferResource*, std::size_t size, AllocationMode) {
            return allocate_receive_buffer(size);
        },
        std::chrono::hours{1},
        OpID{44},
        nullptr,
        std::vector<Rank>{}
    );
    EXPECT_THROW(
        comm_interface->send(create_test_message(next_rank, {0x01}, 64)),
        std::invalid_argument
    );
    EXPECT_TRUE(comm_interface->is_idle());
}

TEST_F(MetadataPayloadExchangeTest, RingPeers) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    Rank const prev_rank = (comm->rank() - 1 + comm->nranks()) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t data_size = 256;

    // Messages only go to the next rank, but the previous rank is also a peer, so it
    // takes part in the termination.
    std::vector<Rank> peers{next_rank};
    if (prev_rank != next_rank) {
        peers.push_back(prev_rank);
    }
    reset_exchange(
        [this](BufferResource*, std::size_t size, AllocationMode) {
            return allocate_receive_buffer(size);
        },
        std::chrono::hours{1},
        OpID{45},
        nullptr,
        std::move(peers)
    );
    GlobalEnvironment->barrier();

    for (int i = 0; i < num_messages; ++i) {
        comm_interface->send(
            create_test_message(next_rank, {static_cast<std::uint8_t>(i)}, data_size)
        );
    }
    comm_interface->finish();
    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->peer_rank(), prev_rank);
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        verify_data_content(received[i]->data(), data_size);
    }
    wait_for_communication_complete();
    comm_interface->progress();
    EXPECT_TRUE(comm_interface->recv().empty());
}

TEST_F(MetadataPayloadExchangeTest, SparsePeers) {
    // Ranks only exchange messages with the other ranks of the same parity. With two
    // ranks, every rank has no peers.
    std::vector<Rank> peers;
    for (Rank r = comm->rank() % 2; r < comm->nranks(); r += 2) {
        if (r != comm->rank()) {
            peers.push_back(r);
        }
    }
    reset_exchange(
        [this](BufferResource*, std::size_t size, AllocationMode) {
            return allocate_receive_buffer(size);
        },
        std::chrono::hours{1},
        OpID{46},
        nullptr,
        peers
    );
    GlobalEnvironment->barrier();

    for (Rank peer : peers) {
        comm_interface->send(
            create_test_message(peer, {static_cast<std::uint8_t>(comm->rank())}, 128)
        );
    }
    comm_interface->finish();
    auto received = receive(peers.size());
    ASSERT_EQ(received.size(), peers.size());
    std::vector<Rank> sources;
    for (auto const& msg : received) {
        sources.push_back(msg->peer_rank());
        EXPECT_EQ(
            msg->metadata(), std::vector{static_cast<std::uint8_t>(msg->peer_rank())}
        );
        verify_data_content(msg->data(), 128);
    }
    std::ranges::sort(sources);
    EXPECT_EQ(sources, peers);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, RetainsMessageAfterSend) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 512;
    using AfterSend = MetadataPayloadExchange::AfterSend;

    // Messages 0 and 2 have a payload, message 1 has none, and message 3 is
    // discarded.
    auto const make_message =
        [&](std::uint8_t i, std::size_t size, AfterSend after_send) {
            auto msg = create_test_message(next_rank, {i}, size);
            return std::make_unique<MetadataPayloadExchange::Message>(
                next_rank, msg->release_metadata(), msg->release_data(), after_send
            );
        };
    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    messages.push_back(make_message(0, data_size, AfterSend::RETAIN));
    messages.push_back(make_message(1, 0, AfterSend::RETAIN));
    messages.push_back(make_message(2, 2 * data_size, AfterSend::RETAIN));
    messages.push_back(make_message(3, data_size, AfterSend::DISCARD));
    comm_interface->send(std::move(messages));

    auto received = receive(4);
    auto sent = release_sent(3);
    ASSERT_EQ(sent.size(), 3);
    for (std::uint8_t i = 0; i < 3; ++i) {
        EXPECT_EQ(sent[i]->peer_rank(), next_rank);
        EXPECT_EQ(sent[i]->metadata(), std::vector{i});
    }
    verify_data_content(sent[0]->data(), data_size);
    EXPECT_EQ(sent[1]->data(), nullptr);
    verify_data_content(sent[2]->data(), 2 * data_size);

    ASSERT_EQ(received.size(), 4);
    for (std::uint8_t i = 0; i < 4; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{i});
    }
    wait_for_communication_complete();
    EXPECT_TRUE(comm_interface->release_sent().empty());
}

TEST_F(MetadataPayloadExchangeTest, IsNotIdleUntilReceivedMessageIsReturned) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    comm_interface->send(create_test_message(next_rank, {0x01}, 64));
    comm_interface->finish();
    // After finish(), the exchange is busy until the message has arrived, and then
    // until recv() has returned it.
    for (int i = 0; i < 100; ++i) {
        comm_interface->progress();
        ASSERT_FALSE(comm_interface->is_idle());
        std::this_thread::yield();
    }
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, IsNotIdleUntilRetainedMessageIsReleased) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();

    auto msg = create_test_message(next_rank, {0x01}, 64);
    comm_interface->send(
        std::make_unique<MetadataPayloadExchange::Message>(
            next_rank,
            msg->release_metadata(),
            msg->release_data(),
            MetadataPayloadExchange::AfterSend::RETAIN
        )
    );
    auto received = receive(1);
    // Once every rank has received its message, every send has delivered its data,
    // so progress() detects the completed send. The exchange must stay busy until
    // the retained message is released.
    GlobalEnvironment->barrier();
    for (int i = 0; i < 100; ++i) {
        comm_interface->progress();
        ASSERT_FALSE(comm_interface->is_idle());
        std::this_thread::yield();
    }
    auto sent = release_sent(1);
    ASSERT_EQ(sent.size(), 1);
    finish_and_wait();
}

TEST_F(MetadataPayloadExchangeTest, KeepsForcedReceiveInMemoryWhenDiskMoveDisabled) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr std::size_t data_size = 64;

    TempDir temp_dir;
    auto disk_br = make_disk_br(temp_dir);
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10},
        OpID{42},
        disk_br.get(),
        std::nullopt,
        OnForcedReceiveFn{}
    );
    GlobalEnvironment->barrier();

    comm_interface->send(create_test_message(next_rank, {0x01}, data_size));
    auto received = receive(1);
    ASSERT_EQ(received.size(), 1);
    EXPECT_EQ(received[0]->data()->mem_type(), MemoryType::DEVICE);
    verify_data_content(received[0]->data(), data_size);
    finish_and_wait();
}

// Without a disk resource, `MoveForcedReceiveToDisk` returns the payload unchanged.
TEST_F(MetadataPayloadExchangeTest, MoveForcedReceiveToDiskWithoutDiskResource) {
    constexpr std::size_t data_size = 64;
    auto statistics = Statistics::create();
    auto no_disk_br = BufferResource::create(
        *mr,
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        statistics
    );
    ASSERT_EQ(no_disk_br->disk_resource(), nullptr);
    auto buffer = create_test_message(comm->rank(), {}, data_size)->release_data();
    auto const* const source = buffer.get();

    auto ret = MoveForcedReceiveToDisk{}(no_disk_br.get(), std::move(buffer));
    ASSERT_EQ(ret.get(), source);
    EXPECT_EQ(ret->mem_type(), MemoryType::DEVICE);
    verify_data_content(ret.get(), data_size);
    EXPECT_FALSE(statistics->has_stat("metadata-payload-exchange-moved-to-disk"));
}

// Without disk space, `MoveForcedReceiveToDisk` returns the payload unchanged.
TEST_F(MetadataPayloadExchangeTest, MoveForcedReceiveToDiskWithoutDiskSpace) {
    constexpr std::size_t data_size = 64;
    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br = make_disk_br(temp_dir, 0, statistics);
    auto buffer = create_test_message(comm->rank(), {}, data_size)->release_data();
    auto const* const source = buffer.get();

    auto ret = MoveForcedReceiveToDisk{}(disk_br.get(), std::move(buffer));
    ASSERT_EQ(ret.get(), source);
    EXPECT_EQ(ret->mem_type(), MemoryType::DEVICE);
    verify_data_content(ret.get(), data_size);
    EXPECT_FALSE(statistics->has_stat("metadata-payload-exchange-moved-to-disk"));
}

// With disk space, `MoveForcedReceiveToDisk` returns the payload moved to disk and
// records the moved bytes.
TEST_F(MetadataPayloadExchangeTest, MoveForcedReceiveToDiskMovesToDisk) {
    constexpr std::size_t data_size = 64;
    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br =
        make_disk_br(temp_dir, std::numeric_limits<std::int64_t>::max(), statistics);
    auto buffer = create_test_message(comm->rank(), {}, data_size)->release_data();

    auto on_disk = MoveForcedReceiveToDisk{}(disk_br.get(), std::move(buffer));
    ASSERT_NE(on_disk, nullptr);
    EXPECT_EQ(on_disk->mem_type(), MemoryType::DISK);
    auto const stat = statistics->get_stat("metadata-payload-exchange-moved-to-disk");
    EXPECT_EQ(stat.count(), 1);
    EXPECT_EQ(stat.value(), data_size);

    auto host_res = disk_br->reserve_or_fail(data_size, MemoryType::HOST);
    auto in_memory = disk_br->move(std::move(on_disk), host_res);
    in_memory->stream().sync();
    verify_data_content(in_memory.get(), data_size);
}

// If the move to disk throws, `MoveForcedReceiveToDisk` leaves the payload intact.
TEST_F(MetadataPayloadExchangeTest, MoveForcedReceiveToDiskKeepsPayloadIfMoveThrows) {
    constexpr std::size_t data_size = 64;
    TempDir temp_dir;
    auto statistics = Statistics::create();
    auto disk_br =
        make_disk_br(temp_dir, std::numeric_limits<std::int64_t>::max(), statistics);
    auto buffer = create_test_message(comm->rank(), {}, data_size)->release_data();
    auto const* const source = buffer.get();

    // The disk reservation succeeds, the copy then fails because the source is locked
    // (`Buffer::data()` throws).
    std::ignore = buffer->exclusive_data_access();
    EXPECT_THROW(
        std::ignore = MoveForcedReceiveToDisk{}(disk_br.get(), std::move(buffer)),
        std::logic_error
    );
    // NOLINTNEXTLINE(bugprone-use-after-move)
    ASSERT_EQ(buffer.get(), source);
    EXPECT_EQ(buffer->mem_type(), MemoryType::DEVICE);
    EXPECT_FALSE(statistics->has_stat("metadata-payload-exchange-moved-to-disk"));
    // The file of the failed destination is removed.
    EXPECT_TRUE(std::filesystem::is_empty(disk_br->disk_resource()->directory()));
    buffer->unlock();
    verify_data_content(buffer.get(), data_size);
}

// `on_forced_receive` is only called for payloads whose receive buffer was forced, and
// the payload it returns is delivered.
TEST_F(MetadataPayloadExchangeTest, CallsOnForcedReceiveOnlyForForcedReceives) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    Rank const next_rank = (comm->rank() + 1) % comm->nranks();
    constexpr int num_messages = 3;
    constexpr std::size_t forced_size = 64;

    // Only the first message has to wait for the timeout and is forced. The later
    // messages wait behind it, but their allocations never fail, so they are never
    // forced. `on_forced_receive` moves the forced payload to host memory.
    std::vector<std::size_t> forced_sizes;
    reset_exchange(
        [&](BufferResource*,
            std::size_t size,
            AllocationMode mode) -> std::unique_ptr<Buffer> {
            if (size == forced_size && mode == AllocationMode::MAY_FAIL) {
                return nullptr;
            }
            return allocate_receive_buffer(size);
        },
        std::chrono::milliseconds{10},
        OpID{42},
        nullptr,
        std::nullopt,
        [&](BufferResource* exchange_br,
            std::unique_ptr<Buffer>&& buffer) -> std::unique_ptr<Buffer> {
            EXPECT_EQ(exchange_br, br.get());
            forced_sizes.push_back(buffer->size);
            auto res = exchange_br->reserve_or_fail(buffer->size, MemoryType::HOST);
            return exchange_br->move(std::move(buffer), res);
        }
    );
    GlobalEnvironment->barrier();

    std::vector<std::unique_ptr<MetadataPayloadExchange::Message>> messages;
    for (int i = 0; i < num_messages; ++i) {
        messages.push_back(create_test_message(
            next_rank,
            {static_cast<std::uint8_t>(i)},
            forced_size * safe_cast<std::size_t>(i + 1)
        ));
    }
    comm_interface->send(std::move(messages));

    auto received = receive(num_messages);
    ASSERT_EQ(received.size(), num_messages);
    EXPECT_EQ(forced_sizes, std::vector<std::size_t>{forced_size});
    for (int i = 0; i < num_messages; ++i) {
        EXPECT_EQ(received[i]->metadata(), std::vector{static_cast<std::uint8_t>(i)});
        EXPECT_EQ(
            received[i]->data()->mem_type(),
            i == 0 ? MemoryType::HOST : MemoryType::DEVICE
        );
        received[i]->data()->stream().sync();
        verify_data_content(
            received[i]->data(), forced_size * safe_cast<std::size_t>(i + 1)
        );
    }
    finish_and_wait();
}

// An exception thrown by `on_forced_receive` propagates out of `progress()`.
TEST_F(MetadataPayloadExchangeTest, ThrowingOnForcedReceivePropagatesFromProgress) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    int num_calls{0};
    auto const result = force_receive_until_progress_throws<std::runtime_error>(
        [&](BufferResource*,
            std::unique_ptr<Buffer>&& buffer) -> std::unique_ptr<Buffer> {
            ++num_calls;
            EXPECT_NE(buffer, nullptr);
            throw std::runtime_error("forced receive failed");
        }
    );
    if (!result.is_receiver) {
        EXPECT_EQ(num_calls, 0);
        return;
    }
    ASSERT_TRUE(result.what.has_value())
        << "progress() did not throw within the deadline";
    EXPECT_EQ(*result.what, "forced receive failed");
    EXPECT_EQ(num_calls, 1);
}

// `on_forced_receive` must not return `nullptr`.
TEST_F(MetadataPayloadExchangeTest, OnForcedReceiveReturningNullptrThrows) {
    if (comm->nranks() < 2) {
        GTEST_SKIP() << "Test requires at least 2 ranks";
    }
    auto const result = force_receive_until_progress_throws<std::logic_error>(
        [](BufferResource*, std::unique_ptr<Buffer>&&) -> std::unique_ptr<Buffer> {
            return nullptr;
        }
    );
    if (!result.is_receiver) {
        return;
    }
    ASSERT_TRUE(result.what.has_value())
        << "progress() did not throw within the deadline";
    EXPECT_THAT(*result.what, ::testing::HasSubstr("on_forced_receive returned nullptr"));
}

TEST_F(MetadataPayloadExchangeTest, RejectsEmptyAllocator) {
    EXPECT_THROW(
        TagMetadataPayloadExchange(
            GlobalEnvironment->comm_,
            OpID{44},
            all_remote_ranks(*comm),
            ReceiveBufferPolicy{},
            std::chrono::hours{1},
            br.get()
        ),
        std::invalid_argument
    );
}

TEST_F(MetadataPayloadExchangeTest, HeadroomRequestingAllocatorAllocates) {
    HeadroomRequestingAllocator allocate;
    // With memory available, the allocation is made in device memory.
    auto buffer = allocate(br.get(), 128, AllocationMode::MAY_FAIL);
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->size, 128);
    EXPECT_EQ(buffer->mem_type(), MemoryType::DEVICE);

    // Without memory available, the allocation fails unless it must succeed, in which
    // case host memory is overbooked.
    auto const make_full_br = [&](AllowOverbooking allow_overbooking) {
        return BufferResource::create(
            *mr,
            PinnedMemoryDisabled,
            {{MemoryType::DEVICE, 0}, {MemoryType::HOST, 0}},
            std::nullopt,
            std::make_shared<StreamPool>(1),
            Statistics::disabled(),
            std::nullopt,
            std::chrono::milliseconds{100},
            allow_overbooking
        );
    };
    // An allocator allocates from one buffer resource, so each gets its own.
    auto full_br = make_full_br(AllowOverbooking::YES);
    HeadroomRequestingAllocator allocate_full;
    EXPECT_EQ(allocate_full(full_br.get(), 128, AllocationMode::MAY_FAIL), nullptr);
    buffer = allocate_full(full_br.get(), 128, AllocationMode::MUST_SUCCEED);
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->size, 128);
    EXPECT_EQ(buffer->mem_type(), MemoryType::HOST);

    auto strict_br = make_full_br(AllowOverbooking::NO);
    HeadroomRequestingAllocator allocate_strict;
    EXPECT_EQ(allocate_strict(strict_br.get(), 128, AllocationMode::MAY_FAIL), nullptr);
    EXPECT_THROW(
        std::ignore = allocate_strict(strict_br.get(), 128, AllocationMode::MUST_SUCCEED),
        std::runtime_error
    );
}
