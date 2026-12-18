/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rapidsmpf/memory/content_description.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>
#include <rapidsmpf/streaming/core/leaf_actor.hpp>
#include <rapidsmpf/streaming/core/message.hpp>

#include "../utils.hpp"
#include "base_streaming_fixture.hpp"

using namespace rapidsmpf::streaming;

namespace {
std::vector<Message> make_int_messages(std::size_t n) {
    std::vector<Message> messages;
    messages.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        messages.emplace_back(
            i,
            std::make_unique<int>(i),
            // So we can check the metrics record it
            rapidsmpf::ContentDescription{
                {{rapidsmpf::MemoryType::DEVICE, i % 2 == 0 ? sizeof(int) : 0},
                 {rapidsmpf::MemoryType::HOST, i % 2 == 1 ? sizeof(int) : 0}},
                rapidsmpf::ContentDescription::Spillable::NO
            }
        );
    }
    return messages;
}
}  // namespace

using StreamingChannel = BaseStreamingFixture;

TEST_F(StreamingChannel, DataRoundTripWithoutMetadata) {
    auto ch = ctx->create_channel();
    std::vector<Message> outputs;
    std::vector<Actor> actors;
    static constexpr std::size_t num_messages = 4;
    actors.emplace_back(actor::push_to_channel(ctx, ch, make_int_messages(num_messages)));
    actors.emplace_back(actor::pull_from_channel(ctx, ch, outputs));
    run_actor_network(std::move(actors));

    ASSERT_EQ(outputs.size(), num_messages);
    auto metrics = ch->metrics();
    EXPECT_EQ(metrics.message_count, num_messages);
    EXPECT_EQ(metrics.spillable_count, 0);
    EXPECT_EQ(
        metrics.send_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::DEVICE)],
        num_messages / 2 * sizeof(int)
    );
    EXPECT_EQ(
        metrics.send_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::HOST)],
        num_messages / 2 * sizeof(int)
    );
    EXPECT_EQ(
        metrics.send_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::PINNED_HOST)],
        0
    );
    EXPECT_EQ(
        metrics.recv_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::DEVICE)],
        num_messages / 2 * sizeof(int)
    );
    EXPECT_EQ(
        metrics.recv_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::HOST)],
        num_messages / 2 * sizeof(int)
    );
    EXPECT_EQ(
        metrics.recv_bytes[static_cast<std::size_t>(rapidsmpf::MemoryType::PINNED_HOST)],
        0
    );
    for (int i = 0; i < static_cast<int>(num_messages); ++i) {
        EXPECT_EQ(outputs[static_cast<std::size_t>(i)].release<int>(), i);
    }
}

TEST_F(StreamingChannel, MetadataSendReceiveAndShutdown) {
    auto ch = ctx->create_channel();
    std::vector<Message> metadata_outputs;
    std::vector<Message> data_outputs;
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        auto meta_task = [&]() -> Actor {
            co_await ch->send_metadata(Message{0, std::make_unique<int>(10), {}});
            co_await ch->send_metadata(Message{1, std::make_unique<int>(20), {}});
            co_await ch->drain_metadata(ctx->executor());
        };
        auto send_task = [&]() -> Actor {
            co_await ch->send(Message{0, std::make_unique<int>(1), {}});
            co_await ch->send(Message{1, std::make_unique<int>(2), {}});
            co_await ch->drain(ctx->executor());
        };
        coro_results(co_await coro::when_all(meta_task(), send_task()));
    };

    auto consumer = [this, ch, &metadata_outputs, &data_outputs]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        while (true) {
            auto msg = co_await ch->receive_metadata();
            if (msg.empty()) {
                break;
            }
            metadata_outputs.push_back(std::move(msg));
        }

        while (true) {
            auto msg = co_await ch->receive();
            if (msg.empty()) {
                break;
            }
            data_outputs.push_back(std::move(msg));
        }
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    run_actor_network(std::move(actors));

    ASSERT_EQ(metadata_outputs.size(), 2U);
    EXPECT_EQ(metadata_outputs[0].get<int>(), 10);
    EXPECT_EQ(metadata_outputs[1].get<int>(), 20);

    ASSERT_EQ(data_outputs.size(), 2U);
    EXPECT_EQ(data_outputs[0].get<int>(), 1);
    EXPECT_EQ(data_outputs[1].get<int>(), 2);
}

TEST_F(StreamingChannel, DataOnlyWithMetadataShutdown) {
    auto ch = ctx->create_channel();
    std::vector<Message> data_outputs;
    std::vector<Message> metadata_outputs;
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        co_await ch->shutdown_metadata();
        co_await ch->send(
            Message{0, std::make_unique<int>(10), rapidsmpf::ContentDescription{}}
        );
        co_await ch->send(
            Message{1, std::make_unique<int>(20), rapidsmpf::ContentDescription{}}
        );
        co_await ch->drain(ctx->executor());
    };

    auto consumer = [this, ch, &metadata_outputs, &data_outputs]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        while (true) {
            auto msg = co_await ch->receive_metadata();
            if (msg.empty()) {
                break;
            }
            metadata_outputs.push_back(std::move(msg));
        }

        while (true) {
            auto msg = co_await ch->receive();
            if (msg.empty()) {
                break;
            }
            data_outputs.push_back(std::move(msg));
        }
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    run_actor_network(std::move(actors));

    EXPECT_TRUE(metadata_outputs.empty());
    ASSERT_EQ(data_outputs.size(), 2U);
    EXPECT_EQ(data_outputs[0].get<int>(), 10);
    EXPECT_EQ(data_outputs[1].get<int>(), 20);
}

TEST_F(StreamingChannel, MetadataOnlyWithDataShutdown) {
    auto ch = ctx->create_channel();
    std::vector<Message> metadata_outputs;
    std::vector<Message> data_outputs;
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        co_await ch->send_metadata(
            Message{0, std::make_unique<int>(10), rapidsmpf::ContentDescription{}}
        );
        co_await ch->send_metadata(
            Message{1, std::make_unique<int>(20), rapidsmpf::ContentDescription{}}
        );
        co_await ch->drain(ctx->executor());
    };

    auto consumer = [this, ch, &metadata_outputs, &data_outputs]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        while (true) {
            auto msg = co_await ch->receive_metadata();
            if (msg.empty()) {
                break;
            }
            metadata_outputs.push_back(std::move(msg));
        }

        while (true) {
            auto msg = co_await ch->receive();
            if (msg.empty()) {
                break;
            }
            data_outputs.push_back(std::move(msg));
        }
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    run_actor_network(std::move(actors));

    ASSERT_EQ(metadata_outputs.size(), 2U);
    EXPECT_EQ(metadata_outputs[0].get<int>(), 10);
    EXPECT_EQ(metadata_outputs[1].get<int>(), 20);
    EXPECT_TRUE(data_outputs.empty());
}

TEST_F(StreamingChannel, ConsumerIgnoresMetadata) {
    auto ch = ctx->create_channel();
    std::vector<Message> data_outputs;
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();

        co_await ch->send_metadata(
            Message{0, std::make_unique<int>(10), rapidsmpf::ContentDescription{}}
        );
        co_await ch->send_metadata(
            Message{0, std::make_unique<int>(20), rapidsmpf::ContentDescription{}}
        );
        co_await ch->send(
            Message{1, std::make_unique<int>(30), rapidsmpf::ContentDescription{}}
        );
        co_await ch->drain(ctx->executor());
    };

    auto consumer = [this, ch, &data_outputs]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        while (true) {
            auto msg = co_await ch->receive();
            if (msg.empty()) {
                break;
            }
            data_outputs.push_back(std::move(msg));
        }
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    run_actor_network(std::move(actors));

    EXPECT_EQ(data_outputs.size(), 1U);
    EXPECT_EQ(data_outputs[0].get<int>(), 30);
}

TEST_F(StreamingChannel, ProducerThrowsWithMetadata) {
    auto ch = ctx->create_channel();
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        co_await ch->send_metadata(
            Message{0, std::make_unique<int>(31), rapidsmpf::ContentDescription{}}
        );
        throw std::runtime_error("producer failed");
    };

    auto consumer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        while (true) {
            auto msg = co_await ch->receive_metadata();
            if (msg.empty()) {
                break;
            }
        }
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    EXPECT_THROW(run_actor_network(std::move(actors)), std::runtime_error);
}

TEST_F(StreamingChannel, ConsumerThrowsWithMetadata) {
    auto ch = ctx->create_channel();
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        co_await ch->send_metadata(
            Message{0, std::make_unique<int>(10), rapidsmpf::ContentDescription{}}
        );
        co_await ch->drain(ctx->executor());
    };

    auto consumer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        throw std::runtime_error("consumer failed");
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    EXPECT_THROW(run_actor_network(std::move(actors)), std::runtime_error);
}

TEST_F(StreamingChannel, ProducerAndConsumerThrow) {
    auto ch = ctx->create_channel();
    std::vector<Actor> actors;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        throw std::runtime_error("producer failed");
    };

    auto consumer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        throw std::runtime_error("consumer failed");
    };

    actors.emplace_back(producer());
    actors.emplace_back(consumer());
    EXPECT_THROW(run_actor_network(std::move(actors)), std::runtime_error);
}

// A send that fails because the channel is shut down discards its message.
TEST_F(StreamingChannel, SendAfterShutdownLeavesNoMessage) {
    auto ch = ctx->create_channel();
    coro::sync_wait(ch->shutdown());
    bool const sent = coro::sync_wait(ch->send(Message{0, std::make_unique<int>(1), {}}));
    EXPECT_FALSE(sent);
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(), ::testing::IsEmpty()
    );
}

// A send that is suspended (the slot is full) when the channel is shut down discards
// its message.
TEST_F(StreamingChannel, SuspendedSendAtShutdownLeavesNoMessage) {
    auto ch = ctx->create_channel();
    // Fill the single slot so the next send suspends.
    EXPECT_TRUE(coro::sync_wait(ch->send(Message{0, std::make_unique<int>(1), {}})));
    bool sent = true;
    auto send_task = [&]() -> Actor {
        sent = co_await ch->send(Message{1, std::make_unique<int>(2), {}});
    };
    auto shutdown_task = [&]() -> Actor { co_await ch->shutdown(); };
    coro_results(coro::sync_wait(coro::when_all(send_task(), shutdown_task())));
    EXPECT_FALSE(sent);
    // The failed send discarded its message. The message in the slot is discarded
    // when the channel is destroyed.
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(),
        ::testing::ElementsAre(::testing::Key(0))
    );
    ch.reset();
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(), ::testing::IsEmpty()
    );
}

// A message the channel holds when it is shut down is discarded when the channel is
// destroyed.
TEST_F(StreamingChannel, ShutdownWithPendingMessageLeavesNoMessage) {
    {
        auto ch = ctx->create_channel();
        EXPECT_TRUE(coro::sync_wait(ch->send(Message{0, std::make_unique<int>(1), {}})));
        coro::sync_wait(ch->shutdown());
    }
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(), ::testing::IsEmpty()
    );
}

// A channel destroyed without being drained or shut down discards the message it
// still holds.
TEST_F(StreamingChannel, DestroyWithPendingMessageLeavesNoMessage) {
    {
        auto ch = ctx->create_channel();
        EXPECT_TRUE(coro::sync_wait(ch->send(Message{0, std::make_unique<int>(1), {}})));
    }
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(), ::testing::IsEmpty()
    );
}

TEST_F(StreamingChannel, ChannelOutlivesContextShutdown) {
    auto ch = ctx->create_channel();
    auto payload = std::make_shared<int>(42);
    std::weak_ptr<int> weak_payload = payload;
    EXPECT_TRUE(
        coro::sync_wait(ch->send(
            Message{0, std::make_unique<std::shared_ptr<int>>(std::move(payload)), {}}
        ))
    );
    coro::sync_wait(ch->shutdown());

    // Python reference cycles can keep the channel alive past context shutdown.
    ctx->shutdown();
    EXPECT_TRUE(weak_payload.expired());
    ch.reset();
}

// A channel message whose spill failed is discarded without an error when the channel
// is shut down and destroyed.
TEST_F(StreamingChannel, ShutdownAfterFailedSpillLeavesNoMessage) {
    auto cd = rapidsmpf::ContentDescription{
        {{rapidsmpf::MemoryType::DEVICE, sizeof(int)}},
        rapidsmpf::ContentDescription::Spillable::YES
    };
    // `Message::move()` resets the message when the callback throws, so the spill
    // loses the payload.
    Message::Callbacks callbacks{
        .move = [](Message&&, rapidsmpf::MemoryReservation&) -> Message {
            throw std::runtime_error("move failed");
        }
    };
    auto sm = ctx->spillable_messages();
    {
        auto ch = ctx->create_channel();
        EXPECT_TRUE(
            coro::sync_wait(
                ch->send(Message{0, std::make_unique<int>(1), cd, std::move(callbacks)})
            )
        );
        auto const mid = sm->get_content_descriptions().begin()->first;
        EXPECT_THROW(
            std::ignore = sm->spill(mid, br.get(), rapidsmpf::SpillRecorder{*br}),
            std::runtime_error
        );
        coro::sync_wait(ch->shutdown());
    }
    EXPECT_THAT(sm->get_content_descriptions(), ::testing::IsEmpty());
}

// A drain delivers every message in send order and leaves nothing in
// `SpillableMessages`.
TEST_F(StreamingChannel, DrainDeliversEverything) {
    static constexpr std::uint64_t num_messages = 32;
    auto ch = ctx->create_channel();
    std::vector<Message> outputs;

    auto producer = [this, ch]() -> Actor {
        ShutdownAtExit c{ch};
        co_await ctx->executor()->schedule();
        for (std::uint64_t i = 0; i < num_messages; ++i) {
            EXPECT_TRUE(co_await ch->send(Message{i, std::make_unique<int>(0), {}}));
        }
        co_await ch->drain(ctx->executor());
    };

    std::vector<Actor> actors;
    actors.emplace_back(producer());
    actors.emplace_back(actor::pull_from_channel(ctx, ch, outputs));
    run_actor_network(std::move(actors));

    ASSERT_EQ(outputs.size(), num_messages);
    for (std::uint64_t i = 0; i < num_messages; ++i) {
        EXPECT_EQ(outputs[i].sequence_number(), i);
    }
    EXPECT_THAT(
        ctx->spillable_messages()->get_content_descriptions(), ::testing::IsEmpty()
    );
}

class StreamingChannelThreads : public BaseStreamingFixture {
  public:
    void SetUp() override {
        SetUpWithThreads(4);
    }
};

// A consumer that shuts a channel down while its producer drains the channel stops the
// drain, however the two interleave.
TEST_F(StreamingChannelThreads, ShutdownStopsConcurrentDrain) {
    for (std::uint64_t i = 0; i < 2000; ++i) {
        auto ch = ctx->create_channel();
        auto producer = [this, ch, i]() -> Actor {
            co_await ctx->executor()->schedule();
            // Fails if the consumer has already shut the channel down.
            std::ignore = co_await ch->send(Message{i, std::make_unique<int>(0), {}});
            co_await ch->drain(ctx->executor());
        };
        auto consumer = [this, ch]() -> Actor {
            co_await ctx->executor()->schedule();
            co_await ch->shutdown();
        };
        run_or_abort("iteration " + std::to_string(i), [&] {
            std::vector<Actor> actors;
            actors.emplace_back(producer());
            actors.emplace_back(consumer());
            run_actor_network(std::move(actors));
        });
    }
}
