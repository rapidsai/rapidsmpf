/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <atomic>
#include <iostream>
#include <sstream>
#include <unordered_set>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cuda/stream>

#include <coro/coro.hpp>

#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/pinned_memory_resource.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>
#include <rapidsmpf/streaming/core/fanout.hpp>
#include <rapidsmpf/streaming/core/leaf_actor.hpp>

#include "../utils.hpp"
#include "base_streaming_fixture.hpp"

using namespace rapidsmpf;
using namespace rapidsmpf::streaming;
namespace actor = rapidsmpf::streaming::actor;
using rapidsmpf::streaming::actor::FanoutPolicy;

/**
 * @brief Helper to make a sequence of Message<int> with values [0, n).
 *
 * @param n Number of messages.
 * @param copy_counter If not null, incremented on every message copy.
 */
std::vector<Message> make_int_inputs(int n, std::atomic<int>* copy_counter = nullptr) {
    std::vector<Message> inputs;
    inputs.reserve(n);

    Message::Callbacks callbacks{
        .copy = [copy_counter](Message const& msg, MemoryReservation&) {
            if (copy_counter != nullptr) {
                copy_counter->fetch_add(1, std::memory_order_relaxed);
            }
            return Message{
                msg.sequence_number(),
                std::make_unique<int>(msg.get<int>()),
                ContentDescription{},
                msg.callbacks()
            };
        }
    };

    for (int i = 0; i < n; ++i) {
        inputs.emplace_back(i, std::make_unique<int>(i), ContentDescription{}, callbacks);
    }
    return inputs;
}

/**
 * @brief Helper to make a sequence of Message<Buffer>s where each buffer contains 1024
 * values of int [i, i + 1024).
 *
 * @param n Number of messages.
 * @param br Buffer resource.
 * @param mem_type Memory type of the input buffers.
 */
std::vector<Message> make_buffer_inputs(
    int n, rapidsmpf::BufferResource& br, MemoryType mem_type = MemoryType::DEVICE
) {
    std::vector<Message> inputs;
    inputs.reserve(n);

    Message::Callbacks callbacks{.copy = [&](Message const& msg, MemoryReservation& res) {
        auto stream = br.stream_pool()->get_stream();
        auto const cd = msg.content_description();
        auto buf_cpy = br.make_buffer(cd.content_size(), stream, res);
        // cd needs to be updated to reflect the new buffer
        ContentDescription new_cd{
            {{buf_cpy->mem_type(), buf_cpy->size}}, ContentDescription::Spillable::YES
        };
        rapidsmpf::buffer_copy(
            br.statistics(), *buf_cpy, msg.get<Buffer>(), cd.content_size()
        );
        return Message{
            msg.sequence_number(), std::move(buf_cpy), std::move(new_cd), msg.callbacks()
        };
    }};
    for (int i = 0; i < n; ++i) {
        std::vector<int> values(1024, 0);
        std::iota(values.begin(), values.end(), i);
        cuda::stream_ref stream = br.stream_pool()->get_stream();
        // allocate outside of buffer resource
        auto buffer = br.move(
            std::make_unique<rmm::device_buffer>(
                values.data(), values.size() * sizeof(int), stream
            ),
            stream
        );
        // If the copy to the device buffer is actually stream ordered, the host values
        // might go out of scope before the copy completes.
        stream.sync();
        if (mem_type != MemoryType::DEVICE) {
            auto res = br.reserve_or_fail(buffer->size, mem_type);
            buffer = br.move(std::move(buffer), res);
        }
        ContentDescription cd{
            std::ranges::single_view{std::pair{mem_type, 1024 * sizeof(int)}},
            ContentDescription::Spillable::YES
        };
        inputs.emplace_back(i, std::move(buffer), cd, callbacks);
    }
    return inputs;
}

std::string policy_to_string(FanoutPolicy policy) {
    switch (policy) {
    case FanoutPolicy::BOUNDED:
        return "bounded";
    case FanoutPolicy::UNBOUNDED:
        return "unbounded";
    default:
        return "unknown";
    }
}

using BaseStreamingFanout = BaseStreamingFixture;

TEST_F(BaseStreamingFanout, InvalidNumberOfOutputChannels) {
    auto in = ctx->create_channel();
    std::vector<std::shared_ptr<Channel>> out_chs;
    out_chs.push_back(ctx->create_channel());
    EXPECT_THROW(
        std::ignore = actor::fanout(ctx, in, out_chs, FanoutPolicy::BOUNDED),
        std::invalid_argument
    );
}

class StreamingFanout
    : public BaseStreamingFixture,
      public ::testing::WithParamInterface<std::tuple<FanoutPolicy, int, int, int>> {
  public:
    void SetUp() override {
        std::tie(policy, num_threads, num_out_chs, num_msgs) = GetParam();
        SetUpWithThreads(num_threads);

        // restrict fanout tests to single communicator mode to reduce test runtime
        if (GlobalEnvironment->type() != TestEnvironmentType::SINGLE) {
            GTEST_SKIP() << "Skipping test in non-single communicator mode";
        }
    }

    FanoutPolicy policy;
    int num_threads;
    int num_out_chs;
    int num_msgs;
};

INSTANTIATE_TEST_SUITE_P(
    StreamingFanout,
    StreamingFanout,
    ::testing::Combine(
        ::testing::Values(FanoutPolicy::BOUNDED, FanoutPolicy::UNBOUNDED),
        ::testing::Values(1, 4),  // number of threads
        ::testing::Values(2, 4),  // number of output channels
        ::testing::Values(10, 100)  // number of messages
    ),
    [](testing::TestParamInfo<StreamingFanout::ParamType> const& info) {
        return "policy_" + policy_to_string(std::get<0>(info.param)) + "_nthreads_"
               + std::to_string(std::get<1>(info.param)) + "_nch_out_"
               + std::to_string(std::get<2>(info.param)) + "_nmsgs_"
               + std::to_string(std::get<3>(info.param));
    }
);

TEST_P(StreamingFanout, SinkPerChannel) {
    auto inputs = make_int_inputs(num_msgs);

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.emplace_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

        for (int i = 0; i < num_out_chs; ++i) {
            actors.emplace_back(actor::pull_from_channel(ctx, out_chs[i], outs[i]));
        }

        run_actor_network(std::move(actors));
    }

    for (int c = 0; c < num_out_chs; ++c) {
        // Validate sizes
        EXPECT_EQ(outs[c].size(), static_cast<std::size_t>(num_msgs));

        // Validate ordering/content and that shallow copies share the same underlying
        // object
        for (int i = 0; i < num_msgs; ++i) {
            SCOPED_TRACE("channel " + std::to_string(c) + " idx " + std::to_string(i));
            EXPECT_EQ(i, outs[c][i].get<int>());
        }
    }
}

TEST_P(StreamingFanout, SinkPerChannel_Buffer) {
    auto inputs = make_buffer_inputs(num_msgs, *ctx->br());

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.emplace_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

        for (int i = 0; i < num_out_chs; ++i) {
            actors.emplace_back(actor::pull_from_channel(ctx, out_chs[i], outs[i]));
        }

        run_actor_network(std::move(actors));
    }

    for (int c = 0; c < num_out_chs; ++c) {
        // Validate sizes
        EXPECT_EQ(outs[c].size(), static_cast<std::size_t>(num_msgs));

        // Validate ordering/content and that shallow copies share the same underlying
        // object
        for (int i = 0; i < num_msgs; ++i) {
            SCOPED_TRACE("channel " + std::to_string(c) + " idx " + std::to_string(i));
            auto const& buf = outs[c][i].get<Buffer>();
            EXPECT_EQ(1024 * sizeof(int), buf.size);

            std::vector<int> recv(1024);
            buf.stream().sync();
            RAPIDSMPF_CUDA_TRY(
                cudaMemcpy(recv.data(), buf.data(), 1024 * sizeof(int), cudaMemcpyDefault)
            );

            EXPECT_TRUE(std::ranges::equal(std::ranges::views::iota(i, i + 1024), recv));
        }
    }
}

namespace {

/**
 * @brief An actor that pulls and shuts down a channel after a certain number of messages
 * have been received.
 *
 * @param ctx The context to use.
 * @param ch_in The input channel to receive messages from.
 * @param out_messages The output messages to store the received messages in.
 * @param max_messages The maximum number of messages to receive.
 * @return A coroutine representing the task.
 */
Actor shutdown_channel_after_n_messages(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Channel> ch_in,
    std::vector<Message>& out_messages,
    std::size_t max_messages
) {
    ShutdownAtExit c{ch_in};
    co_await ctx->executor()->schedule();

    for (std::size_t i = 0; i < max_messages; ++i) {
        auto msg = co_await ch_in->receive();
        if (msg.empty()) {
            break;
        }
        out_messages.push_back(std::move(msg));
    }
    co_await ch_in->shutdown();
}

Actor throwing_actor(std::shared_ptr<Context> ctx, std::shared_ptr<Channel> ch_out) {
    ShutdownAtExit c{ch_out};
    co_await ctx->executor()->schedule();
    throw std::logic_error("throwing source");
}

}  // namespace

// all channels shutsdown after receiving num_msgs / 2 messages
TEST_P(StreamingFanout, SinkPerChannel_ShutdownHalfWay) {
    auto inputs = make_int_inputs(num_msgs);

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.emplace_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

        for (int i = 0; i < num_out_chs; ++i) {
            actors.emplace_back(
                shutdown_channel_after_n_messages(ctx, out_chs[i], outs[i], num_msgs / 2)
            );
        }

        run_actor_network(std::move(actors));
    }

    for (int c = 0; c < num_out_chs; ++c) {
        EXPECT_EQ(static_cast<std::size_t>(num_msgs / 2), outs[c].size());

        for (int i = 0; i < num_msgs / 2; ++i) {
            SCOPED_TRACE("channel " + std::to_string(c) + " idx " + std::to_string(i));
            EXPECT_EQ(outs[c][i].get<int>(), i);
        }
    }
}

// only odd channels shutdown after receiving num_msgs / 2 messages, others continue to
// receive all messages
TEST_P(StreamingFanout, SinkPerChannel_OddChannelsShutdownHalfWay) {
    auto inputs = make_int_inputs(num_msgs);

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.emplace_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

        for (int i = 0; i < num_out_chs; ++i) {
            if (i % 2 == 0) {
                actors.emplace_back(actor::pull_from_channel(ctx, out_chs[i], outs[i]));
            } else {
                actors.emplace_back(shutdown_channel_after_n_messages(
                    ctx, out_chs[i], outs[i], num_msgs / 2
                ));
            }
        }

        run_actor_network(std::move(actors));
    }

    for (int c = 0; c < num_out_chs; ++c) {
        int expected_size = c % 2 == 0 ? num_msgs : num_msgs / 2;
        EXPECT_EQ(outs[c].size(), expected_size);

        for (int i = 0; i < expected_size; ++i) {
            SCOPED_TRACE("channel " + std::to_string(c) + " idx " + std::to_string(i));
            EXPECT_EQ(outs[c][i].get<int>(), i);
        }
    }
}

class ThrowingStreamingFanout : public StreamingFanout {};

INSTANTIATE_TEST_SUITE_P(
    ThrowingStreamingFanout,
    ThrowingStreamingFanout,
    ::testing::Combine(
        ::testing::Values(FanoutPolicy::BOUNDED, FanoutPolicy::UNBOUNDED),
        ::testing::Values(1, 4),  // number of threads
        ::testing::Values(4),  // number of output channels
        ::testing::Values(10)  // number of messages
    ),
    [](testing::TestParamInfo<StreamingFanout::ParamType> const& info) {
        return "policy_" + policy_to_string(std::get<0>(info.param)) + "_nthreads_"
               + std::to_string(std::get<1>(info.param)) + "_nch_out_"
               + std::to_string(std::get<2>(info.param)) + "_nmsgs_"
               + std::to_string(std::get<3>(info.param));
    }
);

// tests that throwing a source actor propagates the error to the pipeline. This test will
// throw, but it should not hang.
TEST_P(ThrowingStreamingFanout, ThrowingSource) {
    std::vector<Actor> actors;

    auto in = ctx->create_channel();
    actors.emplace_back(throwing_actor(ctx, in));

    std::vector<std::shared_ptr<Channel>> out_chs;
    for (int i = 0; i < num_out_chs; ++i) {
        out_chs.emplace_back(ctx->create_channel());
    }

    actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

    std::vector<Message> dummy_out;
    for (int i = 0; i < num_out_chs; ++i) {
        actors.emplace_back(actor::pull_from_channel(ctx, out_chs[i], dummy_out));
    }

    EXPECT_THROW(run_actor_network(std::move(actors)), std::logic_error);
}

// tests that throwing a sink actor propagates the error to the pipeline. This test
// will throw, but it should not hang.
TEST_P(ThrowingStreamingFanout, ThrowingSink) {
    auto inputs = make_int_inputs(num_msgs);

    std::vector<Actor> actors;
    auto in = ctx->create_channel();
    actors.emplace_back(actor::push_to_channel(ctx, in, std::move(inputs)));

    std::vector<std::shared_ptr<Channel>> out_chs;
    for (int i = 0; i < num_out_chs; ++i) {
        out_chs.emplace_back(ctx->create_channel());
    }

    actors.emplace_back(actor::fanout(ctx, in, out_chs, policy));

    std::vector<std::vector<Message>> dummy_outs(num_out_chs);
    for (int i = 0; i < num_out_chs; ++i) {
        if (i == 0) {
            actors.emplace_back(throwing_actor(ctx, out_chs[i]));
        } else {
            actors.emplace_back(actor::pull_from_channel(ctx, out_chs[i], dummy_outs[i]));
        }
    }

    EXPECT_THROW(run_actor_network(std::move(actors)), std::logic_error);
}

namespace {
enum class ConsumePolicy : std::uint8_t {
    CHANNEL_ORDER,  // consume all messages from a single channel before moving to the
                    // next
    MESSAGE_ORDER,  // consume messages from all channels before moving to the next
                    // message
};

Actor many_input_sink(
    std::shared_ptr<Context> ctx,
    std::vector<std::shared_ptr<Channel>> chs,
    ConsumePolicy consume_policy,
    std::vector<std::vector<Message>>& outs
) {
    ShutdownAtExit c{chs};
    co_await ctx->executor()->schedule();

    if (consume_policy == ConsumePolicy::CHANNEL_ORDER) {
        for (std::size_t i = 0; i < chs.size(); ++i) {
            while (true) {
                auto msg = co_await chs[i]->receive();
                if (msg.empty()) {
                    break;
                }
                outs[i].push_back(std::move(msg));
            }
        }
    } else if (consume_policy == ConsumePolicy::MESSAGE_ORDER) {
        std::unordered_set<std::size_t> active_chs{};
        for (std::size_t i = 0; i < chs.size(); ++i) {
            active_chs.insert(i);
        }
        while (!active_chs.empty()) {
            for (auto it = active_chs.begin(); it != active_chs.end();) {
                auto msg = co_await chs[*it]->receive();
                if (msg.empty()) {
                    it = active_chs.erase(it);
                } else {
                    outs[*it].emplace_back(std::move(msg));
                    it++;
                }
            }
        }
    }
}
}  // namespace

class ManyInputSinkStreamingFanout
    : public BaseStreamingFixture,
      public ::testing::WithParamInterface<
          std::tuple<FanoutPolicy, int, int, int, ConsumePolicy>> {
  public:
    void SetUp() override {
        // restrict fanout tests to single communicator mode to reduce test runtime
        if (GlobalEnvironment->type() != TestEnvironmentType::SINGLE) {
            GTEST_SKIP() << "Skipping test in non-single communicator mode";
        }
        std::tie(policy, num_threads, num_out_chs, num_msgs, consume_policy) = GetParam();
        SetUpWithThreads(num_threads);
    }

    FanoutPolicy policy;
    int num_threads;
    int num_out_chs;
    int num_msgs;
    ConsumePolicy consume_policy;
};

INSTANTIATE_TEST_SUITE_P(
    ManyInputSinkStreamingFanout,
    ManyInputSinkStreamingFanout,
    ::testing::ValuesIn([] {
        using Param = ManyInputSinkStreamingFanout::ParamType;
        std::vector<Param> params;

        auto add_params = [&](FanoutPolicy policy, ConsumePolicy consume_policy) {
            for (int num_threads : {1, 4}) {
                for (int num_out_chs : {2, 4}) {
                    for (int num_msgs : {10, 100}) {
                        params.emplace_back(
                            policy, num_threads, num_out_chs, num_msgs, consume_policy
                        );
                    }
                }
            }
        };

        add_params(FanoutPolicy::BOUNDED, ConsumePolicy::MESSAGE_ORDER);
        add_params(FanoutPolicy::UNBOUNDED, ConsumePolicy::CHANNEL_ORDER);
        add_params(FanoutPolicy::UNBOUNDED, ConsumePolicy::MESSAGE_ORDER);
        return params;
    }()),
    [](testing::TestParamInfo<ManyInputSinkStreamingFanout::ParamType> const& info) {
        return "policy_" + policy_to_string(std::get<0>(info.param)) + "_nthreads_"
               + std::to_string(std::get<1>(info.param)) + "_nch_out_"
               + std::to_string(std::get<2>(info.param)) + "_nmsgs_"
               + std::to_string(std::get<3>(info.param)) + "_consume_"
               + (std::get<4>(info.param) == ConsumePolicy::CHANNEL_ORDER
                      ? "channel_order"
                      : "message_order");
    }
);

TEST_P(ManyInputSinkStreamingFanout, Run) {
    auto inputs = make_int_inputs(num_msgs);

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.push_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.push_back(actor::fanout(ctx, in, out_chs, policy));

        actors.push_back(many_input_sink(ctx, out_chs, consume_policy, outs));

        run_actor_network(std::move(actors));
    }

    std::vector<int> expected(num_msgs);
    std::iota(expected.begin(), expected.end(), 0);
    for (int c = 0; c < num_out_chs; ++c) {
        SCOPED_TRACE("channel " + std::to_string(c));
        std::vector<int> actual;
        actual.reserve(outs[c].size());
        std::ranges::transform(outs[c], std::back_inserter(actual), [](const Message& m) {
            return m.get<int>();
        });
        EXPECT_EQ(expected, actual);
    }
}

class StreamingFanoutWithMemType
    : public BaseStreamingFixture,
      public ::testing::WithParamInterface<std::tuple<MemoryType, MemoryType>> {
  public:
    void SetUp() override {
        std::tie(src_mem_type, dest_mem_type) = GetParam();
        auto pinned_pool_properties = PinnedMemoryDisabled;
        if (src_mem_type == MemoryType::PINNED_HOST
            || dest_mem_type == MemoryType::PINNED_HOST)
        {
            if (!is_pinned_memory_resources_supported()) {
                GTEST_SKIP() << "Pinned host memory is not supported on this system";
            }
            pinned_pool_properties = PinnedPoolProperties{};
        }

        // disable the periodic spill thread, so nothing spills in the background
        SetUpWithThreads(
            4, std::move(pinned_pool_properties), {}, std::nullopt, spill_dir.path()
        );
    }

    TempDir spill_dir;
    MemoryType src_mem_type;
    MemoryType dest_mem_type;
};

INSTANTIATE_TEST_SUITE_P(
    StreamingFanoutWithMemType,
    StreamingFanoutWithMemType,
    // All (src, dest) pairs where dest is not of higher priority than src: fanout
    // allocates copies in the source memory type or a lower-priority one.
    ::testing::ValuesIn([] {
        std::vector<std::tuple<MemoryType, MemoryType>> pairs;
        for (auto src : MEMORY_TYPES) {
            for (auto dest : preference_leq(src, MEMORY_TYPES)) {
                pairs.emplace_back(src, dest);
            }
        }
        return pairs;
    }()),
    [](testing::TestParamInfo<StreamingFanoutWithMemType::ParamType> const& info) {
        std::ostringstream ss;
        ss << "src_" << std::get<0>(info.param) << "_dest_" << std::get<1>(info.param);
        return ss.str();
    }
);

TEST_P(StreamingFanoutWithMemType, OutputsInDestMemType) {
    auto inputs = make_buffer_inputs(100, *ctx->br(), src_mem_type);

    // Disallow every memory type except the destination, which forces the fanout outputs
    // to be allocated in the destination memory type.
    for (auto mem_type : MEMORY_TYPES) {
        if (mem_type != dest_mem_type) {
            ctx->br()->set_memory_limit(mem_type, 0);
        }
    }

    constexpr int num_out_chs = 4;
    constexpr FanoutPolicy policy = FanoutPolicy::UNBOUNDED;

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.push_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.push_back(actor::fanout(ctx, in, out_chs, policy));
        actors.push_back(
            many_input_sink(ctx, out_chs, ConsumePolicy::CHANNEL_ORDER, outs)
        );

        run_actor_network(std::move(actors));
    }

    for (int c = 0; c < num_out_chs; ++c) {
        SCOPED_TRACE("channel " + std::to_string(c));
        ASSERT_EQ(outs[c].size(), 100);
        EXPECT_TRUE(std::ranges::all_of(outs[c], [&](const Message& m) {
            return m.content_description().content_size() == 1024 * sizeof(int);
        }));
    }
    // Copies are allocated in the destination memory type. The original message may be
    // moved to (at most) one channel instead of copied, so at least num_out_chs - 1
    // instances of every message must be in the destination memory type.
    for (std::size_t i = 0; i < 100; ++i) {
        SCOPED_TRACE("message " + std::to_string(i));
        int n_in_dest = 0;
        for (int c = 0; c < num_out_chs; ++c) {
            n_in_dest +=
                outs[c][i].content_description().principal_memory_type() == dest_mem_type;
        }
        EXPECT_GE(n_in_dest, num_out_chs - 1);
    }
}

class StreamingFanoutMoves : public BaseStreamingFixture,
                             public ::testing::WithParamInterface<int> {
  public:
    void SetUp() override {
        if (GlobalEnvironment->type() != TestEnvironmentType::SINGLE) {
            GTEST_SKIP() << "Skipping test in non-single communicator mode";
        }
        SetUpWithThreads(GetParam());
    }
};

INSTANTIATE_TEST_SUITE_P(
    StreamingFanoutMoves,
    StreamingFanoutMoves,
    ::testing::Values(1, 4),
    [](testing::TestParamInfo<int> const& info) {
        return "nthreads_" + std::to_string(info.param);
    }
);

// When channels are consumed one after another, the last channel reaches every message
// after the others have finished with it, so the unbounded fanout moves the original to
// it instead of copying.
TEST_P(StreamingFanoutMoves, UnboundedMovesToLastConsumer) {
    constexpr int num_msgs = 100;
    constexpr int num_out_chs = 4;
    std::atomic<int> copies{0};
    auto inputs = make_int_inputs(num_msgs, &copies);

    std::vector<std::vector<Message>> outs(num_out_chs);
    {
        std::vector<Actor> actors;

        auto in = ctx->create_channel();
        actors.push_back(actor::push_to_channel(ctx, in, std::move(inputs)));

        std::vector<std::shared_ptr<Channel>> out_chs;
        for (int i = 0; i < num_out_chs; ++i) {
            out_chs.emplace_back(ctx->create_channel());
        }

        actors.push_back(actor::fanout(ctx, in, out_chs, FanoutPolicy::UNBOUNDED));
        actors.push_back(
            many_input_sink(ctx, out_chs, ConsumePolicy::CHANNEL_ORDER, outs)
        );

        run_actor_network(std::move(actors));
    }

    std::vector<int> expected(num_msgs);
    std::iota(expected.begin(), expected.end(), 0);
    for (int c = 0; c < num_out_chs; ++c) {
        SCOPED_TRACE("channel " + std::to_string(c));
        std::vector<int> actual;
        std::ranges::transform(outs[c], std::back_inserter(actual), [](const Message& m) {
            return m.get<int>();
        });
        EXPECT_EQ(expected, actual);
    }

    EXPECT_GE(copies.load(), (num_out_chs - 1) * num_msgs);
    EXPECT_LT(copies.load(), num_out_chs * num_msgs);
}

// An unbounded fanout discards a staged message whose spill failed, without an error,
// once the channels that still need it are gone.
TEST_F(BaseStreamingFanout, DiscardAfterFailedSpill) {
    auto cd = ContentDescription{
        {{MemoryType::DEVICE, sizeof(int)}}, ContentDescription::Spillable::YES
    };
    Message::Callbacks callbacks{
        .copy =
            [](Message const& msg, MemoryReservation&) {
                return Message{
                    msg.sequence_number(),
                    std::make_unique<int>(msg.get<int>()),
                    ContentDescription{},
                    msg.callbacks()
                };
            },
        // `Message::move()` resets the message when the callback throws, so the spill
        // loses the payload.
        .move = [](Message&&, MemoryReservation&) -> Message {
            throw std::runtime_error("move failed");
        }
    };
    auto make_msg = [&](std::uint64_t seq) {
        return Message{seq, std::make_unique<int>(static_cast<int>(seq)), cd, callbacks};
    };

    auto in = ctx->create_channel();
    std::vector<std::shared_ptr<Channel>> outs{
        ctx->create_channel(), ctx->create_channel()
    };
    auto driver = [&]() -> Actor {
        ShutdownAtExit shutdown{in, outs[0], outs[1]};
        co_await ctx->executor()->schedule();
        // outs[1] is never received from: it holds message 0, so its send task blocks
        // sending message 1 and never reads message 2.
        for (std::uint64_t seq = 0; seq < 3; ++seq) {
            EXPECT_TRUE(co_await in->send(make_msg(seq)));
            EXPECT_EQ((co_await outs[0]->receive()).sequence_number(), seq);
        }
        // outs[0] received a copy of message 2, and outs[1] has not read it, so message
        // 2 is staged and the newest staged message. Spilling it fails and loses it.
        EXPECT_THROW(
            std::ignore =
                ctx->br()->spill_manager().spill(sizeof(int), MemoryType::DEVICE),
            std::runtime_error
        );
        // The blocked send fails, and the fanout releases outs[1], finishing message 2
        // for it. The last channel to finish message 2 discards it without an error.
        co_await outs[1]->shutdown();
        co_await in->drain(ctx->executor());
        EXPECT_TRUE((co_await outs[0]->receive()).empty());
    };
    coro_results(
        coro::sync_wait(
            coro::when_all(
                actor::fanout(ctx, in, outs, FanoutPolicy::UNBOUNDED), driver()
            )
        )
    );
}
