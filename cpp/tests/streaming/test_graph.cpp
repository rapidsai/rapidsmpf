/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>
#include <atomic>
#include <thread>

#include <gtest/gtest.h>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/experimental/graph.hpp>

namespace graph = rapidsmpf::streaming::experimental;

TEST(StreamingGraph, ProvesEveryBranchBeforeBoundingFanout) {
    for (auto progress :
         {graph::input_progress::UNSPECIFIED, graph::input_progress::DRAIN_FIRST})
    {
        graph::actor_graph_builder builder;
        auto source = builder.add({}, true);
        std::array ports{&source};
        static_cast<void>(builder.add(ports, false, {.progress = progress}));
        static_cast<void>(
            builder.add(ports, false, {.progress = graph::input_progress::DRAIN_FIRST})
        );
        auto plan = builder.build();
        ASSERT_EQ(plan.nodes().size(), 4);
        EXPECT_EQ(
            plan.nodes().back().fanout,
            progress == graph::input_progress::DRAIN_FIRST ? graph::fanout_kind::BOUNDED
                                                           : graph::fanout_kind::UNBOUNDED
        );
        EXPECT_EQ(plan.nodes()[1].inputs, (std::vector<std::size_t>{3}));
    }
}

TEST(StreamingGraph, PreservesOrderedRepeatedInputPorts) {
    graph::actor_graph_builder builder;
    auto first = builder.add({}, true);
    auto second = builder.add({}, true);
    std::array ports{&second, &first, &second};
    static_cast<void>(builder.add(ports, false));
    auto plan = builder.build();
    EXPECT_EQ(plan.nodes()[2].inputs, (std::vector<std::size_t>{3, 0, 3}));
    EXPECT_EQ(plan.nodes()[3].fanout, graph::fanout_kind::UNBOUNDED);
}

TEST(StreamingGraph, ValidatesOwnershipAndMetadata) {
    graph::actor_graph_builder first, second;
    auto source = first.add({}, true);
    std::array ports{&source};
    EXPECT_THROW(static_cast<void>(second.add(ports, false)), std::logic_error);
    static_cast<void>(first.add(ports, false));
    EXPECT_THROW(
        static_cast<void>(first.build({}, graph::metadata_mode::MESSAGE_BEFORE)),
        std::logic_error
    );
    EXPECT_NO_THROW(static_cast<void>(first.build()));
    EXPECT_THROW(static_cast<void>(first.add({}, true)), std::logic_error);
}

TEST(StreamingGraph, CollectiveReservationDoesNotPermitReentrantMutation) {
    graph::actor_graph_builder builder;
    auto source = builder.add({}, true, {.collective_id_count = 1});
    std::array ports{&source};
    static_cast<void>(builder.add(ports, false));
    EXPECT_THROW(
        static_cast<void>(builder.build([&](auto) {
            static_cast<void>(builder.add({}, true));
            return graph::collective_ids{};
        })),
        std::logic_error
    );
    auto plan = builder.build([](auto counts) {
        EXPECT_EQ(counts[0], 1);
        return graph::collective_ids{{0}, {}};
    });
    EXPECT_EQ(plan.ids().ids, (std::vector<rapidsmpf::OpID>{0}));
}

TEST(StreamingGraph, BindsActorSpecificationWithoutBuilder) {
    bool ran = false;
    graph::actor_spec spec{
        [&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
            EXPECT_EQ(io.collective_ids.front(), 7);
            EXPECT_EQ(io.metadata, graph::metadata_mode::MESSAGE_BEFORE);
            ran = true;
            co_return;
        },
        0,
        false,
        {.collective_id_count = 1, .metadata = {graph::metadata_mode::MESSAGE_BEFORE}}
    };
    std::array<rapidsmpf::OpID, 1> ids{7};
    graph::actor_io io{{}, {}, {}, ids, graph::metadata_mode::MESSAGE_BEFORE};
    auto bound = spec.bind(io);
    EXPECT_FALSE(ran);
    coro::sync_wait(std::move(bound));
    EXPECT_TRUE(ran);
    io.inputs.push_back(nullptr);
    EXPECT_THROW(static_cast<void>(spec.bind(io)), std::invalid_argument);
    io.inputs.clear();
    io.metadata = graph::metadata_mode::NO_MESSAGES;
    EXPECT_THROW(static_cast<void>(spec.bind(io)), std::invalid_argument);
    io.metadata = graph::metadata_mode::MESSAGE_BEFORE;
    io.collective_ids = {};
    EXPECT_THROW(static_cast<void>(spec.bind(io)), std::invalid_argument);
}

TEST(StreamingGraph, BoundActorRetainsTemporaryFactoryAndCollectiveIdValues) {
    auto value = std::make_shared<int>(23);
    std::weak_ptr<int> lifetime = value;
    {
        std::array<rapidsmpf::OpID, 1> ids{7};
        auto actor =
            graph::actor_spec{
                [value](graph::actor_io io) -> rapidsmpf::streaming::Actor {
                    EXPECT_EQ(*value, 23);
                    EXPECT_EQ(io.collective_ids.front(), 7);
                    co_return;
                },
                0,
                0,
                {.collective_id_count = 1}
            }
                .bind({.collective_ids = ids});
        value.reset();
        ids.front() = 99;
        ASSERT_FALSE(lifetime.expired());
        coro::sync_wait(std::move(actor));
    }
    EXPECT_TRUE(lifetime.expired());
}

TEST(StreamingGraph, DeclaresMultipleOutputsWithoutRegisteringThem) {
    bool ran = false;
    graph::actor_spec spec{
        [&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
            EXPECT_EQ(io.outputs.size(), 2);
            ran = true;
            co_return;
        },
        0,
        2,
        {}
    };
    graph::actor_io io{{}, {}, {nullptr, nullptr}, {}, graph::metadata_mode::NO_MESSAGES};
    EXPECT_THROW(static_cast<void>(io.output()), std::invalid_argument);
    coro::sync_wait(spec.bind(io));
    EXPECT_TRUE(ran);
    spec.requirements.progress = graph::input_progress::CHUNKWISE;
    EXPECT_THROW(static_cast<void>(spec.bind(io)), std::invalid_argument);
    spec.requirements.progress = graph::input_progress::UNSPECIFIED;
    io.outputs.pop_back();
    EXPECT_THROW(static_cast<void>(spec.bind(io)), std::invalid_argument);
    graph::actor_graph_builder builder;
    EXPECT_THROW(
        static_cast<void>(builder.add({}, spec.output_count)), std::invalid_argument
    );
    auto source = builder.add({}, 1);
    std::array inputs{&source};
    static_cast<void>(builder.add(inputs, 0));
    EXPECT_NO_THROW(static_cast<void>(builder.build()));
}

TEST(StreamingGraph, MetadataSupportUsesExplicitMembership) {
    graph::metadata_modes supported{graph::metadata_mode::MESSAGE_BEFORE};
    EXPECT_TRUE(
        graph::supports_metadata(supported, graph::metadata_mode::MESSAGE_BEFORE)
    );
    EXPECT_FALSE(graph::supports_metadata(supported, graph::metadata_mode::NO_MESSAGES));
    EXPECT_FALSE(
        graph::supports_metadata(supported, static_cast<graph::metadata_mode>(2))
    );
    supported.clear();
    EXPECT_FALSE(
        graph::supports_metadata(supported, graph::metadata_mode::MESSAGE_BEFORE)
    );
}

namespace {
class NativeGraph : public ::testing::Test {
  protected:
    rmm::mr::cuda_memory_resource resource;
    std::shared_ptr<rapidsmpf::streaming::Context> context;

    void SetUp() override {
        rapidsmpf::config::Options options{
            rapidsmpf::config::get_environment_variables()
        };
        context = rapidsmpf::streaming::Context::from_options(
            cuda::mr::device_resource_ref{resource},
            rapidsmpf::Logger::from_options(options),
            options
        );
    }
};
}  // namespace

TEST_F(NativeGraph, RegistersAndRunsFactoriesAndReleasesIds) {
    bool ran = false;
    auto caller = std::this_thread::get_id();
    auto token = std::make_shared<int>(1);
    std::weak_ptr<int> lease = token;
    graph::actor_graph_builder builder;
    auto source = builder.add(
        {[&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             EXPECT_NE(caller, std::this_thread::get_id());
             EXPECT_FALSE(lease.expired());
             EXPECT_EQ(io.collective_ids.front(), 7);
             co_return;
         },
         0,
         1,
         {.collective_id_count = 1}}
    );
    builder.add(
        {[&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             EXPECT_TRUE((co_await io.inputs[0]->receive()).empty());
             ran = true;
         },
         1,
         0},
        source
    );
    auto built = builder.build([&](auto) { return graph::collective_ids{{7}, token}; });
    token.reset();
    built.run(context);
    EXPECT_TRUE(ran);
    EXPECT_TRUE(lease.expired());
    EXPECT_THROW(built.run(context), std::logic_error);
}

TEST_F(NativeGraph, BindsBeforeSchedulingAndKeepsContextUsable) {
    bool ran = false;
    graph::actor_graph_builder builder;
    auto source = builder.add(
        {[&](graph::actor_io) -> rapidsmpf::streaming::Actor {
             ran = true;
             co_return;
         },
         0,
         1}
    );
    builder.add(
        {[](graph::actor_io) -> rapidsmpf::streaming::Actor {
             throw std::runtime_error("bind failure");
         },
         1,
         0},
        source
    );
    EXPECT_THROW(builder.build().run(context), std::runtime_error);
    EXPECT_FALSE(ran);
    graph::actor_graph_builder retry;
    retry.add(
        {[&](graph::actor_io) -> rapidsmpf::streaming::Actor {
             ran = true;
             co_return;
         },
         0,
         0}
    );
    retry.build().run(context);
    EXPECT_TRUE(ran);
}

TEST_F(NativeGraph, SharedInputsUseNativeUnboundedFanout) {
    using rapidsmpf::streaming::Message;
    Message::Callbacks callbacks{
        .copy = [](Message const& msg, rapidsmpf::MemoryReservation&) {
            return Message{
                msg.sequence_number(),
                std::make_unique<int>(msg.get<int>()),
                rapidsmpf::ContentDescription{},
                msg.callbacks()
            };
        }
    };
    int count = 0;
    graph::actor_graph_builder builder;
    auto source = builder.add(
        {[&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             for (std::size_t i = 0; i < 5; ++i) {
                 EXPECT_TRUE(
                     co_await io.output()->send(
                         Message{
                             i,
                             std::make_unique<int>(3),
                             rapidsmpf::ContentDescription{},
                             callbacks
                         }
                     )
                 );
             }
         },
         0,
         1}
    );
    builder.add(
        {[&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             for (auto const& input : io.inputs) {
                 while (!(co_await input->receive()).empty()) {
                     ++count;
                 }
             }
         },
         2,
         0},
        {source, source}
    );
    builder.build().run(context);
    EXPECT_EQ(count, 10);
}

TEST_F(NativeGraph, MetadataFanoutRequiresExplicitFactoryBeforeBinding) {
    bool bound = false;
    graph::actor_requirements requirements{
        .metadata = {graph::metadata_mode::MESSAGE_BEFORE}
    };
    graph::actor_factory factory = [&](graph::actor_io) -> rapidsmpf::streaming::Actor {
        bound = true;
        return []() -> rapidsmpf::streaming::Actor { co_return; }();
    };
    graph::actor_graph_builder builder;
    auto source = builder.add({factory, 0, 1, requirements});
    builder.add({factory, 1, 0, requirements}, source);
    builder.add({factory, 1, 0, requirements}, source);
    auto built = builder.build({}, graph::metadata_mode::MESSAGE_BEFORE);
    EXPECT_THROW(built.run(context), std::invalid_argument);
    EXPECT_FALSE(bound);
}

TEST_F(NativeGraph, MetadataFanoutUsesSuppliedFactory) {
    using rapidsmpf::streaming::Message;
    graph::actor_requirements requirements{
        .metadata = {graph::metadata_mode::MESSAGE_BEFORE}
    };
    graph::actor_graph_builder builder;
    std::atomic<int> seen{0};
    graph::actor_spec producer = {
        [](graph::actor_io io) -> rapidsmpf::streaming::Actor {
            EXPECT_TRUE(
                co_await io.output()->send_metadata(
                    Message{0, std::make_unique<int>(17), rapidsmpf::ContentDescription{}}
                )
            );
        },
        0,
        1,
        requirements
    };
    auto source = builder.add(producer);
    auto other_source = builder.add(producer);
    auto consume = [&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
        auto metadata = co_await io.inputs[0]->receive_metadata();
        EXPECT_EQ(metadata.get<int>(), 17);
        EXPECT_TRUE((co_await io.inputs[0]->receive_metadata()).empty());
        EXPECT_TRUE((co_await io.inputs[0]->receive()).empty());
        ++seen;
    };
    for (auto const& input : {source, other_source}) {
        builder.add({consume, 1, 0, requirements}, input);
        builder.add({consume, 1, 0, requirements}, input);
    }
    auto built = builder.build({}, graph::metadata_mode::MESSAGE_BEFORE);
    std::set<std::size_t> bound_producers;
    built.run(
        context,
        [&](graph::actor_io io,
            rapidsmpf::streaming::actor::FanoutPolicy policy,
            std::size_t producer_index) {
            bound_producers.insert(producer_index);
            EXPECT_EQ(io.metadata, graph::metadata_mode::MESSAGE_BEFORE);
            EXPECT_EQ(policy, rapidsmpf::streaming::actor::FanoutPolicy::UNBOUNDED);
            return [](graph::actor_io ports) -> rapidsmpf::streaming::Actor {
                auto metadata = co_await ports.inputs[0]->receive_metadata();
                for (auto const& output : ports.outputs) {
                    EXPECT_TRUE(
                        co_await output->send_metadata(
                            Message{
                                metadata.sequence_number(),
                                std::make_unique<int>(metadata.get<int>()),
                                rapidsmpf::ContentDescription{}
                            }
                        )
                    );
                }
                EXPECT_TRUE((co_await ports.inputs[0]->receive()).empty());
            }(std::move(io));
        }
    );
    EXPECT_EQ(
        bound_producers,
        (std::set<std::size_t>{source.actor_index(), other_source.actor_index()})
    );
    EXPECT_EQ(seen.load(), 4);
}

TEST_F(NativeGraph, RuntimeFailureClosesPeersWithoutClosingBorrowedContext) {
    using rapidsmpf::streaming::Message;
    graph::actor_graph_builder builder;
    auto source = builder.add(
        {[](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             for (std::size_t sequence = 0; sequence < 100; ++sequence) {
                 if (!(co_await io.output()->send(
                         Message{
                             sequence,
                             std::make_unique<int>(3),
                             rapidsmpf::ContentDescription{}
                         }
                     )))
                 {
                     co_return;
                 }
             }
         },
         0,
         1}
    );
    builder.add(
        {[](graph::actor_io io) -> rapidsmpf::streaming::Actor {
             EXPECT_FALSE((co_await io.inputs[0]->receive()).empty());
             throw std::runtime_error("actor failure");
         },
         1,
         0},
        source
    );
    EXPECT_THROW(builder.build().run(context), std::runtime_error);
    bool ran = false;
    graph::actor_graph_builder retry;
    retry.add(
        {[&](graph::actor_io) -> rapidsmpf::streaming::Actor {
             ran = true;
             co_return;
         },
         0,
         0}
    );
    retry.build().run(context);
    EXPECT_TRUE(ran);
}

TEST_F(NativeGraph, SharedNativeCompletionClosesMetadataAndFinishesChannels) {
    auto channel = context->create_channel();
    auto state =
        std::make_shared<graph::detail::actor_execution_state>(std::vector{channel});
    bool received = false;
    graph::actor_spec produce{
        [](graph::actor_io) -> rapidsmpf::streaming::Actor { co_return; }, 0, 1
    };
    graph::actor_spec consume{
        [&](graph::actor_io io) -> rapidsmpf::streaming::Actor {
            EXPECT_TRUE((co_await io.inputs[0]->receive_metadata()).empty());
            EXPECT_TRUE((co_await io.inputs[0]->receive()).empty());
            received = true;
        },
        1,
        0
    };
    graph::actor_io output{.context = context, .outputs = {channel}};
    graph::actor_io input{.context = context, .inputs = {channel}};
    std::vector<rapidsmpf::streaming::Actor> actors;
    actors.push_back(
        graph::detail::complete_bound_actor(produce.bind(output), output, state)
    );
    actors.push_back(
        graph::detail::complete_bound_actor(consume.bind(input), input, state)
    );
    rapidsmpf::streaming::run_actor_network(std::move(actors));
    EXPECT_TRUE(received);
    EXPECT_FALSE(state->failed.load());
}

TEST_F(NativeGraph, SharedNativeFailureClosesDisconnectedPeerChannels) {
    auto peer_channel = context->create_channel();
    auto unrelated_channel = context->create_channel();
    auto state =
        std::make_shared<graph::detail::actor_execution_state>(std::vector{peer_channel});
    graph::actor_spec fail{
        [](graph::actor_io) -> rapidsmpf::streaming::Actor {
            throw std::runtime_error("native failure");
            co_return;
        },
        0,
        0
    };
    graph::actor_spec peer{
        [](graph::actor_io io) -> rapidsmpf::streaming::Actor {
            EXPECT_TRUE((co_await io.inputs[0]->receive()).empty());
        },
        1,
        0
    };
    graph::actor_io failing_io{.context = context};
    graph::actor_io peer_io{.context = context, .inputs = {peer_channel}};
    std::vector<rapidsmpf::streaming::Actor> actors;
    actors.push_back(
        graph::detail::complete_bound_actor(peer.bind(peer_io), peer_io, state)
    );
    actors.push_back(
        graph::detail::complete_bound_actor(fail.bind(failing_io), failing_io, state)
    );
    EXPECT_THROW(
        rapidsmpf::streaming::run_actor_network(std::move(actors)), std::runtime_error
    );
    EXPECT_TRUE(state->failed.load());
    auto metadata = rapidsmpf::streaming::Message{
        0, std::make_unique<int>(9), rapidsmpf::ContentDescription{}
    };
    EXPECT_TRUE(coro::sync_wait(unrelated_channel->send_metadata(std::move(metadata))));
    coro::sync_wait(unrelated_channel->shutdown());
}
