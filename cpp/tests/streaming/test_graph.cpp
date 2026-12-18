/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <array>

#include <gtest/gtest.h>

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
