/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/streaming/experimental/actor_spec.hpp>

namespace rapidsmpf::streaming {
class Context;
class Channel;
}  // namespace rapidsmpf::streaming

namespace rapidsmpf::streaming::experimental {
class actor_graph_builder;

/** @brief Copyable handle to one output in the builder that created it. */
class data_reference {
  public:
    /** @brief Copy a reference to the same builder output. */
    data_reference(data_reference const&) = default;
    /**
     * @brief Assign a reference to the same builder output.
     * @return This reference after assignment.
     */
    data_reference& operator=(data_reference const&) = default;

  private:
    friend class actor_graph_builder;
    data_reference(std::shared_ptr<char const> owner, std::size_t port);
    std::shared_ptr<char const> _owner;
    std::size_t _port;
};

/** @brief Reserved IDs and an optional token retaining their reservation. */
struct collective_ids {
    std::vector<rapidsmpf::OpID> ids;  ///< IDs in registration order.
    std::shared_ptr<void> lease;  ///< Must remain alive until execution completes.
};

/**
 * @brief Reserve IDs for per-actor counts in graph order, including inserted fanout.
 *
 * The caller coordinates identical declarations across ranks and disjoint IDs for
 * overlapping graphs. The callback returns exactly the requested total and a
 * lease, if needed. It must not recursively build or modify this builder.
 */
using reserve_collective_ids =
    std::function<collective_ids(std::span<std::size_t const>)>;

/** @brief Channels and collective IDs assigned to one registered actor. */
struct actor_ports {
    std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> inputs;  ///< Input order.
    std::shared_ptr<rapidsmpf::streaming::Channel> output;  ///< Null for a sink.
    std::vector<rapidsmpf::OpID> collective_ids;  ///< Actor reservation.
};

/** @brief Channels and selected policy for an automatically inserted fanout. */
struct fanout_ports {
    std::shared_ptr<rapidsmpf::streaming::Channel> input;  ///< Shared producer input.
    std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>>
        outputs;  ///< Consumer channels.
    std::size_t index;  ///< Inserted node index.
    bool bounded;  ///< Whether every branch has proven independent drainage.
};

/** @brief Fresh channels for binding a plan to an external actor runner. */
struct graph_connections {
    std::vector<actor_ports> actors;  ///< Indexed by plan node.
    std::vector<fanout_ports> fanouts;  ///< Fanout operations for the runner to bind.
    std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>>
        channels;  ///< All graph channels.
};

/** @brief Fanout selected by the builder's independent progress proof. */
enum class fanout_kind {
    NONE,  ///< Ordinary registered actor.
    BOUNDED,  ///< Branches may share backpressure.
    UNBOUNDED  ///< Branches require independent buffering.
};

/** @brief One actor's payload-independent topology and requirements. */
struct graph_node {
    std::vector<std::size_t> inputs;  ///< Producer indices in input order.
    std::size_t output_count;  ///< Number of output channels.
    actor_requirements requirements{};  ///< Actor binding requirements.
    fanout_kind fanout = fanout_kind::NONE;  ///< Inserted fanout policy, if any.
};

/** @brief Frozen topology. Create its channels using the caller's execution context. */
class graph_plan {
  public:
    /**
     * @brief Create fresh channels without starting actors or owning the context.
     *
     * Metadata queues are closed for NO_MESSAGES. Otherwise the runner and actors
     * implement the initial-message protocol, including inserted fanout. Retain
     * the plan's ID lease until every bound actor completes.
     * @param context Context used to create channels.
     * @return Actor connections, fanout connections, and all created channels.
     */
    [[nodiscard]] graph_connections wire(Context const& context) const;

    /** @return Registered nodes followed by inserted fanout nodes. */
    [[nodiscard]] auto const& nodes() const {
        return _nodes;
    }

    /** @return Ordered collective IDs and their reservation lease. */
    [[nodiscard]] auto const& ids() const {
        return _ids;
    }

    /** @return The protocol selected at build time. */
    [[nodiscard]] auto metadata() const {
        return _metadata;
    }

  private:
    friend class actor_graph_builder;
    graph_plan(std::vector<graph_node> nodes, collective_ids ids, metadata_mode metadata);
    std::vector<graph_node> _nodes;
    collective_ids _ids;
    metadata_mode _metadata;
};

/** @brief Register ordered inputs and select fanout without inspecting payloads.
 *
 * The builder does not own execution or actor factories. Consumers bind the returned
 * plan to their own runner. A source has no inputs; a sink has no output.
 */
class actor_graph_builder {
  public:
    actor_graph_builder() = default;
    actor_graph_builder(actor_graph_builder const&) = delete;
    actor_graph_builder& operator=(actor_graph_builder const&) = delete;
    /**
     * @brief Register an actor after its producers, preserving repeated inputs.
     * @param inputs Non-null references from this builder in input order.
     * @param output_count Number of outputs. Currently limited to zero or one.
     * @param requirements Metadata, ID, and progress contract.
     * @return An output reference, usable only when output_count is one.
     * @throws std::invalid_argument If a progress declaration or input is invalid.
     * @throws std::logic_error If ownership or builder state is invalid.
     */
    [[nodiscard]] data_reference add(
        std::span<data_reference const* const> inputs,
        std::size_t output_count,
        actor_requirements requirements = {}
    );
    /**
     * @brief Validate and freeze the topology, consuming the builder on success.
     *
     * Bounded fanout requires every branch to reach DRAIN_FIRST through CHUNKWISE
     * unary actors. Unknown progress and multi-input actors require unbounded fanout.
     * @param reserve Coordinated ID reservation callback, required for collectives.
     * @param metadata Protocol required of every actor.
     * @return A plan to bind with the caller's context and runner.
     * @throws std::logic_error If topology, metadata, or ID reservation is invalid.
     */
    [[nodiscard]] graph_plan build(
        reserve_collective_ids reserve = {},
        metadata_mode metadata = metadata_mode::NO_MESSAGES
    );

  private:
    [[nodiscard]] std::size_t port(data_reference const& input) const;
    std::shared_ptr<char const> _identity = std::make_shared<char>();
    std::vector<graph_node> _nodes;
    bool _reserving_collective_ids = false;
};
}  // namespace rapidsmpf::streaming::experimental
