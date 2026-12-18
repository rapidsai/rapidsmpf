/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <atomic>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/streaming/core/fanout.hpp>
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

    /** @return The producer's registration index within its builder. */
    [[nodiscard]] std::size_t actor_index() const {
        return _port;
    }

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
    std::size_t producer_index;  ///< Source actor's registration index.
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

/**
 * @brief Bind fanout with actor I/O, selected policy, and source registration index.
 *
 * The source index matches data_reference::actor_index() in the originating builder.
 * Use it to associate generated fanout with caller-owned tracing or allocation state.
 */
using fanout_factory = std::function<Actor(actor_io, actor::FanoutPolicy, std::size_t)>;

namespace detail {
/** @brief Failure scope shared by actors from one graph execution.
 *
 * Only these channels are shut down on failure. Borrowed context resources and
 * channels belonging to other graphs remain usable.
 */
struct actor_execution_state {
    /** @param graph_channels Channels owned by this execution. */
    explicit actor_execution_state(std::vector<std::shared_ptr<Channel>> graph_channels)
        : channels{std::move(graph_channels)} {}

    std::vector<std::shared_ptr<Channel>> channels;  ///< Graph-local failure scope.
    std::atomic<bool> failed{false};  ///< Whether a peer has already reported failure.
};

/**
 * @brief Apply native graph scheduling, channel completion, and failure handling.
 *
 * On success, shuts down inputs and drains outputs. On the first failure, closes
 * the execution's channels and propagates that error. NO_MESSAGES closes the
 * actor's metadata queues before execution. Retains the shared execution state.
 * @param actor Bound actor, with its factory and ID storage retained by the caller.
 * @param io Connected actor channels and borrowed execution resources.
 * @param state Failure scope shared by every actor in the execution.
 * @return Actor ready for the existing actor runner.
 */
[[nodiscard]] Actor complete_bound_actor(
    Actor actor, actor_io io, std::shared_ptr<actor_execution_state> state
);
}  // namespace detail

/** @brief Validated actor graph for native execution or external binding. */
class graph_plan {
  public:
    /** @brief Transfer ownership of an unexecuted graph. */
    graph_plan(graph_plan&&) = default;
    /** @brief Transfer ownership. @return This graph after assignment. */
    graph_plan& operator=(graph_plan&&) = default;
    graph_plan(graph_plan const&) = delete;
    graph_plan& operator=(graph_plan const&) = delete;

    /**
     * @brief Bind registered actor specifications and execute once with a borrowed
     * context.
     * @param context Execution resources, retained through completion.
     * @param fanout Optional metadata-aware fanout factory. Required for shared outputs
     * in MESSAGE_BEFORE mode. Data-only fanout is supplied by default.
     * @throws std::logic_error If already run or an actor has no registered factory.
     * @throws std::invalid_argument If the context or metadata fanout factory is missing.
     */
    void run(std::shared_ptr<Context> context, fanout_factory fanout = {});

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
    graph_plan(
        std::vector<graph_node> nodes,
        collective_ids ids,
        metadata_mode metadata,
        std::vector<std::optional<actor_spec>> specs
    );
    std::vector<graph_node> _nodes;
    collective_ids _ids;
    metadata_mode _metadata;
    std::vector<std::optional<actor_spec>> _specs;
    std::shared_ptr<std::atomic<bool>> _started =
        std::make_shared<std::atomic<bool>>(false);
};

/** @brief Register ordered inputs and select fanout without inspecting payloads.
 *
 * Register actor specifications to build an executable graph. The topology-only
 * overload supports embedding engines that bind their own actors. A source has
 * no inputs. A sink has no output.
 */
class actor_graph_builder {
  public:
    actor_graph_builder() = default;
    /**
     * @brief Register a factory and its requirements after its producers.
     * @param spec Actor factory and declared channel counts.
     * @param inputs Producer outputs in the order expected by the actor.
     * @return The actor's output reference. Ignore the result for a sink.
     * @throws std::invalid_argument If the factory, input count or output count is
     * invalid.
     */
    data_reference add(
        actor_spec spec, std::initializer_list<data_reference> inputs = {}
    );
    /**
     * @brief Register an actor with one input.
     * @param spec Factory and requirements.
     * @param input Producer output.
     * @return Output reference, usable only for an actor with one output.
     */
    data_reference add(actor_spec spec, data_reference const& input);

    actor_graph_builder(actor_graph_builder const&) = delete;
    actor_graph_builder& operator=(actor_graph_builder const&) = delete;
    /**
     * @brief Register topology for an embedding engine that binds actors separately.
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
    std::vector<std::optional<actor_spec>> _specs;
    bool _reserving_collective_ids = false;
};
}  // namespace rapidsmpf::streaming::experimental
