/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cassert>
#include <unordered_set>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/experimental/graph.hpp>

namespace rapidsmpf::streaming::experimental {
data_reference::data_reference(std::shared_ptr<char const> owner, std::size_t port)
    : _owner{std::move(owner)}, _port{port} {}

graph_plan::graph_plan(
    std::vector<graph_node> nodes,
    collective_ids ids,
    metadata_mode metadata,
    std::vector<std::optional<actor_spec>> specs
)
    : _nodes{std::move(nodes)},
      _ids{std::move(ids)},
      _metadata{metadata},
      _specs{std::move(specs)} {}

data_reference actor_graph_builder::add(
    std::span<data_reference const* const> inputs,
    std::size_t output_count,
    actor_requirements requirements
) {
    RAPIDSMPF_EXPECTS(_identity, "Builder has already been consumed", std::logic_error);
    RAPIDSMPF_EXPECTS(
        output_count <= 1, "add() supports at most one output", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        !_reserving_collective_ids,
        "Cannot modify a builder while reserving IDs",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        requirements.progress == input_progress::UNSPECIFIED || inputs.size() == 1,
        "Declared input progress requires exactly one input",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        requirements.progress != input_progress::CHUNKWISE || output_count == 1,
        "Chunkwise progress needs an output",
        std::invalid_argument
    );
    std::vector<std::size_t> sources;
    sources.reserve(inputs.size());
    for (auto const* input : inputs) {
        RAPIDSMPF_EXPECTS(
            input != nullptr, "Input reference must not be null", std::invalid_argument
        );
        sources.push_back(port(*input));
    }
    auto const index = _nodes.size();
    _specs.emplace_back(std::nullopt);
    try {
        _nodes.push_back({std::move(sources), output_count, requirements});
    } catch (...) {
        _specs.pop_back();
        throw;
    }
    return {_identity, index};
}

data_reference actor_graph_builder::add(
    actor_spec spec, std::initializer_list<data_reference> inputs
) {
    RAPIDSMPF_EXPECTS(spec.factory, "Actor needs a factory", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        inputs.size() == spec.input_count,
        "Input does not match the actor specification",
        std::invalid_argument
    );
    std::vector<data_reference const*> references;
    for (auto const& input : inputs) {
        references.push_back(&input);
    }
    auto result = add(references, spec.output_count, spec.requirements);
    _specs.back() = std::move(spec);
    return result;
}

data_reference actor_graph_builder::add(actor_spec spec, data_reference const& input) {
    return add(std::move(spec), {input});
}

std::size_t actor_graph_builder::port(data_reference const& input) const {
    RAPIDSMPF_EXPECTS(
        _identity && input._owner == _identity,
        "Input belongs to a different builder",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        input._port < _nodes.size() && _nodes[input._port].output_count == 1,
        "Input must refer to an actor output",
        std::logic_error
    );
    return input._port;
}

graph_plan actor_graph_builder::build(
    reserve_collective_ids reserve, metadata_mode metadata
) {
    RAPIDSMPF_EXPECTS(
        !_reserving_collective_ids,
        "Cannot build recursively while reserving IDs",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        !_nodes.empty(), "An actor graph must contain actors", std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        metadata == metadata_mode::NO_MESSAGES
            || metadata == metadata_mode::MESSAGE_BEFORE,
        "Unknown graph metadata mode",
        std::logic_error
    );
    std::vector<std::vector<std::size_t>> consumers(_nodes.size());
    std::vector<std::size_t> counts;
    constexpr auto max_ids = std::size_t{1} << rapidsmpf::Tag::op_id_bits;
    std::size_t count{};
    for (std::size_t i = 0; i < _nodes.size(); ++i) {
        auto const& node = _nodes[i];
        for (auto input : node.inputs) {
            consumers[input].push_back(i);
        }
        RAPIDSMPF_EXPECTS(
            supports_metadata(node.requirements.metadata, metadata),
            "Actor does not support the graph metadata mode",
            std::logic_error
        );
        auto const needed = node.requirements.collective_id_count;
        RAPIDSMPF_EXPECTS(
            needed <= max_ids - count, "Too many collective IDs", std::logic_error
        );
        count += needed;
        counts.push_back(needed);
    }
    // Consumers are registered after their inputs. Walk backwards so every
    // output of a chunkwise actor, including another split, has been checked.
    std::vector<bool> drains(_nodes.size());
    auto const all_consumers_drain = [&](std::size_t actor) {
        return std::ranges::all_of(consumers[actor], [&](auto consumer) {
            return drains[consumer];
        });
    };
    for (auto next = _nodes.size(); next > 0; --next) {
        auto const i = next - 1;
        auto const progress = _nodes[i].requirements.progress;
        drains[i] = progress == input_progress::DRAIN_FIRST
                    || (progress == input_progress::CHUNKWISE && all_consumers_drain(i));
    }

    // Keep registered actor indices stable for external factories and tracing.
    std::vector<std::optional<std::size_t>> fanout_for(_nodes.size());
    std::vector<graph_node> fanouts;
    for (std::size_t i = 0; i < _nodes.size(); ++i) {
        auto const& uses = consumers[i];
        // TODO: Validate one consumer per output when multiple-output registration is
        // added.
        assert(_nodes[i].output_count <= 1);
        RAPIDSMPF_EXPECTS(
            _nodes[i].output_count == 0 || !uses.empty(),
            "Actor output has no consumer",
            std::logic_error
        );
        if (_nodes[i].output_count == 1 && uses.size() > 1) {
            fanout_for[i] = _nodes.size() + fanouts.size();
            fanouts.push_back(
                {{i},
                 uses.size(),
                 {},
                 all_consumers_drain(i) ? fanout_kind::BOUNDED : fanout_kind::UNBOUNDED}
            );
            counts.push_back(0);
        }
    }

    RAPIDSMPF_EXPECTS(
        count == 0 || reserve,
        "Collective actors need a coordinated ID reservation",
        std::logic_error
    );
    collective_ids ids;
    if (reserve) {
        _reserving_collective_ids = true;
        try {
            ids = reserve(counts);
        } catch (...) {
            _reserving_collective_ids = false;
            throw;
        }
        _reserving_collective_ids = false;
    }
    RAPIDSMPF_EXPECTS(
        ids.ids.size() == count, "Incorrect number of collective IDs", std::logic_error
    );
    std::unordered_set<rapidsmpf::OpID> distinct;
    for (auto id : ids.ids) {
        static_cast<void>(rapidsmpf::Tag{id, 0});
        RAPIDSMPF_EXPECTS(
            distinct.insert(id).second, "Duplicate collective ID", std::logic_error
        );
    }

    _nodes.reserve(_nodes.size() + fanouts.size());
    for (auto& node : _nodes) {
        for (auto& input : node.inputs) {
            if (fanout_for[input]) {
                input = *fanout_for[input];
            }
        }
    }
    for (auto& node : fanouts) {
        _nodes.push_back(std::move(node));
    }
    _identity.reset();
    return graph_plan{
        std::exchange(_nodes, {}), std::move(ids), metadata, std::exchange(_specs, {})
    };
}

graph_connections graph_plan::wire(Context const& context) const {
    bool const metadata_first = _metadata == metadata_mode::MESSAGE_BEFORE;
    graph_connections connections;
    connections.actors.resize(_nodes.size());
    auto make_channel = [&] {
        auto channel = context.create_channel();
        if (!metadata_first) {
            coro::sync_wait(channel->shutdown_metadata());
        }
        connections.channels.push_back(channel);
        return channel;
    };

    std::vector<std::vector<std::shared_ptr<Channel>>> outputs(_nodes.size());
    auto remaining_ids = std::span{_ids.ids};
    for (std::size_t i = 0; i < _nodes.size(); ++i) {
        auto ids = remaining_ids.first(_nodes[i].requirements.collective_id_count);
        connections.actors[i].collective_ids.assign(ids.begin(), ids.end());
        remaining_ids = remaining_ids.subspan(ids.size());
        for (auto source : _nodes[i].inputs) {
            auto input = make_channel();
            connections.actors[i].inputs.push_back(input);
            outputs[source].push_back(std::move(input));
        }
    }
    for (std::size_t i = 0; i < _nodes.size(); ++i) {
        auto& edges = outputs[i];
        if (_nodes[i].fanout != fanout_kind::NONE) {
            connections.fanouts.push_back(
                {connections.actors[i].inputs.front(),
                 std::move(edges),
                 i,
                 _nodes[i].fanout == fanout_kind::BOUNDED,
                 _nodes[i].inputs.front()}
            );
        } else if (!edges.empty()) {
            connections.actors[i].output = std::move(edges.front());
        }
    }
    return connections;
}

Actor detail::complete_bound_actor(
    Actor actor, actor_io io, std::shared_ptr<detail::actor_execution_state> state
) {
    if (state->failed.load()) {
        co_return;
    }
    std::exception_ptr failure;
    try {
        co_await io.context->executor()->schedule();
        if (io.metadata == metadata_mode::NO_MESSAGES) {
            for (auto const& input : io.inputs) {
                co_await input->shutdown_metadata();
            }
            for (auto const& output : io.outputs) {
                co_await output->shutdown_metadata();
            }
        }
        co_await std::move(actor);
        for (auto const& input : io.inputs) {
            co_await input->shutdown();
        }
        for (auto const& output : io.outputs) {
            co_await output->drain(io.context->executor());
        }
    } catch (...) {
        failure = std::current_exception();
    }
    if (failure && !state->failed.exchange(true)) {
        for (auto const& channel : state->channels) {
            co_await channel->shutdown();
        }
        std::rethrow_exception(failure);
    }
}

void graph_plan::run(std::shared_ptr<Context> context, fanout_factory fanout) {
    RAPIDSMPF_EXPECTS(_started, "Graph has been moved from", std::logic_error);
    RAPIDSMPF_EXPECTS(context, "Graph needs an execution context", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        std::ranges::all_of(_specs, [](auto const& spec) { return spec.has_value(); }),
        "Topology-only actors need an embedding runner",
        std::logic_error
    );
    bool const has_fanout = std::ranges::any_of(_nodes, [](auto const& node) {
        return node.fanout != fanout_kind::NONE;
    });
    RAPIDSMPF_EXPECTS(
        !has_fanout || _metadata == metadata_mode::NO_MESSAGES || fanout,
        "Metadata shared outputs need a fanout factory",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        !_started->exchange(true), "Graph has already run", std::logic_error
    );
    auto specs = std::move(_specs);
    auto ids = std::move(_ids);
    // wire() uses the reserved ID values. Retain the lease locally through execution.
    _ids.ids = ids.ids;
    auto connections = wire(*context);
    auto state =
        std::make_shared<detail::actor_execution_state>(std::move(connections.channels));
    std::vector<Actor> actors;
    try {
        for (std::size_t i = 0; i < specs.size(); ++i) {
            auto const& ports = connections.actors[i];
            actor_io io{
                .context = context,
                .inputs = ports.inputs,
                .outputs = {},
                .collective_ids = ports.collective_ids,
                .metadata = _metadata
            };
            if (ports.output) {
                io.outputs.push_back(ports.output);
            }
            actors.push_back(detail::complete_bound_actor(specs[i]->bind(io), io, state));
        }
        for (auto const& ports : connections.fanouts) {
            auto policy = ports.bounded ? actor::FanoutPolicy::BOUNDED
                                        : actor::FanoutPolicy::UNBOUNDED;
            actor_io io{
                .context = context,
                .inputs = {ports.input},
                .outputs = ports.outputs,
                .collective_ids = {},
                .metadata = _metadata
            };
            auto bound = fanout
                             ? fanout(io, policy, ports.producer_index)
                             : actor::fanout(context, ports.input, ports.outputs, policy);
            actors.push_back(detail::complete_bound_actor(std::move(bound), io, state));
        }
    } catch (...) {
        // Factories are bound before any actors are scheduled.
        for (auto const& channel : state->channels) {
            coro::sync_wait(channel->shutdown());
        }
        throw;
    }
    run_actor_network(std::move(actors));
}

}  // namespace rapidsmpf::streaming::experimental
