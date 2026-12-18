/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/streaming/core/actor.hpp>

namespace rapidsmpf::streaming {
class Context;
class Channel;
}  // namespace rapidsmpf::streaming

namespace rapidsmpf::streaming::experimental {
/**
 * @brief Metadata protocol shared by an actor's channels.
 *
 * MESSAGE_BEFORE requires exactly one initial metadata message, including
 * for empty data streams. Producers close the metadata stream after that message.
 * Consumers receive metadata before data or close their input. This is an actor
 * contract; Channel itself does not enforce ordering between its two queues.
 */
enum class metadata_mode {
    NO_MESSAGES,  ///< No metadata messages are exchanged.
    MESSAGE_BEFORE  ///< One metadata message precedes data.
};
/** @brief Metadata protocols implemented by an actor factory. */
enum class metadata_support {
    BOTH,  ///< Implements both protocols.
    NO_MESSAGES,  ///< Implements only the protocol without metadata.
    MESSAGE_BEFORE  ///< Implements only the initial-message protocol.
};

/**
 * @brief Trusted progress guarantees for single-input actors, including metadata and EOF.
 *
 * A guarantee must hold without waiting on sibling branches or dependent work on
 * other ranks. Having one input alone does not establish independent progress.
 */
enum class input_progress {
    UNSPECIFIED,  ///< No independent progress guarantee.
    /// Emits each input chunk's result before reading the next and keeps draining
    /// while its output can advance, or closes its input.
    CHUNKWISE,
    /// Drains or closes its input even if its output remains unread.
    DRAIN_FIRST
};

/** @brief Resources and protocols required when binding an actor. */
struct actor_requirements {
    std::size_t collective_id_count = 0;  ///< Number of ordered collective IDs.
    metadata_support metadata = metadata_support::NO_MESSAGES;  ///< Supported protocols.
    input_progress progress =
        input_progress::UNSPECIFIED;  ///< Trusted single-input guarantee.
};

/**
 * @brief Test whether an actor supports a channel metadata protocol.
 * @param support Protocols implemented by the actor.
 * @param mode Requested protocol.
 * @return Whether the requested protocol is supported.
 */
[[nodiscard]] constexpr bool supports_metadata(
    metadata_support support, metadata_mode mode
) {
    return support == metadata_support::BOTH
           || (support == metadata_support::NO_MESSAGES
               && mode == metadata_mode::NO_MESSAGES)
           || (support == metadata_support::MESSAGE_BEFORE
               && mode == metadata_mode::MESSAGE_BEFORE);
}

/** @brief Ordered channels and resources for an actor, independent of graph construction.
 */
struct actor_io {
    std::shared_ptr<Context> context;  ///< Borrowed execution resources.
    std::vector<std::shared_ptr<Channel>> inputs;  ///< Inputs in declared order.
    std::vector<std::shared_ptr<Channel>> outputs;  ///< Ordered output channels.
    std::span<OpID const> collective_ids;  ///< IDs whose storage must outlive the actor.
    metadata_mode metadata =
        metadata_mode::NO_MESSAGES;  ///< Protocol for these channels.

    /** @return The sole output, or null when the actor has no output.
     * @throws std::invalid_argument If the actor has multiple outputs.
     */
    [[nodiscard]] std::shared_ptr<Channel> output() const {
        RAPIDSMPF_EXPECTS(
            outputs.size() <= 1, "Actor has multiple outputs", std::invalid_argument
        );
        return outputs.empty() ? nullptr : outputs.front();
    }
};

/** @brief Bind channels and resources to a coroutine without starting it. */
using actor_factory = std::function<Actor(actor_io)>;

/** @brief A factory's input, output, and progress contract. May be bound without a
 * builder. */
struct actor_spec {
    actor_factory factory;  ///< Creates a bound actor.
    std::size_t input_count;  ///< Number of ordered inputs.
    std::size_t output_count;  ///< Number of output channels.
    actor_requirements requirements{};  ///< Binding requirements.

    /**
     * @brief Validate the channels and requirements and create an actor without starting
     * it.
     *
     * The caller supplies valid channels and a context, retains collective ID
     * storage, and runs the result with its existing actor runner.
     * @param io Channels, resources, IDs, and metadata protocol for this invocation.
     * @return The actor returned by the factory.
     * @throws std::invalid_argument If the factory or binding is incompatible.
     */
    [[nodiscard]] Actor bind(actor_io io) const {
        RAPIDSMPF_EXPECTS(factory, "Actor needs a factory", std::invalid_argument);
        RAPIDSMPF_EXPECTS(
            requirements.progress == input_progress::UNSPECIFIED || input_count == 1,
            "Declared input progress requires exactly one input",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            requirements.progress != input_progress::CHUNKWISE || output_count == 1,
            "Chunkwise progress needs exactly one output",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            io.inputs.size() == input_count,
            "Input does not match the actor specification",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            io.outputs.size() == output_count,
            "Output does not match the actor specification",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            io.collective_ids.size() == requirements.collective_id_count,
            "Incorrect number of collective IDs",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            supports_metadata(requirements.metadata, io.metadata),
            "Actor does not support the metadata mode",
            std::invalid_argument
        );
        return factory(std::move(io));
    }
};
}  // namespace rapidsmpf::streaming::experimental
