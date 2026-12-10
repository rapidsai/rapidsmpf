/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#include <rapidsmpf/streaming/core/actor.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

namespace rapidsmpf::streaming::actor {

/**
 * @brief Fanout policy controlling how messages are propagated.
 */
enum class FanoutPolicy : std::uint8_t {
    /**
     * @brief Process messages as they arrive and immediately forward them.
     *
     * Messages are forwarded as soon as they are received from the input channel.
     * The next message is not processed until all output channels have completed
     * sending the current one, ensuring backpressure and synchronized flow.
     */
    BOUNDED,

    /**
     * @brief Forward messages without enforcing backpressure.
     *
     * In this mode, messages may be accumulated internally before being
     * broadcast, or they may be forwarded immediately depending on the
     * implementation and downstream consumption rate.
     *
     * This mode disables coordinated backpressure between outputs, allowing
     * consumers to process at independent rates, but can lead to unbounded
     * buffering and increased memory usage.
     */
    UNBOUNDED,
};

/**
 * @brief Broadcast messages from one input channel to multiple output channels.
 *
 * The actor continuously receives messages from the input channel and forwards
 * them to all output channels according to the selected fanout policy, see
 * ::FanoutPolicy.
 *
 * Each output channel receives its own instance of every message: a deep copy, except
 * that the original message may be moved (instead of copied) to one of the channels.
 *
 * @param ctx The actor context to use.
 * @param ch_in Input channel from which messages are received.
 * @param chs_out Output channels to which messages are broadcast. Must be at least 2.
 * @param policy The fanout strategy to use (see ::FanoutPolicy).
 * @param reservation_context Opaque telemetry attribution token for copy
 * reservations and the messages sent to the output channels.
 *
 * @return Streaming actor representing the fanout operation.
 *
 * @throws std::invalid_argument If an unknown fanout policy is specified or if the number
 * of output channels is less than 2.
 */
Actor fanout(
    std::shared_ptr<Context> ctx,
    std::shared_ptr<Channel> ch_in,
    std::vector<std::shared_ptr<Channel>> chs_out,
    FanoutPolicy policy,
    ReservationContext reservation_context = {}
);

}  // namespace rapidsmpf::streaming::actor
