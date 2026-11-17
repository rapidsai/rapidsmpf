/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief Create the metadata payload exchange selected by @p options.
 *
 * Currently always returns a `TagMetadataPayloadExchange`: no option selects another
 * exchange yet.
 *
 * @param comm The communicator to use for operations.
 * @param op_id The operation ID for tagging messages.
 * @param peers The ranks to communicate with.
 * @param allocate_buffer_fn Function to allocate buffers for incoming data.
 * @param allocation_timeout Progress timeout for receive buffer allocations.
 * @param br Buffer resource. Must not be `nullptr`.
 * @param options The options selecting the exchange and its settings.
 * @param forced_receive What happens to the payload of a message whose receive buffer
 * was forced (see `TagMetadataPayloadExchange`).
 * @param reservation_context Opaque telemetry attribution token for the reservations made
 * by the exchange itself (see `TagMetadataPayloadExchange`).
 * @return The exchange.
 */
std::unique_ptr<MetadataPayloadExchange> make_metadata_payload_exchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    MetadataPayloadExchange::AllocateBufferFn allocate_buffer_fn,
    Duration allocation_timeout,
    BufferResource* br,
    config::Options options,
    TagMetadataPayloadExchange::ForcedReceive forced_receive =
        TagMetadataPayloadExchange::ForcedReceive::MOVE_TO_DISK,
    ReservationContext reservation_context = {}
);

/**
 * @brief Create the metadata payload exchange selected by the options of @p comm.
 *
 * Same as the overload taking options, with `comm->options()`. RapidsMPF's shuffler and
 * collectives create their exchanges with this function, so the exchange is selected by
 * the options the communicator is created with.
 *
 * @param comm The communicator to use for operations. Must not be `nullptr`.
 * @param op_id The operation ID for tagging messages.
 * @param peers The ranks to communicate with.
 * @param allocate_buffer_fn Function to allocate buffers for incoming data.
 * @param allocation_timeout Progress timeout for receive buffer allocations.
 * @param br Buffer resource. Must not be `nullptr`.
 * @param forced_receive What happens to the payload of a message whose receive buffer
 * was forced (see `TagMetadataPayloadExchange`).
 * @param reservation_context Opaque telemetry attribution token for the reservations made
 * by the exchange itself (see `TagMetadataPayloadExchange`).
 * @return The exchange.
 *
 * @throws std::invalid_argument If @p comm is `nullptr`.
 */
std::unique_ptr<MetadataPayloadExchange> make_metadata_payload_exchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    MetadataPayloadExchange::AllocateBufferFn allocate_buffer_fn,
    Duration allocation_timeout,
    BufferResource* br,
    TagMetadataPayloadExchange::ForcedReceive forced_receive =
        TagMetadataPayloadExchange::ForcedReceive::MOVE_TO_DISK,
    ReservationContext reservation_context = {}
);

}  // namespace rapidsmpf::communicator
