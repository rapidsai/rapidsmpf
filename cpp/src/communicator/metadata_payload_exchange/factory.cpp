/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdexcept>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/factory.hpp>
#include <rapidsmpf/error.hpp>

namespace rapidsmpf::communicator {

std::unique_ptr<MetadataPayloadExchange> make_metadata_payload_exchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    MetadataPayloadExchange::AllocateBufferFn allocate_buffer_fn,
    Duration allocation_timeout,
    BufferResource* br,
    [[maybe_unused]] config::Options options,
    TagMetadataPayloadExchange::ForcedReceive forced_receive,
    ReservationContext reservation_context
) {
    return std::make_unique<TagMetadataPayloadExchange>(
        std::move(comm),
        op_id,
        std::move(peers),
        std::move(allocate_buffer_fn),
        allocation_timeout,
        br,
        forced_receive,
        reservation_context
    );
}

std::unique_ptr<MetadataPayloadExchange> make_metadata_payload_exchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    MetadataPayloadExchange::AllocateBufferFn allocate_buffer_fn,
    Duration allocation_timeout,
    BufferResource* br,
    TagMetadataPayloadExchange::ForcedReceive forced_receive,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        comm != nullptr, "the communicator cannot be NULL", std::invalid_argument
    );
    auto options = comm->options();
    return make_metadata_payload_exchange(
        std::move(comm),
        op_id,
        std::move(peers),
        std::move(allocate_buffer_fn),
        allocation_timeout,
        br,
        std::move(options),
        forced_receive,
        reservation_context
    );
}

}  // namespace rapidsmpf::communicator
