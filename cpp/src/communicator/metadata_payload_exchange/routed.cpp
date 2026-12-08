/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/routed.hpp>

namespace rapidsmpf::communicator {

RoutedMetadataPayloadExchange::RoutedMetadataPayloadExchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    AllocateBufferFn allocate_buffer_fn,
    Duration allocation_timeout,
    BufferResource* br,
    ForcedReceive forced_receive,
    ReservationContext reservation_context
)
    : tag_{std::make_unique<TagMetadataPayloadExchange>(
          std::move(comm),
          op_id,
          std::move(peers),
          std::move(allocate_buffer_fn),
          allocation_timeout,
          br,
          forced_receive,
          reservation_context
      )} {}

std::span<MemoryType const> RoutedMetadataPayloadExchange::sendable_memory_types(
    Rank dst
) const {
    return tag_->sendable_memory_types(dst);
}

void RoutedMetadataPayloadExchange::send(std::unique_ptr<Message> message) {
    tag_->send(std::move(message));
}

void RoutedMetadataPayloadExchange::send(
    std::vector<std::unique_ptr<Message>>&& messages
) {
    tag_->send(std::move(messages));
}

void RoutedMetadataPayloadExchange::progress() {
    tag_->progress();
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::recv() {
    return tag_->recv();
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::release_sent() {
    return tag_->release_sent();
}

void RoutedMetadataPayloadExchange::finish() {
    tag_->finish();
}

bool RoutedMetadataPayloadExchange::is_finished() const {
    return tag_->is_finished();
}

bool RoutedMetadataPayloadExchange::is_idle() const {
    return tag_->is_idle();
}

}  // namespace rapidsmpf::communicator
