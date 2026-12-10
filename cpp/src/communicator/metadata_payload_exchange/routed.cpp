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
    ReceiveBufferPolicy receive_buffer_policy,
    Duration allocation_timeout,
    BufferResource* br
)
    : tag_{std::make_unique<TagMetadataPayloadExchange>(
          std::move(comm),
          op_id,
          std::move(peers),
          std::move(receive_buffer_policy),
          allocation_timeout,
          br
      )} {}

std::unique_ptr<RoutedMetadataPayloadExchange>
RoutedMetadataPayloadExchange::from_options(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    ReceiveBufferPolicy receive_buffer_policy,
    Duration allocation_timeout,
    BufferResource* br,
    [[maybe_unused]] config::Options options
) {
    // No option is read yet; route settings will be read from `options` here.
    return std::make_unique<RoutedMetadataPayloadExchange>(
        std::move(comm),
        op_id,
        std::move(peers),
        std::move(receive_buffer_policy),
        allocation_timeout,
        br
    );
}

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
