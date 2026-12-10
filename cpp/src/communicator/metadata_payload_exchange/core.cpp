/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstdint>
#include <vector>

#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

MetadataPayloadExchange::Message::Message(
    Rank peer_rank,
    std::vector<std::uint8_t>&& metadata,
    std::unique_ptr<Buffer> data,
    AfterSend after_send
)
    : peer_rank_(peer_rank),
      metadata_(std::move(metadata)),
      data_(std::move(data)),
      after_send_(after_send) {}

Buffer const* MetadataPayloadExchange::Message::data() const {
    return data_.get();
}

std::vector<std::uint8_t> MetadataPayloadExchange::Message::release_metadata() noexcept {
    return std::move(metadata_);
}

std::unique_ptr<Buffer> MetadataPayloadExchange::Message::release_data() noexcept {
    return std::move(data_);
}

void MetadataPayloadExchange::Message::set_data(std::unique_ptr<Buffer> buffer) {
    RAPIDSMPF_EXPECTS(data_ == nullptr, "data already set");
    data_ = std::move(buffer);
}

HeadroomRequestingAllocator::HeadroomRequestingAllocator(
    ReservationContext reservation_context
)
    : reservation_context_{reservation_context} {}

std::unique_ptr<Buffer> HeadroomRequestingAllocator::operator()(
    BufferResource* br, std::size_t size, MetadataPayloadExchange::AllocationMode mode
) {
    auto res = br->try_reserve(size, ADDRESSABLE_MEMORY_TYPES, reservation_context_);
    if (!res.has_value()) {
        if (mode == MetadataPayloadExchange::AllocationMode::MAY_FAIL) {
            if (requester_.request(
                    br->spill_manager(),
                    safe_cast<std::int64_t>(size),
                    ADDRESSABLE_MEMORY_TYPES,
                    reservation_context_
                ))
            {
                br->statistics()->add_stat("receive-headroom-requests", 1);
            }
            return nullptr;
        }
        RAPIDSMPF_EXPECTS(
            br->allow_overbooking_by_default() == AllowOverbooking::YES,
            "receive buffer allocation made no progress within the allocation timeout "
            "and overbooking is not allowed",
            std::runtime_error
        );
        // Fall back to overbooking host memory as a last resort.
        res = br->reserve(
                    MemoryType::HOST, size, AllowOverbooking::YES, reservation_context_
        )
                  .first;
    }
    requester_.reset();
    return br->make_buffer(br->stream_pool()->get_stream(), std::move(*res));
}

MoveForcedReceiveToDisk::MoveForcedReceiveToDisk(ReservationContext reservation_context)
    : reservation_context_{reservation_context} {}

std::unique_ptr<Buffer> MoveForcedReceiveToDisk::operator()(
    BufferResource* br, std::unique_ptr<Buffer>&& buffer
) const {
    if (br->disk_resource() == nullptr) {
        return std::move(buffer);
    }
    auto const size = buffer->size;
    auto reservation = br->try_reserve(size, MemoryType::DISK, reservation_context_);
    if (!reservation.has_value()) {
        return std::move(buffer);
    }
    // `move()` only consumes `buffer` on success, so it is left intact if the move
    // throws.
    auto const source = buffer->mem_type();
    auto const start = std::chrono::steady_clock::now();
    auto ret = br->move(std::move(buffer), *reservation);
    if (source != MemoryType::DISK) {
        SpillRecorder{*br, {.reason = SpillReason::FORCED_RECEIVE}}.record({
            .owner = reservation_context_,
            .source_type = source,
            .destination_type = MemoryType::DISK,
            .bytes = size,
            .start = start,
        });
    }
    br->statistics()->add_bytes_stat("metadata-payload-exchange-moved-to-disk", size);
    return ret;
}

}  // namespace rapidsmpf::communicator
