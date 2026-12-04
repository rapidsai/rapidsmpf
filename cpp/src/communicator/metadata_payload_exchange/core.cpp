/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ranges>

#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/error.hpp>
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
            request_headroom(br, size);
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
    headroom_rounds_ = {};
    return br->make_buffer(br->stream_pool()->get_stream(), std::move(*res));
}

void HeadroomRequestingAllocator::request_headroom(BufferResource* br, std::size_t size) {
    auto& spill_manager = br->spill_manager();
    auto const headroom = safe_cast<std::int64_t>(size);
    auto const available = br->memory_available_for_reservation();
    auto reservable =
        ADDRESSABLE_MEMORY_TYPES | std::views::filter([br](MemoryType mem_type) {
            return br->is_reservable(mem_type);
        });
    // If a type has room, the next allocation attempt can take it.
    if (std::ranges::any_of(reservable, [&](MemoryType mem_type) {
            return available[mem_type] >= headroom;
        }))
    {
        return;
    }
    // Ask the most preferred type that may still free memory. A type's request is
    // pending until the spill thread has handled its round. If that round found
    // nothing to spill, move on to the next type until a periodic spill check interval
    // has passed, otherwise ask the type again. Data can become spillable without an
    // allocation succeeding, e.g. a received message that reaches its consumer.
    auto const interval = spill_manager.periodic_spill_check();
    if (!interval.has_value()) {
        return;  // No periodic spill thread.
    }
    for (auto const mem_type : reservable) {
        auto& last_round = headroom_rounds_[mem_type];
        if (last_round.has_value()) {
            auto const requests = spill_manager.headroom_requests(mem_type);
            if (requests.rounds_handled < *last_round) {
                return;  // Still pending.
            }
            if (requests.last_result.deficit > 0 && requests.last_result.spilled == 0
                && std::chrono::steady_clock::now() - requests.last_handled_at
                       < *interval)
            {
                continue;  // Nothing to spill.
            }
        }
        auto const round = spill_manager.request_headroom(headroom, mem_type);
        if (!round.has_value()) {
            return;  // No periodic spill thread.
        }
        last_round = round;
        br->statistics()->add_stat("receive-headroom-requests", 1);
        return;
    }
}

}  // namespace rapidsmpf::communicator
