/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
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
    headroom_requests_ = {};
    return br->make_buffer(br->stream_pool()->get_stream(), std::move(*res));
}

void HeadroomRequestingAllocator::request_headroom(BufferResource* br, std::size_t size) {
    auto& spill_manager = br->spill_manager();
    auto const headroom = safe_cast<std::int64_t>(size);
    // Read the spill generations before the available memory. A spill bumps its
    // generation after it has freed memory, so `available` then includes what every
    // spill counted in `generation` freed.
    PerMemoryType<std::uint64_t> generation{};
    for (auto const mem_type : ADDRESSABLE_MEMORY_TYPES) {
        generation[mem_type] = spill_manager.spill_generation(mem_type);
    }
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
    // pending until a spill of it has completed. If that spill freed memory, ask the
    // type again, otherwise move on to the next type. If every type has freed nothing,
    // the timeout forces a message. A spill that was already running when a request was
    // made counts as the requested one. If an earlier allocation already used the memory
    // it freed, the next type is asked early, which costs at most one extra spill.
    for (auto const mem_type : reservable) {
        auto& last = headroom_requests_[mem_type];
        if (last.has_value()) {
            if (generation[mem_type] == last->generation) {
                // Still pending. If the spill thread finds the headroom already
                // available, it doesn't spill and the generation doesn't move, so the
                // request stays pending until an allocation succeeds or the timeout
                // forces a message, as without the request.
                return;
            }
            if (available[mem_type] <= last->available) {
                continue;  // Freed nothing.
            }
        }
        spill_manager.request_headroom(headroom, mem_type);
        last = HeadroomRequest{
            .generation = generation[mem_type], .available = available[mem_type]
        };
        br->statistics()->add_stat("receive-headroom-requests", 1);
        return;
    }
}

}  // namespace rapidsmpf::communicator
