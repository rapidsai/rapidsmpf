/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <optional>
#include <utility>

#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/spill.hpp>

namespace rapidsmpf {

std::vector<PackedData> spill_partitions(
    std::vector<PackedData>&& partitions,
    BufferResource* br,
    ReservationContext reservation_context,
    SpillRecorder const* recorder
) {
    // Sum the total size of all packed data in device memory.
    std::size_t device_size{0};
    for (auto& [_, data] : partitions) {
        if (data->mem_type() == MemoryType::DEVICE) {
            device_size += data->size;
        }
    }
    // Spill device partitions to the spill target memory types.
    auto reservation = br->reserve_or_fail(
        device_size, preference_lt(MemoryType::DEVICE, MEMORY_TYPES), reservation_context
    );
    std::optional<SpillRecorder> local_recorder;
    if (recorder == nullptr) {
        recorder =
            &local_recorder.emplace(*br, SpillCause{.trigger = reservation_context});
    }
    for (auto& [_, data] : partitions) {
        if (data->mem_type() == MemoryType::DEVICE) {
            auto const nbytes = data->size;
            auto const start = std::chrono::steady_clock::now();
            data = br->move(std::move(data), reservation);
            recorder->record({
                .owner = reservation_context,
                .source_type = MemoryType::DEVICE,
                .destination_type = reservation.mem_type(),
                .bytes = nbytes,
                .start = start,
            });
        }
    }
    return std::move(partitions);
}

std::vector<PackedData> unspill_partitions(
    std::vector<PackedData>&& partitions,
    BufferResource* br,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context
) {
    PerMemoryType<std::size_t> source_bytes;
    std::size_t non_device_size{0};
    for (auto& [_, data] : partitions) {
        auto const source = data->mem_type();
        if (source != MemoryType::DEVICE) {
            source_bytes[source] += data->size;
            non_device_size += data->size;
        }
    }

    // Unspill non-device partitions.
    auto reservation = br->reserve_device_memory_and_spill(
        non_device_size, allow_overbooking, reservation_context
    );
    auto const start = std::chrono::steady_clock::now();
    for (auto& [_, data] : partitions) {
        if (data->mem_type() != MemoryType::DEVICE) {
            data = br->move(std::move(data), reservation);
        }
    }
    auto const end = std::chrono::steady_clock::now();
    SpillRecorder const recorder{*br, {.trigger = reservation_context}};
    for (auto const source : MEMORY_TYPES) {
        if (source_bytes[source] > 0) {
            recorder.record({
                .source_type = source,
                .destination_type = MemoryType::DEVICE,
                .bytes = source_bytes[source],
                .start = start,
                .end = end,
            });
        }
    }

    return std::move(partitions);
}

}  // namespace rapidsmpf
