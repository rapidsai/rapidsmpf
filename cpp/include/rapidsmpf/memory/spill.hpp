/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <vector>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/spill_events.hpp>

namespace rapidsmpf {

/**
 * @brief Spill partitions from device memory to host memory.
 *
 * Moves the buffer of each `PackedData` from device memory to host memory using
 * the provided buffer resource and the buffer's CUDA stream. Partitions that are
 * already in host memory are passed through unchanged.
 *
 * For device-resident partitions, a host memory reservation is made before moving
 * the buffer. If the reservation fails due to insufficient host memory, an exception
 * is thrown. Overbooking is not allowed.
 *
 * @param partitions The partitions to spill.
 * @param br Buffer resource used to reserve host memory and perform the move.
 * @param reservation_context Opaque telemetry attribution token for the spill
 * reservation, and the owner of the recorded spills.
 * @param recorder The recorder of the spill request this spill belongs to, borrowed
 * for this call. If null, the spills are recorded in the session of @p br with
 * `SpillReason::UNKNOWN` and @p reservation_context as their trigger.
 *
 * @return A vector of `PackedData`, where each buffer resides in host memory.
 *
 * @throws rapidsmpf::reservation_error If host memory reservation fails.
 */
std::vector<PackedData> spill_partitions(
    std::vector<PackedData>&& partitions,
    BufferResource* br,
    ReservationContext reservation_context = {},
    SpillRecorder const* recorder = nullptr
);

/**
 * @brief Move spilled partitions back to device memory.
 *
 * Each partition is inspected to determine whether its buffer resides in device memory.
 * Buffers already in device memory are left untouched. Buffers in any other supported
 * tier, including disk, are moved to device memory using the provided buffer resource.
 *
 * If insufficient device memory is available, the buffer resource's spill manager is
 * invoked to free memory. If overbooking occurs and spilling fails to reclaim enough
 * memory, behavior depends on the `allow_overbooking` flag.
 * Once all partitions are restored, one unspill event is recorded per source tier
 * that released bytes (if recording is enabled). If a move throws, earlier moves are
 * not rolled back, but the failed restore emits no unspill events.
 *
 * @param partitions The partitions to unspill, potentially containing host- or
 * disk-resident data.
 * @param br Buffer resource responsible for memory reservation and spills.
 * @param allow_overbooking If false, ensures enough memory is freed to satisfy the
 * reservation; otherwise, allows overbooking even if spilling was insufficient.
 * @param reservation_context Opaque telemetry attribution token for the unspill
 * reservation and the trigger of the recorded unspill events.
 *
 * @return A vector of `PackedData`, each with a buffer in device memory.
 *
 * @throws rapidsmpf::reservation_error If overbooking exceeds the amount spilled and
 *         `allow_overbooking` is false.
 */
std::vector<PackedData> unspill_partitions(
    std::vector<PackedData>&& partitions,
    BufferResource* br,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context = {}
);

}  // namespace rapidsmpf
