# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import BufferResource, SpillReason
from rapidsmpf.memory.reservation_events import ReservationContextCreator
from rapidsmpf.memory.spill import spill_partitions, unspill_partitions
from rapidsmpf.testing import generate_packed_data, validate_packed_data

if TYPE_CHECKING:
    import rmm.mr
    from rmm.pylibrmm.stream import Stream


@pytest.mark.parametrize("num_elements", [0, 1, 10])
@pytest.mark.parametrize("num_partitions", [1, 2, 10])
def test_spill_unspill_roundtrip(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
    num_elements: int,
    num_partitions: int,
) -> None:
    br = BufferResource(device_mr)
    partitions = [
        generate_packed_data(num_elements, partition_id * 100, stream, br)
        for partition_id in range(num_partitions)
    ]

    spilled = spill_partitions(partitions, br=br)
    unspilled = unspill_partitions(spilled, br=br, allow_overbooking=False)

    assert len(unspilled) == num_partitions
    for partition_id, partition in enumerate(unspilled):
        validate_packed_data(partition, num_elements, partition_id * 100)


def test_unspill_reservation_context_is_recorded(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(device_mr)
    spilled = spill_partitions(
        [generate_packed_data(10, 0, stream, br)],
        br=br,
    )
    br.start_memory_event_recording()
    reservation_context = ReservationContextCreator().create()

    unspilled = unspill_partitions(
        spilled,
        br=br,
        allow_overbooking=False,
        reservation_context=reservation_context,
    )
    assert len(unspilled) == 1
    batch = br.drain_memory_events()
    assert batch.dropped_reservation_event_count == 0
    deltas = [
        event.byte_delta
        for event in batch.reservation_events
        if event.reservation_context == reservation_context
    ]
    assert any(delta > 0 for delta in deltas)
    assert any(delta < 0 for delta in deltas)
    assert sum(deltas) == 0
    final = br.stop_memory_event_recording()
    assert final.reservation_events == []
    assert final.dropped_reservation_event_count == 0


def test_spill_partitions_records_spill_events(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(device_mr)
    owner = ReservationContextCreator().create()
    partitions = [generate_packed_data(10, 0, stream, br)]
    br.start_memory_event_recording()
    spilled = spill_partitions(partitions, br=br, reservation_context=owner)
    # Promoting data back to device memory is not a spill.
    unspill_partitions(
        spilled, br=br, allow_overbooking=False, reservation_context=owner
    )
    batch = br.stop_memory_event_recording()

    assert batch.dropped_spill_event_count == 0
    (event,) = batch.spill_events
    # A direct call runs outside any spill scope.
    assert event.reason == SpillReason.UNKNOWN
    assert not event.trigger.is_attributed
    assert event.owner == owner
    assert event.source_type == MemoryType.DEVICE
    assert event.destination_type == MemoryType.HOST
    # The spill moves exactly what `spill_partitions` reserved for it.
    assert event.bytes == batch.reservation_events[0].byte_delta > 0
    assert 0 < event.start_ns <= event.end_ns


def test_python_spill_function_inherits_caller_scope(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    requester = ReservationContextCreator().create()
    holder = ReservationContextCreator().create()
    held = [generate_packed_data(10, 0, stream, br)]

    def spill(amount: int) -> int:
        nonlocal held
        held = spill_partitions(held, br=br, reservation_context=holder)
        return amount

    br.set_memory_limit(MemoryType.DEVICE, 0)
    fid = br.spill_manager.add_spill_function(spill, 0)
    br.start_memory_event_recording()
    try:
        br.reserve_device_memory_and_spill(
            1, allow_overbooking=True, reservation_context=requester
        )
    finally:
        br.spill_manager.remove_spill_function(fid)
    batch = br.stop_memory_event_recording()

    (event,) = batch.spill_events
    assert event.reason == SpillReason.DEVICE_RESERVATION
    assert event.trigger == requester
    assert event.owner == holder
