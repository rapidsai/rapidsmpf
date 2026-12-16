# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    BufferResource,
    SpillCause,
    SpillEventBatch,
    SpillReason,
    SpillRecorder,
)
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
        [generate_packed_data(n, 0, stream, br) for n in (10, 20)],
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
    assert len(unspilled) == 2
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
    (unspill,) = batch.spill_events
    assert unspill.source_type == MemoryType.HOST
    assert unspill.destination_type == MemoryType.DEVICE
    assert unspill.trigger == reservation_context
    assert unspill.bytes == sum(delta for delta in deltas if delta > 0)
    final = br.stop_memory_event_recording()
    assert final.reservation_events == []
    assert final.dropped_reservation_event_count == 0


def test_drain_spill_events_preserves_reservation_events(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(
        device_mr,
        periodic_spill_check=None,
        max_reservation_events=1,
        max_spill_events=1,
    )
    partitions = [generate_packed_data(n, 0, stream, br) for n in (10, 20)]
    owner = ReservationContextCreator().create()

    br.start_memory_event_recording()
    for partition in partitions:
        spill_partitions([partition], br=br, reservation_context=owner)
    # Discard incidental spill reservations before recording a known event.
    br.drain_reservation_events()
    reservation, _ = br.reserve(
        MemoryType.DEVICE, 100, allow_overbooking=False, reservation_context=owner
    )
    # The reservation event filled the cap, so the release is dropped.
    br.release(reservation, 100)

    batch = br.drain_spill_events()
    assert isinstance(batch, SpillEventBatch)
    (event,) = batch.spill_events
    assert event.owner == owner
    assert event.source_type == MemoryType.DEVICE
    assert event.destination_type == MemoryType.HOST
    assert batch.dropped_spill_event_count == 1

    empty = br.drain_spill_events()
    assert empty.spill_events == []
    assert empty.dropped_spill_event_count == 0

    reservations = br.drain_reservation_events()
    (reservation_event,) = reservations.reservation_events
    assert reservation_event.reservation_context == owner
    assert reservation_event.memory_type == MemoryType.DEVICE
    assert reservation_event.byte_delta == 100
    assert reservations.dropped_reservation_event_count == 1
    br.stop_memory_event_recording()


def test_spill_and_unspill_partitions_record_both_directions(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    owner = ReservationContextCreator().create()
    requester = ReservationContextCreator().create()
    partitions = [generate_packed_data(10, 0, stream, br)]
    br.start_memory_event_recording()
    spilled = spill_partitions(partitions, br=br, reservation_context=owner)
    unspill_partitions(
        spilled, br=br, allow_overbooking=False, reservation_context=requester
    )
    batch = br.stop_memory_event_recording()

    assert batch.dropped_spill_event_count == 0
    spill, unspill = batch.spill_events
    assert spill.reason == SpillReason.UNKNOWN
    assert spill.trigger == owner
    assert spill.owner == owner
    assert spill.source_type == MemoryType.DEVICE
    assert spill.destination_type == MemoryType.HOST
    assert unspill.reason == SpillReason.UNKNOWN
    assert unspill.trigger == requester
    assert not unspill.owner.is_attributed
    assert unspill.source_type == MemoryType.HOST
    assert unspill.destination_type == MemoryType.DEVICE
    (device_reservation,) = (
        event
        for event in batch.reservation_events
        if event.memory_type == MemoryType.DEVICE and event.byte_delta > 0
    )
    assert device_reservation.reservation_context == requester
    assert 0 < spill.start_ns <= spill.end_ns <= unspill.start_ns <= unspill.end_ns
    assert device_reservation.timestamp_ns <= unspill.start_ns
    assert spill.bytes == unspill.bytes == device_reservation.byte_delta > 0


def test_python_spill_function_receives_recorder(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    requester = ReservationContextCreator().create()
    recorders: list[SpillRecorder] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        recorders.append(recorder)
        return amount

    br.set_memory_limit(MemoryType.DEVICE, 0)
    fid = br.spill_manager.add_spill_function(spill, 0)
    try:
        br.reserve_device_memory_and_spill(
            1, allow_overbooking=True, reservation_context=requester
        )
        br.spill_manager.spill(1)
    finally:
        br.spill_manager.remove_spill_function(fid)

    reserve, direct = recorders
    assert reserve.cause.reason == SpillReason.DEVICE_RESERVATION
    assert reserve.cause.trigger == requester
    assert reserve.reason == SpillReason.DEVICE_RESERVATION
    assert reserve.trigger == requester
    assert direct.reason == SpillReason.UNKNOWN
    assert not direct.trigger.is_attributed


def test_spill_partitions_uses_recorder(
    device_mr: rmm.mr.CudaMemoryResource,
    stream: Stream,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    requester = ReservationContextCreator().create()
    holder = ReservationContextCreator().create()
    cause = SpillCause(reason=SpillReason.DEVICE_RESERVATION, trigger=requester)
    recorder = SpillRecorder(br, cause=cause)
    assert recorder.cause is cause

    br.start_memory_event_recording()
    spill_partitions(
        [generate_packed_data(10, 0, stream, br)],
        br=br,
        reservation_context=holder,
        recorder=recorder,
    )
    (event,) = br.stop_memory_event_recording().spill_events
    assert event.reason == SpillReason.DEVICE_RESERVATION
    assert event.trigger == requester
    assert event.owner == holder
