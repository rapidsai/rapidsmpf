# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from rapidsmpf.error import BadAlloc, OutOfMemory, ReservationError
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import BufferResource

if TYPE_CHECKING:
    import rmm.mr

    from rapidsmpf.memory.buffer_resource import SpillRecorder


@pytest.mark.parametrize(
    "error",
    [
        MemoryError,
        ReservationError,
        OutOfMemory,
        BadAlloc,
        TypeError,
        ValueError,
        IOError,
        IndexError,
        OverflowError,
        ArithmeticError,
        RuntimeError,
    ],
)
def test_error_handling(
    device_mr: rmm.mr.CudaMemoryResource, error: type[Exception]
) -> None:
    def spill(amount: int, recorder: SpillRecorder) -> int:
        raise error

    br = BufferResource(device_mr, periodic_spill_check=None)
    br.spill_manager.add_spill_function(spill, 0)
    with pytest.raises(error):
        br.spill_manager.spill(10)


def test_spill_function(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    track_spilled = [0]

    def spill_unlimited(amount: int, recorder: SpillRecorder) -> int:
        track_spilled[0] += amount
        return amount

    f1 = br.spill_manager.add_spill_function(spill_unlimited, priority=0)
    assert br.spill_manager.spill(10) == 10
    assert track_spilled[0] == 10
    track_spilled[0] = 0

    def spill_not_needed(amount: int, recorder: SpillRecorder) -> int:
        raise ValueError("shouldn't be needed")

    f2 = br.spill_manager.add_spill_function(spill_not_needed, priority=-1)
    assert br.spill_manager.spill(10) == 10
    assert track_spilled[0] == 10
    track_spilled[0] = 0

    def spill_limited(amount: int, recorder: SpillRecorder) -> int:
        return 5

    f3 = br.spill_manager.add_spill_function(spill_limited, priority=1)
    assert br.spill_manager.spill(10) == 10
    assert track_spilled[0] == 5  # Note `track_spilled` doesn't track `spill_limited`.
    track_spilled[0] = 0

    br.spill_manager.remove_spill_function(f3)
    assert br.spill_manager.spill(10) == 10
    assert track_spilled[0] == 10

    br.spill_manager.remove_spill_function(f1)
    with pytest.raises(ValueError, match="shouldn't be needed"):
        br.spill_manager.spill(10)

    br.spill_manager.remove_spill_function(f2)
    assert br.spill_manager.spill(10) == 0
    assert track_spilled[0] == 10


def test_spill_function_outlive_buffer_resource(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    spill_manager = BufferResource(device_mr, periodic_spill_check=None).spill_manager
    with pytest.raises(ValueError):
        spill_manager.add_spill_function(lambda amount, recorder: amount, 0)
    with pytest.raises(ValueError):
        spill_manager.remove_spill_function(0)
    with pytest.raises(ValueError):
        spill_manager.spill(10)
    with pytest.raises(ValueError):
        spill_manager.spill_to_make_headroom(10)
    with pytest.raises(ValueError):
        spill_manager.spill_generation(MemoryType.DEVICE)
    with pytest.raises(ValueError):
        spill_manager.spilling_now(MemoryType.DEVICE)


def test_periodic_spill_check(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    # Create a buffer resource with a negative limit to trigger spilling and
    # a periodic spill check enabled. (memory_available = limit - allocated; with
    # limit = -100 and no allocations, the available value is always negative.)
    br = BufferResource(
        device_mr,
        memory_limits={MemoryType.DEVICE: -100},
        periodic_spill_check=1e-3,
    )

    track_spilled = [0]

    def spill(amount: int, recorder: SpillRecorder) -> int:
        track_spilled[0] += amount
        return amount

    br.spill_manager.add_spill_function(spill, priority=0)
    # After a short sleep, we expect many calls to `spill()` by the periodic check.
    time.sleep(0.1)
    assert track_spilled[0] > 1


def test_reserve_device_memory_and_spill(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    # Create a buffer resource with a fixed limit of 100 bytes.
    br = BufferResource(
        device_mr,
        memory_limits={MemoryType.DEVICE: 100},
        periodic_spill_check=None,
    )

    track_spilled = [0]

    def spill(amount: int, recorder: SpillRecorder) -> int:
        track_spilled[0] += amount
        return amount

    br.spill_manager.add_spill_function(spill, priority=0)

    # We expect to spill on the amount over 100 bytes (the fixed limit).
    res = br.reserve_device_memory_and_spill(100, allow_overbooking=True)
    assert track_spilled[0] == 0
    res = br.reserve_device_memory_and_spill(1000, allow_overbooking=True)
    assert track_spilled[0] == 1000
    del res


def test_spill_function_only_called_for_device(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    calls: list[int] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        calls.append(amount)
        return amount

    br.spill_manager.add_spill_function(spill, priority=0)
    assert br.spill_manager.spill(10) == 10
    # Python spill functions are not invoked for other memory types.
    assert br.spill_manager.spill(20, mem_type=MemoryType.HOST) == 0
    assert calls == [10]


def test_spill_rejects_unspillable_mem_type(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    with pytest.raises(ValueError):
        br.spill_manager.spill(10, mem_type=MemoryType.DISK)


def test_spill_generation(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    sm = br.spill_manager
    sm.add_spill_function(lambda amount, recorder: 0, priority=0)

    start = sm.spill_generation(MemoryType.DEVICE)
    assert sm.spill(0) == 0
    assert sm.spill_generation(MemoryType.DEVICE) == start
    # Incremented also when nothing could be spilled.
    assert sm.spill(10) == 0
    assert sm.spill_generation(MemoryType.DEVICE) == start + 1


def test_spill_generation_per_memory_type(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    sm = br.spill_manager
    device = sm.spill_generation(MemoryType.DEVICE)
    host = sm.spill_generation(MemoryType.HOST)
    sm.spill(10, mem_type=MemoryType.HOST)
    assert sm.spill_generation(MemoryType.HOST) == host + 1
    assert sm.spill_generation(MemoryType.DEVICE) == device
    sm.spill(10, mem_type=MemoryType.DEVICE)
    assert sm.spill_generation(MemoryType.HOST) == host + 1
    assert sm.spill_generation(MemoryType.DEVICE) == device + 1
    assert sm.spill_generation(MemoryType.DISK) == 0


def test_spilling_now(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    sm = br.spill_manager
    seen: list[tuple[bool, bool, int]] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        seen.append(
            (
                sm.spilling_now(MemoryType.DEVICE),
                sm.spilling_now(MemoryType.HOST),
                sm.spill_generation(MemoryType.DEVICE),
            )
        )
        return amount

    sm.add_spill_function(spill, priority=0)
    start = sm.spill_generation(MemoryType.DEVICE)
    assert not sm.spilling_now(MemoryType.DEVICE)
    assert sm.spill(10) == 10
    # In flight, and not yet counted, while the spill function runs.
    assert seen == [(True, False, start)]
    assert not sm.spilling_now(MemoryType.DEVICE)
    assert sm.spill_generation(MemoryType.DEVICE) == start + 1


def test_spill_generation_when_spill_function_raises(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    sm = br.spill_manager

    def spill(amount: int, recorder: SpillRecorder) -> int:
        raise RuntimeError("spill failed")

    sm.add_spill_function(spill, priority=0)
    start = sm.spill_generation(MemoryType.DEVICE)
    with pytest.raises(RuntimeError, match="spill failed"):
        sm.spill(10)
    assert sm.spill_generation(MemoryType.DEVICE) == start + 1
    assert not sm.spilling_now(MemoryType.DEVICE)


def test_spill_to_make_headroom(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    limit = 1000
    br = BufferResource(
        device_mr,
        memory_limits={MemoryType.DEVICE: limit},
        periodic_spill_check=None,
    )
    sm = br.spill_manager
    calls: list[int] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        calls.append(amount)
        return 30

    sm.add_spill_function(spill, priority=0)
    assert br.memory_available_for_reservation(MemoryType.DEVICE) == limit

    # The headroom is already available.
    generation = sm.spill_generation(MemoryType.DEVICE)
    assert sm.spill_to_make_headroom(limit) == (0, 0)
    assert calls == []
    assert sm.spill_generation(MemoryType.DEVICE) == generation

    # The spill function is asked for the deficit and frees less than that.
    assert sm.spill_to_make_headroom(limit + 100, MemoryType.DEVICE) == (100, 30)
    assert calls == [100]
    assert sm.spill_generation(MemoryType.DEVICE) == generation + 1


def test_spill_to_make_headroom_host(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    limit = 1000
    br = BufferResource(
        device_mr,
        memory_limits={MemoryType.HOST: limit},
        periodic_spill_check=None,
    )
    sm = br.spill_manager
    calls: list[int] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        calls.append(amount)
        return amount

    sm.add_spill_function(spill, priority=0)
    assert br.memory_available_for_reservation(MemoryType.HOST) == limit
    # Python spill functions are not called for host memory.
    assert sm.spill_to_make_headroom(limit + 100, MemoryType.HOST) == (100, 0)
    assert calls == []


def test_spill_to_make_headroom_negative(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    br.set_memory_limit(MemoryType.DEVICE, -50)
    assert br.memory_available_for_reservation(MemoryType.DEVICE) == -50
    sm = br.spill_manager
    sm.add_spill_function(lambda amount, recorder: amount, priority=0)

    assert sm.spill_to_make_headroom(-60) == (0, 0)
    assert sm.spill_to_make_headroom(-10) == (40, 40)


def test_spill_to_make_headroom_rejects_unspillable_mem_type(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    with pytest.raises(ValueError):
        br.spill_manager.spill_to_make_headroom(10, MemoryType.DISK)
