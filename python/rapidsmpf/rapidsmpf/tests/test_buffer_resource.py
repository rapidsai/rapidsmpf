# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import os
import pathlib
from typing import TYPE_CHECKING

import numpy as np
import pytest

import rmm
import rmm.mr
from rmm.pylibrmm.stream import Stream

from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.error import ReservationError
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    BufferResource,
    MemoryEventBatch,
    OwningDeviceMemoryResource,
    ReservationEvent,
    ReservationEventBatch,
    SpillEvent,
    SpillEventBatch,
    SpillReason,
    allow_overbooking_by_default_from_options,
    max_reservation_events_from_options,
    max_spill_events_from_options,
    memory_reserve_timeout_from_options,
    spill_dir_from_options,
)
from rapidsmpf.memory.memory_reservation import opaque_memory_usage
from rapidsmpf.memory.reservation_events import (
    ReservationContext,
    ReservationContextCreator,
)
from rapidsmpf.memory.spill import spill_partitions
from rapidsmpf.statistics import Statistics
from rapidsmpf.testing import generate_packed_data
from rapidsmpf.utils.memory import _MAX_RESERVATION_BYTES

if TYPE_CHECKING:
    from collections.abc import Callable


def KiB(x: int) -> int:
    return x * 2**10


def test_buffer_resource() -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={MemoryType.DEVICE: KiB(100)})
    # Memory availability starts at the configured limit, with nothing reserved.
    assert br.memory_available(MemoryType.DEVICE) == KiB(100)
    assert br.memory_available_for_reservation(MemoryType.DEVICE) == KiB(100)
    assert br.memory_available_for_reservation(MemoryType.HOST) == br.memory_available(
        MemoryType.HOST
    )


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_memory_reservation(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})
    res1, ob = br.reserve(mem_type, KiB(100), allow_overbooking=False)
    assert res1.br is br
    assert res1.mem_type == mem_type
    assert res1.size == KiB(100)
    assert ob == 0

    # Allow overbooking.
    res2, ob = br.reserve(mem_type, KiB(100), allow_overbooking=True)
    assert res2.br is br
    assert res2.mem_type == mem_type
    assert res2.size == KiB(100)
    assert ob == KiB(100)

    # Disallow overbooking, but reserve() never fails. Instead, the size
    # of the reservation becomes zero.
    res3, ob = br.reserve(mem_type, KiB(100), allow_overbooking=False)
    assert res3.br is br
    assert res3.mem_type == mem_type
    assert res3.size == KiB(0)
    assert ob == KiB(200)

    # Deleting reservations, lowers the current overbooking.
    del res3
    _, ob = br.reserve(mem_type, KiB(0), allow_overbooking=False)
    assert ob == KiB(100)
    del res2
    _, ob = br.reserve(mem_type, KiB(0), allow_overbooking=False)
    assert ob == KiB(0)

    # We can also partial release a reservation.
    assert br.release(res1, KiB(60)) == KiB(40)
    assert res1.size == KiB(40)
    assert br.release(res1, KiB(40)) == KiB(0)
    assert res1.size == KiB(0)

    # But a reservation cannot go to negative.
    with pytest.raises(
        ReservationError,
        match="isn't big enough",
    ):
        br.release(res1, KiB(10))


def assert_empty_batch(batch: MemoryEventBatch) -> None:
    assert isinstance(batch, MemoryEventBatch)
    assert batch.reservation_events == []
    assert batch.dropped_reservation_event_count == 0
    assert batch.spill_events == []
    assert batch.dropped_spill_event_count == 0


def test_memory_event_recording_lifecycle() -> None:
    br = BufferResource(rmm.mr.CudaMemoryResource())
    context = ReservationContextCreator().create()
    br.set_memory_limit(MemoryType.DEVICE, 10)
    assert_empty_batch(br.drain_memory_events())
    assert_empty_batch(br.stop_memory_event_recording())

    br.start_memory_event_recording()
    with pytest.raises(RuntimeError, match="already active"):
        br.start_memory_event_recording()
    reservation, _ = br.reserve(
        MemoryType.DEVICE,
        4,
        allow_overbooking=False,
        reservation_context=context,
    )
    assert reservation.reservation_context == context
    first = br.drain_memory_events()
    assert first.dropped_reservation_event_count == 0
    assert len(first.reservation_events) == 1
    (event,) = first.reservation_events
    assert event.timestamp_ns > 0
    assert event == ReservationEvent(
        timestamp_ns=event.timestamp_ns,
        reservation_context=context,
        memory_type=MemoryType.DEVICE,
        byte_delta=4,
    )
    assert_empty_batch(br.drain_memory_events())

    assert br.release(reservation, 1) == 3
    reservation.clear()
    br.set_memory_limit(MemoryType.DEVICE, -7)
    empty, _ = br.reserve(
        MemoryType.DEVICE,
        1,
        allow_overbooking=False,
    )
    assert empty.size == 0
    final = br.stop_memory_event_recording()
    assert final.dropped_reservation_event_count == 0
    assert [
        (event.reservation_context, event.memory_type, event.byte_delta)
        for event in final.reservation_events
    ] == [
        (context, MemoryType.DEVICE, -1),
        (context, MemoryType.DEVICE, -3),
    ]
    assert_empty_batch(br.stop_memory_event_recording())


def test_reservation_contexts_are_opaque_copyable_and_unique() -> None:
    creator = ReservationContextCreator()
    first = creator.create()
    second = creator.create()

    assert first == copy.copy(first) == copy.deepcopy(first)
    assert first != second
    assert first.is_attributed
    assert not ReservationContext().is_attributed

    br = BufferResource(rmm.mr.CudaMemoryResource())
    with pytest.raises(TypeError, match="ReservationContext"):
        br.reserve(
            MemoryType.DEVICE,
            1,
            allow_overbooking=False,
            reservation_context=1,  # type: ignore[arg-type]
        )


def test_memory_resource_introspection() -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        memory_limits={MemoryType.HOST: 123},
        periodic_spill_check=None,
    )
    assert br.memory_limit(MemoryType.HOST) == 123
    assert br.is_reservable(MemoryType.DEVICE)
    assert br.is_reservable(MemoryType.HOST)
    assert not br.is_reservable(MemoryType.PINNED_HOST)
    assert not br.is_reservable(MemoryType.DISK)


def test_host_memory_availability_tracks_live_allocations() -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        memory_limits={MemoryType.HOST: KiB(10)},
        periodic_spill_check=None,
    )
    reservation, _ = br.reserve(MemoryType.HOST, KiB(4), allow_overbooking=False)
    buffer = br.make_buffer(KiB(4), Stream(), reservation)
    assert br.memory_available(MemoryType.HOST) == KiB(6)

    del buffer
    assert br.memory_available(MemoryType.HOST) == KiB(10)


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_reserve_rejects_size_underflow(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    with pytest.raises(ValueError, match="underflow"):
        br.reserve(mem_type, _MAX_RESERVATION_BYTES + 1, allow_overbooking=True)

    res, _ = br.reserve(mem_type, _MAX_RESERVATION_BYTES, allow_overbooking=True)
    assert res.size == _MAX_RESERVATION_BYTES


def test_stream_pool() -> None:
    """Test that stream_pool parameter can be configured."""
    mr = rmm.mr.CudaMemoryResource()

    # Test with default stream pool size (16)
    br_default = BufferResource(mr)
    assert br_default.stream_pool.get_pool_size() == 16

    # Test with custom stream pool
    custom_pool = rmm.pylibrmm.cuda_stream_pool.CudaStreamPool(pool_size=32)
    br_custom = BufferResource(mr, stream_pool=custom_pool)
    assert br_custom.stream_pool.get_pool_size() == 32


def test_statistics() -> None:
    """Test that statistics parameter can be configured."""
    mr = rmm.mr.CudaMemoryResource()

    # Disabled by default
    br_default = BufferResource(mr)
    assert not br_default.statistics.enabled

    # Test with enabled statistics (with memory profiling)
    stats = Statistics(enable=True)
    br_with_mr = BufferResource(mr, statistics=stats)
    assert br_with_mr.statistics is stats


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_opaque_memory_usage_basic(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(50), allow_overbooking=False)
    assert res.size == KiB(50)

    with opaque_memory_usage(res) as yielded_res:
        assert yielded_res is res
        assert res.size == KiB(50)

    assert res.size == 0


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_opaque_memory_usage_clears_on_exception(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(60), allow_overbooking=False)
    assert res.size == KiB(60)

    with pytest.raises(ValueError, match="test exception"), opaque_memory_usage(res):
        raise ValueError("test exception")

    assert res.size == 0


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_opaque_memory_usage_multiple_reservations(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(200)})

    res1, _ = br.reserve(mem_type, KiB(50), allow_overbooking=False)
    assert res1.size == KiB(50)

    with opaque_memory_usage(res1):
        assert res1.size == KiB(50)

    assert res1.size == 0

    res2, _ = br.reserve(mem_type, KiB(75), allow_overbooking=False)
    assert res2.size == KiB(75)

    with opaque_memory_usage(res2):
        assert res2.size == KiB(75)

    assert res2.size == 0


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_opaque_memory_usage_nested(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(200)})

    res1, _ = br.reserve(mem_type, KiB(40), allow_overbooking=False)
    res2, _ = br.reserve(mem_type, KiB(60), allow_overbooking=False)
    assert res1.size == KiB(40)
    assert res2.size == KiB(60)

    with opaque_memory_usage(res1):
        assert res1.size == KiB(40)
        with opaque_memory_usage(res2):
            assert res1.size == KiB(40)
            assert res2.size == KiB(60)
        assert res1.size == KiB(40)
        assert res2.size == 0

    assert res1.size == 0
    assert res2.size == 0


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_opaque_memory_usage_partial_consumption(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(80), allow_overbooking=False)
    assert res.size == KiB(80)

    with opaque_memory_usage(res):
        br.release(res, KiB(30))
        assert res.size == KiB(50)
    assert res.size == 0

    with opaque_memory_usage(res):
        assert res.size == 0
    assert res.size == 0


def test_device_mr_property_tracks_allocations() -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={MemoryType.DEVICE: KiB(1024)})
    assert isinstance(br.device_mr, OwningDeviceMemoryResource)

    avail_before = br.memory_available(MemoryType.DEVICE)

    # Allocation through the tracked view is visible to the BR.
    buf_tracked = rmm.DeviceBuffer(size=KiB(64), mr=br.device_mr)
    avail_after_tracked = br.memory_available(MemoryType.DEVICE)
    assert avail_after_tracked == avail_before - KiB(64)

    # Allocation through the original (unwrapped) MR bypasses tracking.
    buf_untracked = rmm.DeviceBuffer(size=KiB(64), mr=mr)
    avail_after_untracked = br.memory_available(MemoryType.DEVICE)
    assert avail_after_untracked == avail_after_tracked

    del buf_tracked, buf_untracked


def test_device_mr_outlives_buffer_resource() -> None:
    expected = np.arange(KiB(64), dtype=int)

    # Write data and delete the buffer resource.
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr)
    buf = rmm.DeviceBuffer(size=expected.nbytes, mr=br.device_mr)
    buf.copy_from_host(expected.tobytes())
    del br

    # Read the data back and verify it survived.
    got = np.frombuffer(buf.copy_to_host(), dtype=int)
    assert np.array_equal(got, expected)
    del buf


def test_reserve_or_fail() -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={MemoryType.DEVICE: KiB(100)})

    # Succeeds on the first available memory type.
    res = br.reserve_or_fail(KiB(50), [MemoryType.DEVICE, MemoryType.HOST])
    assert res.size == KiB(50)
    assert res.mem_type == MemoryType.DEVICE

    # When device is exhausted, falls back to HOST.
    res2 = br.reserve_or_fail(KiB(100), [MemoryType.DEVICE, MemoryType.HOST])
    assert res2.size == KiB(100)
    assert res2.mem_type == MemoryType.HOST

    # When no memory type can satisfy the request, raises RuntimeError.
    with pytest.raises(RuntimeError, match="failed to reserve memory"):
        br.reserve_or_fail(KiB(200), [MemoryType.DEVICE])


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
@pytest.mark.parametrize("split_size", [0, KiB(30), KiB(80)])
def test_reservation_split(mem_type: MemoryType, split_size: int) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(80), allow_overbooking=False)
    available = br.memory_available_for_reservation(mem_type)

    child = res.split(split_size)
    assert child.size == split_size
    assert child.mem_type == mem_type
    assert child.br is br
    assert res.size == KiB(80) - split_size
    # The split redistributes bytes between the two reservations, it doesn't
    # reserve anything new.
    assert br.memory_available_for_reservation(mem_type) == available


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_reservation_split_too_large(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(40), allow_overbooking=False)
    with pytest.raises(ReservationError, match="isn't big enough"):
        res.split(KiB(41))
    # The failed split leaves the reservation untouched.
    assert res.size == KiB(40)


@pytest.mark.parametrize("mem_type", [MemoryType.DEVICE, MemoryType.HOST])
def test_reservation_split_releases_on_scope_exit(mem_type: MemoryType) -> None:
    mr = rmm.mr.CudaMemoryResource()
    br = BufferResource(mr, memory_limits={mem_type: KiB(100)})

    res, _ = br.reserve(mem_type, KiB(100), allow_overbooking=False)
    available = br.memory_available_for_reservation(mem_type)

    with opaque_memory_usage(res.split(KiB(60))) as child:
        assert child.size == KiB(60)
        assert br.memory_available_for_reservation(mem_type) == available

    assert child.size == 0
    assert res.size == KiB(40)
    assert br.memory_available_for_reservation(mem_type) == available + KiB(60)


def check_spill_directory(br: BufferResource, parent: pathlib.Path) -> None:
    # The buffer resource owns a unique `<parent>/<pid>-XXXXXX` subdirectory.
    assert br.spill_directory is not None
    spill_dir = pathlib.Path(br.spill_directory)
    assert spill_dir.parent == parent
    assert spill_dir.name.startswith(f"{os.getpid()}-")
    assert spill_dir.is_dir()


def test_spill_directory_default() -> None:
    br = BufferResource(rmm.mr.CudaMemoryResource())
    assert br.spill_directory is None
    assert br.is_reservable(MemoryType.DEVICE)
    assert not br.is_reservable(MemoryType.PINNED_HOST)
    assert br.is_reservable(MemoryType.HOST)
    assert not br.is_reservable(MemoryType.DISK)


@pytest.mark.parametrize("as_str", [False, True])
def test_spill_directory(tmp_path: pathlib.Path, *, as_str: bool) -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        spill_directory=str(tmp_path) if as_str else tmp_path,
    )
    check_spill_directory(br, tmp_path)
    assert br.is_reservable(MemoryType.DISK)


def test_reservation_policy_defaults() -> None:
    br = BufferResource(rmm.mr.CudaMemoryResource())
    assert br.memory_reserve_timeout == pytest.approx(0.1)
    assert br.allow_overbooking_by_default is True

    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), Options())
    assert br.memory_reserve_timeout == pytest.approx(0.1)
    assert br.allow_overbooking_by_default is True


def test_reservation_policy_from_options() -> None:
    options = Options(
        {"memory_reserve_timeout": "250ms", "allow_overbooking_by_default": "false"}
    )
    assert memory_reserve_timeout_from_options(options) == pytest.approx(0.25)
    assert allow_overbooking_by_default_from_options(options) is False
    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
    assert br.memory_reserve_timeout == pytest.approx(0.25)
    assert br.allow_overbooking_by_default is False

    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        memory_reserve_timeout=2.0,
        allow_overbooking_by_default=False,
    )
    assert br.memory_reserve_timeout == pytest.approx(2.0)
    assert br.allow_overbooking_by_default is False


def test_max_events_defaults() -> None:
    br = BufferResource(rmm.mr.CudaMemoryResource())
    assert br.max_reservation_events == 1_000_000
    assert br.max_spill_events == 1_000_000
    options = Options()
    assert max_reservation_events_from_options(options) == 1_000_000
    assert max_spill_events_from_options(options) == 1_000_000
    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
    assert br.max_reservation_events == 1_000_000
    assert br.max_spill_events == 1_000_000


def test_max_events_from_options() -> None:
    options = Options({"max_reservation_events": "5", "max_spill_events": "7"})
    assert max_reservation_events_from_options(options) == 5
    assert max_spill_events_from_options(options) == 7
    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
    assert br.max_reservation_events == 5
    assert br.max_spill_events == 7


@pytest.mark.parametrize(
    "option,from_options",
    [
        ("max_reservation_events", max_reservation_events_from_options),
        ("max_spill_events", max_spill_events_from_options),
    ],
)
def test_max_events_must_not_be_negative(
    option: str, from_options: Callable[[Options], int]
) -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        from_options(Options({option: "-1"}))
    caps = {"max_reservation_events": 1, "max_spill_events": 1, option: -1}
    with pytest.raises(ValueError, match="must not be negative"):
        BufferResource(
            rmm.mr.CudaMemoryResource(),
            max_reservation_events=caps["max_reservation_events"],
            max_spill_events=caps["max_spill_events"],
        )


def test_max_reservation_events_drops_excess() -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        memory_limits={MemoryType.DEVICE: KiB(1)},
        max_reservation_events=2,
    )
    br.start_memory_event_recording()
    reservation, _ = br.reserve(MemoryType.DEVICE, 100, allow_overbooking=False)
    br.release(reservation, 25)
    br.release(reservation, 25)  # Dropped.
    reservation.clear()  # Dropped.

    drained = br.drain_memory_events()
    assert [event.byte_delta for event in drained.reservation_events] == [100, -25]
    assert drained.dropped_reservation_event_count == 2

    # Draining frees space and resets the dropped count.
    reservation, _ = br.reserve(MemoryType.DEVICE, 10, allow_overbooking=False)
    final = br.stop_memory_event_recording()
    assert [event.byte_delta for event in final.reservation_events] == [10]
    assert final.dropped_reservation_event_count == 0
    del reservation


def test_max_events_are_independent(stream: Stream) -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(), max_reservation_events=1, max_spill_events=2
    )
    partitions = [generate_packed_data(10, 0, stream, br) for _ in range(3)]
    br.start_memory_event_recording()
    spill_partitions(partitions, br=br)
    drained = br.drain_memory_events()
    # One reservation for all partitions, released by three moves.
    assert len(drained.reservation_events) == 1
    assert drained.dropped_reservation_event_count == 3
    assert len(drained.spill_events) == 2
    assert drained.dropped_spill_event_count == 1
    assert_empty_batch(br.stop_memory_event_recording())


def test_drain_reservation_events_preserves_spill_events(stream: Stream) -> None:
    br = BufferResource(
        rmm.mr.CudaMemoryResource(),
        periodic_spill_check=None,
        max_reservation_events=1,
        max_spill_events=1,
    )
    partitions = [generate_packed_data(10, 0, stream, br) for _ in range(2)]
    owner = ReservationContextCreator().create()

    idle = br.drain_reservation_events()
    assert idle.reservation_events == []
    assert idle.dropped_reservation_event_count == 0

    br.start_memory_event_recording()
    spill_partitions(partitions, br=br, reservation_context=owner)
    # Leave the spill events buffered, but discard reservations made by spilling.
    br.drain_reservation_events()
    reservation, _ = br.reserve(
        MemoryType.DEVICE, 100, allow_overbooking=False, reservation_context=owner
    )
    # The reservation event filled the cap, so both release events are dropped.
    br.release(reservation, 25)
    br.release(reservation, 75)

    batch = br.drain_reservation_events()
    assert isinstance(batch, ReservationEventBatch)
    (event,) = batch.reservation_events
    assert event.reservation_context == owner
    assert event.memory_type == MemoryType.DEVICE
    assert event.byte_delta == 100
    assert batch.dropped_reservation_event_count == 2

    empty = br.drain_reservation_events()
    assert empty.reservation_events == []
    assert empty.dropped_reservation_event_count == 0

    final = br.drain_memory_events()
    assert final.reservation_events == []
    assert final.dropped_reservation_event_count == 0
    (spill,) = final.spill_events
    assert spill.owner == owner
    assert final.dropped_spill_event_count == 1
    assert_empty_batch(br.stop_memory_event_recording())


def test_max_events_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDSMPF_MAX_RESERVATION_EVENTS", "3")
    monkeypatch.setenv("RAPIDSMPF_MAX_SPILL_EVENTS", "4")
    options = Options(get_environment_variables())
    assert max_reservation_events_from_options(options) == 3
    assert max_spill_events_from_options(options) == 4


def test_memory_event_types() -> None:
    owner = ReservationContextCreator().create()

    def make(trigger: ReservationContext) -> SpillEvent:
        return SpillEvent(
            start_ns=1,
            end_ns=2,
            reason=SpillReason.PERIODIC,
            trigger=trigger,
            owner=owner,
            source_type=MemoryType.DEVICE,
            destination_type=MemoryType.HOST,
            bytes=8,
        )

    event = make(ReservationContext())
    assert event.reason == SpillReason.PERIODIC
    assert event.source_type == MemoryType.DEVICE
    assert event.destination_type == MemoryType.HOST
    assert event == make(ReservationContext())
    assert event != make(owner)
    assert "PERIODIC" in repr(event)

    batch = MemoryEventBatch(reservation_events=[], spill_events=[event])
    assert batch.spill_events == [event]
    assert batch.dropped_spill_event_count == 0
    assert "spill_events=<1 events>" in repr(batch)
    assert MemoryEventBatch(reservation_events=[]).spill_events == []

    reservation_batch = ReservationEventBatch(reservation_events=[])
    assert reservation_batch.reservation_events == []
    assert reservation_batch.dropped_reservation_event_count == 0
    assert "reservation_events=<0 events>" in repr(reservation_batch)

    spill_batch = SpillEventBatch(spill_events=[])
    assert spill_batch.spill_events == []
    assert spill_batch.dropped_spill_event_count == 0
    assert "spill_events=<0 events>" in repr(spill_batch)


def test_spill_directory_from_options(tmp_path: pathlib.Path) -> None:
    options = Options({"disk_spill_dir": str(tmp_path)})
    assert spill_dir_from_options(options) == tmp_path
    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
    check_spill_directory(br, tmp_path)


@pytest.mark.parametrize("value", [None, "false", "none", ""])
def test_spill_directory_from_options_disabled(value: str | None) -> None:
    options = Options({} if value is None else {"disk_spill_dir": value})
    assert spill_dir_from_options(options) is None
    br = BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
    assert br.spill_directory is None


def test_spill_directory_from_options_whitespace() -> None:
    options = Options({"disk_spill_dir": "   "})
    with pytest.raises(ValueError, match="disk_spill_dir"):
        spill_dir_from_options(options)
    with pytest.raises(ValueError, match="disk_spill_dir"):
        BufferResource.from_options(rmm.mr.CudaMemoryResource(), options)
