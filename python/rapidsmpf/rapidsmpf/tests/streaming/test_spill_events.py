# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import BufferResource, SpillCause, SpillReason
from rapidsmpf.memory.reservation_events import ReservationContextCreator
from rapidsmpf.memory.spill import spill_partitions
from rapidsmpf.streaming.chunks.packed_data import PackedDataChunk
from rapidsmpf.streaming.coll.sparse_alltoall import SparseAlltoall
from rapidsmpf.streaming.core.actor import define_actor, run_actor_network
from rapidsmpf.streaming.core.fanout import FanoutPolicy, fanout
from rapidsmpf.streaming.core.leaf_actor import push_to_channel
from rapidsmpf.streaming.core.message import Message
from rapidsmpf.streaming.core.spillable_messages import SpillableMessages
from rapidsmpf.testing import generate_packed_data

if TYPE_CHECKING:
    import rmm.mr

    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.buffer_resource import MemoryEventBatch, SpillRecorder
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context


def make_message(context: Context, offset: int) -> Message[PackedDataChunk]:
    stream = context.br().stream_pool.get_stream()
    chunk = PackedDataChunk.from_packed_data(
        generate_packed_data(10, offset, stream, context.br()), br=context.br()
    )
    return Message(0, chunk)


def assert_device_spills_owned_by(batch: MemoryEventBatch, owner: object) -> None:
    assert batch.dropped_spill_event_count == 0
    assert batch.spill_events
    for event in batch.spill_events:
        assert event.owner == owner
        assert event.source_type == MemoryType.DEVICE
        assert event.bytes > 0


def test_spillable_messages_insert_records_owner(context: Context) -> None:
    br = context.br()
    owner = ReservationContextCreator().create()
    messages = SpillableMessages(br)
    mid = messages.insert(make_message(context, 7), reservation_context=owner)
    unattributed = messages.insert(make_message(context, 9))

    br.start_memory_event_recording()
    assert messages.spill(mid=mid, br=br) > 0
    assert messages.spill(mid=unattributed, br=br) > 0
    batch = br.stop_memory_event_recording()

    owned, default = batch.spill_events
    assert owned.owner == owner
    assert owned.reason == SpillReason.UNKNOWN
    assert not default.owner.is_attributed


@pytest.mark.parametrize("direct", [False, True])
def test_spill_function_forwards_recorder(
    device_mr: rmm.mr.CudaMemoryResource,
    *,
    direct: bool,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    requester = ReservationContextCreator().create()
    holder = ReservationContextCreator().create()
    messages = SpillableMessages(br)
    stream = br.stream_pool.get_stream()
    chunk = PackedDataChunk.from_packed_data(
        generate_packed_data(10, 0, stream, br), br=br
    )
    mid = messages.insert(Message(0, chunk), reservation_context=holder)

    def spill(amount: int, recorder: SpillRecorder) -> int:
        return messages.spill(mid=mid, br=br, recorder=recorder)

    br.set_memory_limit(MemoryType.DEVICE, 0)
    fid = br.spill_manager.add_spill_function(spill, 0)
    br.start_memory_event_recording()
    try:
        if direct:
            br.spill_manager.spill(
                1,
                cause=SpillCause(
                    reason=SpillReason.DEVICE_RESERVATION, trigger=requester
                ),
            )
        else:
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


@pytest.mark.parametrize("callback_raises", [False, True])
def test_spill_function_recorder_expires(
    device_mr: rmm.mr.CudaMemoryResource,
    *,
    callback_raises: bool,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    messages = SpillableMessages(br)
    stream = br.stream_pool.get_stream()
    chunk = PackedDataChunk.from_packed_data(
        generate_packed_data(10, 0, stream, br), br=br
    )
    mid = messages.insert(Message(0, chunk))
    kept: list[SpillRecorder] = []

    def spill(amount: int, recorder: SpillRecorder) -> int:
        kept.append(recorder)
        if callback_raises:
            raise RuntimeError("spill callback failed")
        return 0

    fid = br.spill_manager.add_spill_function(spill, 0)
    try:
        if callback_raises:
            with pytest.raises(RuntimeError, match="spill callback failed"):
                br.spill_manager.spill(1)
        else:
            br.spill_manager.spill(1)
    finally:
        br.spill_manager.remove_spill_function(fid)
    with pytest.raises(ValueError, match="SpillRecorder used after"):
        messages.spill(mid=mid, br=br, recorder=kept[0])

    partitions = [generate_packed_data(10, 0, stream, br)]
    with pytest.raises(ValueError, match="SpillRecorder used after"):
        spill_partitions(partitions, br=br, recorder=kept[0])
    # Validation failed before moving the inputs out of their Python wrappers.
    assert len(spill_partitions(partitions, br=br)) == 1


def test_spill_function_forwards_recorder_to_partitions(
    device_mr: rmm.mr.CudaMemoryResource,
) -> None:
    br = BufferResource(device_mr, periodic_spill_check=None)
    requester = ReservationContextCreator().create()
    holder = ReservationContextCreator().create()
    partitions = [generate_packed_data(10, 0, br.stream_pool.get_stream(), br)]

    def spill(amount: int, recorder: SpillRecorder) -> int:
        spilled = spill_partitions(
            partitions, br=br, reservation_context=holder, recorder=recorder
        )
        assert len(spilled) == 1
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
    (event,) = br.stop_memory_event_recording().spill_events
    assert event.reason == SpillReason.DEVICE_RESERVATION
    assert event.trigger == requester
    assert event.owner == holder


def test_fanout_records_owner_on_outputs(context: Context) -> None:
    br = context.br()
    owner = ReservationContextCreator().create()
    ch_in: Channel[PackedDataChunk] = context.create_channel()
    ch1: Channel[PackedDataChunk] = context.create_channel()
    ch2: Channel[PackedDataChunk] = context.create_channel()

    @define_actor()
    async def spill_then_pull(
        context: Context,
        first: Channel[PackedDataChunk],
        second: Channel[PackedDataChunk],
    ) -> None:
        async def wait_for_outputs() -> None:
            messages = context.spillable_messages()
            while len(messages.get_content_descriptions()) < 2:
                await asyncio.sleep(0.001)

        await asyncio.wait_for(wait_for_outputs(), timeout=5)
        assert br.spill_manager.spill(1 << 30) > 0
        for ch in (first, second):
            assert await ch.recv(context) is not None
            assert await ch.recv(context) is None

    br.start_memory_event_recording()
    run_actor_network(
        context,
        actors=[
            push_to_channel(context, ch_in, [make_message(context, 0)]),
            fanout(
                context,
                ch_in,
                [ch1, ch2],
                FanoutPolicy.BOUNDED,
                reservation_context=owner,
            ),
            spill_then_pull(context, ch1, ch2),
        ],
    )
    batch = br.stop_memory_event_recording()

    assert len(batch.spill_events) == 2
    assert_device_spills_owned_by(batch, owner)


def test_channel_send_records_owner(context: Context) -> None:
    br = context.br()
    sender = ReservationContextCreator().create()

    async def send_spill_receive() -> None:
        ch: Channel[PackedDataChunk] = context.create_channel()
        assert await ch.send(context, make_message(context, 3), sender)
        assert br.spill_manager.spill(1 << 30) > 0
        assert await ch.recv(context) is not None
        await ch.drain(context)

    br.start_memory_event_recording()
    asyncio.run(send_spill_receive())
    batch = br.stop_memory_event_recording()

    assert_device_spills_owned_by(batch, sender)


def test_sparse_alltoall_records_owner(context: Context, comm: Communicator) -> None:
    if comm.nranks < 2:
        pytest.skip("Need at least two ranks")
    br = context.br()
    owner = ReservationContextCreator().create()
    peer = (comm.rank + 1) % comm.nranks
    source = (comm.rank - 1) % comm.nranks
    br.start_memory_event_recording()
    exchange = SparseAlltoall(
        context, comm, 0, [source], [peer], reservation_context=owner
    )
    stream = br.stream_pool.get_stream()
    exchange.insert(peer, generate_packed_data(10, comm.rank, stream, br))
    asyncio.run(exchange.insert_finished(context))
    assert br.spill_manager.spill(1 << 30) > 0
    assert len(exchange.extract(source)) == 1
    batch = br.stop_memory_event_recording()

    assert_device_spills_owned_by(batch, owner)
