# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
import weakref
from typing import TYPE_CHECKING

import pytest

import rmm.mr

from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.memory.buffer_resource import BufferResource
from rapidsmpf.streaming.chunks.arbitrary import ArbitraryChunk
from rapidsmpf.streaming.core.actor import define_actor, run_actor_network
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.core.message import Message

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel


def make_messages(start: int, count: int) -> list[Message[ArbitraryChunk[int]]]:
    return [
        Message(start + offset, ArbitraryChunk(start + offset))
        for offset in range(count)
    ]


@define_actor()
async def send_data(
    ctx: Context,
    ch_out: Channel[ArbitraryChunk[int]],
    start: int,
    count: int,
) -> None:
    for msg in make_messages(start, count):
        await ch_out.send(ctx, msg)
    await ch_out.drain(ctx)


@define_actor()
async def send_metadata_then_data(
    ctx: Context,
    ch_out: Channel[ArbitraryChunk[int]],
    metadata_values: list[int],
    data_start: int,
    data_count: int,
) -> None:
    for seq, value in enumerate(metadata_values):
        await ch_out.send_metadata(ctx, Message(seq, ArbitraryChunk(value)))
    await ch_out.drain_metadata(ctx)
    for msg in make_messages(data_start, data_count):
        await ch_out.send(ctx, msg)
    await ch_out.drain(ctx)


@define_actor()
async def send_data_only_with_metadata_shutdown(
    ctx: Context,
    ch_out: Channel[ArbitraryChunk[int]],
    data_start: int,
    data_count: int,
) -> None:
    await ch_out.shutdown_metadata(ctx)
    for msg in make_messages(data_start, data_count):
        await ch_out.send(ctx, msg)
    await ch_out.drain(ctx)


@define_actor()
async def send_metadata_only(
    ctx: Context, ch_out: Channel[ArbitraryChunk[int]], metadata_values: list[int]
) -> None:
    for seq, value in enumerate(metadata_values):
        await ch_out.send_metadata(ctx, Message(seq, ArbitraryChunk(value)))
    await ch_out.drain(ctx)


@define_actor()
async def consume_metadata_then_data(
    ctx: Context,
    ch_in: Channel[ArbitraryChunk[int]],
    metadata_out: list[int],
    data_out: list[int],
) -> None:
    while (msg := await ch_in.recv_metadata(ctx)) is not None:
        metadata_out.append(ArbitraryChunk.from_message(msg).release())

    while (msg := await ch_in.recv(ctx)) is not None:
        data_out.append(ArbitraryChunk.from_message(msg).release())


def test_data_roundtrip_without_metadata(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    outputs: list[int] = []
    actors: list[Awaitable[None]] = [
        send_data(context, ch, 0, 3),
    ]

    @define_actor()
    async def consume_only_data(
        ctx: Context, ch_in: Channel[ArbitraryChunk[int]]
    ) -> None:
        while (msg := await ch_in.recv(ctx)) is not None:
            outputs.append(ArbitraryChunk.from_message(msg).release())

    actors.append(consume_only_data(context, ch))
    run_actor_network(context, actors=actors)

    metrics = ch.metrics()
    assert outputs == [0, 1, 2]
    assert metrics.message_count == len(outputs)
    assert metrics.spillable_count == 0
    for v in metrics.recv_bytes.values():
        assert v == 0
    for v in metrics.send_bytes.values():
        assert v == 0


def test_metadata_then_data_roundtrip(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    metadata_out: list[int] = []
    data_out: list[int] = []

    actors: list[Awaitable[None]] = [
        send_metadata_then_data(context, ch, [10, 20], 0, 2),
        consume_metadata_then_data(context, ch, metadata_out, data_out),
    ]
    run_actor_network(context, actors=actors)

    assert metadata_out == [10, 20]
    assert data_out == [0, 1]


def test_data_only_with_metadata_shutdown(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    metadata_out: list[int] = []
    data_out: list[int] = []
    actors: list[Awaitable[None]] = [
        send_data_only_with_metadata_shutdown(context, ch, 5, 2),
        consume_metadata_then_data(context, ch, metadata_out, data_out),
    ]
    run_actor_network(context, actors=actors)

    assert metadata_out == []
    assert data_out == [5, 6]


def test_metadata_only_with_data_shutdown(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    metadata_out: list[int] = []
    data_out: list[int] = []
    actors: list[Awaitable[None]] = [
        send_metadata_only(context, ch, [30, 31]),
        consume_metadata_then_data(context, ch, metadata_out, data_out),
    ]
    run_actor_network(context, actors=actors)

    assert metadata_out == [30, 31]
    assert data_out == []


def test_producer_raises_after_metadata(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    metadata_out: list[int] = []
    data_out: list[int] = []

    @define_actor()
    async def throwing_producer(
        ctx: Context, ch_out: Channel[ArbitraryChunk[int]]
    ) -> None:
        await ch_out.send_metadata(ctx, Message(0, ArbitraryChunk(99)))
        raise RuntimeError("producer failed")

    actors: list[Awaitable[None]] = [
        throwing_producer(context, ch),
        consume_metadata_then_data(context, ch, metadata_out, data_out),
    ]
    with pytest.RaisesGroup(pytest.RaisesExc(RuntimeError, match="producer failed")):
        run_actor_network(context, actors=actors)


def test_consumer_raises_with_metadata(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()

    @define_actor()
    async def throwing_consumer(
        ctx: Context, ch_in: Channel[ArbitraryChunk[int]]
    ) -> None:
        raise RuntimeError("consumer failed")

    actors: list[Awaitable[None]] = [
        send_metadata_then_data(context, ch, [1], 0, 1),
        throwing_consumer(context, ch),
    ]
    with pytest.RaisesGroup(pytest.RaisesExc(RuntimeError, match="consumer failed")):
        run_actor_network(context, actors=actors)


def test_send_returns_false_after_shutdown(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    results: list[bool] = []

    @define_actor()
    async def send_shutdown_send(
        ctx: Context, ch_out: Channel[ArbitraryChunk[int]]
    ) -> None:
        results.append(await ch_out.send(ctx, Message(0, ArbitraryChunk(0))))
        await ch_out.shutdown(ctx)
        results.append(await ch_out.send(ctx, Message(1, ArbitraryChunk(1))))

    run_actor_network(context, actors=[send_shutdown_send(context, ch)])
    assert results == [True, False]


def test_send_metadata_returns_false_after_shutdown(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    results: list[bool] = []

    @define_actor()
    async def send_shutdown_send(
        ctx: Context, ch_out: Channel[ArbitraryChunk[int]]
    ) -> None:
        results.append(await ch_out.send_metadata(ctx, Message(0, ArbitraryChunk(0))))
        await ch_out.shutdown_metadata(ctx)
        results.append(await ch_out.send_metadata(ctx, Message(1, ArbitraryChunk(1))))
        await ch_out.shutdown(ctx)

    run_actor_network(context, actors=[send_shutdown_send(context, ch)])
    assert results == [True, False]


async def wait_for_message_count(ch: Channel[ArbitraryChunk[int]], count: int) -> None:
    # `message_count` is incremented when `send` is entered, before the message is
    # put into the channel.
    while ch.metrics().message_count < count:
        await asyncio.sleep(0)


def test_pending_send_returns_false_after_shutdown(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    results: list[bool] = []

    @define_actor()
    async def send_twice_then_shutdown(
        ctx: Context, ch_out: Channel[ArbitraryChunk[int]]
    ) -> None:
        # The channel holds one message, so the second send waits.
        results.append(await ch_out.send(ctx, Message(0, ArbitraryChunk(0))))
        pending = asyncio.create_task(ch_out.send(ctx, Message(1, ArbitraryChunk(1))))
        await wait_for_message_count(ch_out, 2)
        await ch_out.shutdown(ctx)
        results.append(await pending)

    run_actor_network(context, actors=[send_twice_then_shutdown(context, ch)])
    assert results == [True, False]


def test_pending_send_returns_false_after_drain(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    results: list[bool] = []
    received: list[int] = []

    @define_actor()
    async def send_twice_then_drain(
        ctx: Context, ch_inout: Channel[ArbitraryChunk[int]]
    ) -> None:
        # The channel holds one message, so the second send waits.
        results.append(await ch_inout.send(ctx, Message(0, ArbitraryChunk(0))))
        pending = asyncio.create_task(ch_inout.send(ctx, Message(1, ArbitraryChunk(1))))
        await wait_for_message_count(ch_inout, 2)
        drain = asyncio.create_task(ch_inout.drain(ctx))
        # Receive only after the pending send has returned, otherwise it could put
        # its message into the freed slot.
        results.append(await pending)
        while (msg := await ch_inout.recv(ctx)) is not None:
            received.append(ArbitraryChunk.from_message(msg).release())
        await drain

    run_actor_network(context, actors=[send_twice_then_drain(context, ch)])
    assert results == [True, False]
    assert received == [0]


def test_send_metadata_returns_false_after_drain_metadata(context: Context) -> None:
    ch: Channel[ArbitraryChunk[int]] = context.create_channel()
    results: list[bool] = []

    @define_actor()
    async def drain_then_send_metadata(
        ctx: Context, ch_out: Channel[ArbitraryChunk[int]]
    ) -> None:
        await ch_out.drain_metadata(ctx)
        results.append(await ch_out.send_metadata(ctx, Message(0, ArbitraryChunk(0))))
        await ch_out.shutdown(ctx)

    run_actor_network(context, actors=[drain_then_send_metadata(context, ch)])
    assert results == [False]


class Payload:
    pass


def test_channel_outlives_context_shutdown(comm: Communicator) -> None:
    # Not using the `context` fixture: the channel has to outlive the context.
    br = BufferResource(rmm.mr.CudaMemoryResource())
    payload = Payload()
    payload_ref = weakref.ref(payload)

    @define_actor()
    async def send_one_then_shutdown(
        ctx: Context, ch_out: Channel[ArbitraryChunk[Payload]], obj: Payload
    ) -> None:
        # Nobody receives, so the message stays in the channel after shutdown.
        await ch_out.send(ctx, Message(0, ArbitraryChunk(obj)))
        await ch_out.shutdown(ctx)

    with Context(comm.logger, br, Options(get_environment_variables())) as ctx:
        ch: Channel[ArbitraryChunk[Payload]] = ctx.create_channel()
        run_actor_network(ctx, actors=[send_one_then_shutdown(ctx, ch, payload)])

    # Context shutdown frees the payload, even though `ch` is still alive.
    del payload
    gc.collect()
    assert payload_ref() is None

    # Destroying the channel afterwards must not abort the process.
    del ch
    gc.collect()
