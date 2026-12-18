# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Payload-independent graphs using the existing PackedData test payload."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import TYPE_CHECKING, cast

import pytest

from rapidsmpf.streaming.core.actor import run_actor_network
from rapidsmpf.streaming.experimental.actor_graph import (
    ActorGraphBuilder,
    ActorIO,
    ActorSpec,
    InputProgress,
    MetadataMode,
    supports_metadata,
)
from rapidsmpf.testing import (
    packed_data_message as _message,
    validate_packed_data_message as _validate,
)

if TYPE_CHECKING:
    from typing import Any, NoReturn

    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context
    from rapidsmpf.streaming.core.fanout import FanoutPolicy


@pytest.mark.parametrize("mode", list(MetadataMode))
def test_standalone_spec_and_metadata(context: Context, mode: MetadataMode) -> None:
    seen: list[int] = []

    async def source(io: ActorIO) -> None:
        output = io.output
        assert output is not None
        if io.metadata_mode == MetadataMode.MESSAGE_BEFORE:
            assert await output.send_metadata(io.context, _message(context, 17))
            await output.drain_metadata(io.context)
        assert await io.send(_message(context, 3))

    async def sink(io: ActorIO) -> None:
        if io.metadata_mode == MetadataMode.MESSAGE_BEFORE:
            metadata = await io.inputs[0].recv_metadata(context)
            assert metadata is not None
            _validate(context, metadata, 17)
            assert await io.inputs[0].recv_metadata(context) is None
        message = await io.receive()
        assert message is not None
        _validate(context, message, 3)
        assert await io.receive() is None
        seen.append(3)

    source_spec = ActorSpec(
        source,
        inputs=0,
        metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
    )
    sink_spec = ActorSpec(
        sink,
        inputs=1,
        outputs=0,
        metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
    )
    builder = ActorGraphBuilder(metadata_mode=mode)
    builder.add(sink_spec, builder.add(source_spec))
    builder.build().run(context)
    assert seen == [3]

    channel: Channel = context.create_channel()
    run_actor_network(
        context,
        actors=[
            source_spec.bind(ActorIO(context, (), (channel,), metadata_mode=mode)),
            sink_spec.bind(ActorIO(context, (channel,), (), metadata_mode=mode)),
        ],
    )
    assert seen == [3, 3]
    with pytest.raises(AttributeError, match="immutable"):
        source_spec.inputs = 2

    # Binding needs explicit channels, but does not require a builder.
    with pytest.raises(ValueError, match="Channels do not match"):
        source_spec.bind(ActorIO(context, (), (), metadata_mode=mode))


def test_shared_input_sequential_ports(context: Context) -> None:
    received: list[tuple[int, int]] = []

    async def source(io: ActorIO) -> None:
        for sequence in range(4):
            assert await io.send(_message(context, sequence))

    async def sequential_sink(io: ActorIO) -> None:
        async with asyncio.timeout(15):
            for port in range(2):
                for sequence in range(4):
                    message = await io.receive(port)
                    assert message is not None
                    _validate(context, message, sequence)
                    received.append((port, sequence))
                assert await io.receive(port) is None

    builder = ActorGraphBuilder()
    rows = builder.add(ActorSpec(source, inputs=0))
    assert rows is not None
    builder.add(ActorSpec(sequential_sink, inputs=2, outputs=0), (rows, rows))
    builder.build().run(context)
    assert received == [(port, sequence) for port in range(2) for sequence in range(4)]


def test_builder_rejects_cross_graph_inputs_and_reuse(context: Context) -> None:
    async def source(io: ActorIO) -> None:
        pass

    async def sink(io: ActorIO) -> None:
        assert await io.receive() is None

    builder = ActorGraphBuilder()
    rows = builder.add(ActorSpec(source, inputs=0))
    assert rows is not None
    with pytest.raises(Exception, match="different builder"):
        ActorGraphBuilder().add(ActorSpec(sink, inputs=1, outputs=0), rows)
    builder.add(ActorSpec(sink, inputs=1, outputs=0), rows)
    graph = builder.build()
    graph.run(context)
    with pytest.raises(ValueError, match="already been instantiated"):
        graph.instantiate(context)


def test_metadata_shared_outputs_need_forwarder(context: Context) -> None:
    async def actor(io: ActorIO) -> None:
        pass

    builder = ActorGraphBuilder(metadata_mode=MetadataMode.MESSAGE_BEFORE)
    source = builder.add(
        ActorSpec(
            actor,
            inputs=0,
            metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
        )
    )
    sink = ActorSpec(
        actor,
        inputs=1,
        outputs=0,
        metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
    )
    builder.add(sink, source)
    builder.add(sink, source)
    with pytest.raises(ValueError, match="metadata-aware fanout_factory"):
        builder.build().instantiate(context)


def test_spec_validates_progress() -> None:
    builder = ActorGraphBuilder()
    rows = builder.add(ActorSpec(lambda io: None, inputs=0))
    assert rows is not None
    with pytest.raises(ValueError, match="exactly one input"):
        builder.add(
            ActorSpec(lambda io: None, inputs=2, progress=InputProgress.DRAIN_FIRST),
            (rows, rows),
        )


def test_injected_metadata_fanout_empty_stream(context: Context) -> None:
    seen: list[int] = []

    async def source(io: ActorIO) -> None:
        output = io.output
        assert output is not None
        assert await output.send_metadata(context, _message(context, 11))
        await output.drain_metadata(context)

    async def sink(io: ActorIO) -> None:
        metadata = await io.inputs[0].recv_metadata(context)
        assert metadata is not None
        _validate(context, metadata, 11)
        assert await io.inputs[0].recv_metadata(context) is None
        assert await io.receive() is None
        seen.append(11)

    producer_actor_index: int

    async def forward(
        io: ActorIO,
        policy: FanoutPolicy,
        producer_index: int,
    ) -> None:
        assert io.metadata_mode == MetadataMode.MESSAGE_BEFORE
        assert producer_index == producer_actor_index
        context, input, outputs = io.context, io.inputs[0], io.outputs
        metadata = await input.recv_metadata(context)
        assert metadata is not None
        _validate(context, metadata, 11)
        # This fixture knows how to recreate its opaque metadata payload.
        for output in outputs:
            assert await output.send_metadata(context, _message(context, 11))
        for output in outputs:
            await output.drain_metadata(context)
        assert await input.recv(context) is None

    builder = ActorGraphBuilder(
        metadata_mode=MetadataMode.MESSAGE_BEFORE,
        fanout_factory=forward,
    )
    rows = builder.add(
        ActorSpec(
            source,
            inputs=0,
            metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
        )
    )
    assert rows is not None
    producer_actor_index = rows.actor_index
    for _ in range(2):
        builder.add(
            ActorSpec(
                sink,
                inputs=1,
                outputs=0,
                metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE},
            ),
            rows,
        )
    builder.build().run(context)
    assert seen == [11, 11]


def test_multiple_outputs_bind_without_builder(context: Context) -> None:
    received: list[int] = []

    async def source(io: ActorIO) -> None:
        with pytest.raises(ValueError, match="multiple outputs"):
            _ = io.output
        for sequence, output in enumerate(io.outputs):
            assert await output.send(context, _message(context, sequence))

    async def sink(io: ActorIO) -> None:
        message = await io.receive()
        assert message is not None
        sequence = message.sequence_number
        _validate(context, message, sequence)
        received.append(sequence)
        assert await io.receive() is None

    source_spec = ActorSpec(source, inputs=0, outputs=2)
    builder = ActorGraphBuilder()
    with pytest.raises(ValueError, match="at most one output"):
        builder.add(source_spec)
    channels: tuple[Channel, ...] = tuple(context.create_channel() for _ in range(2))
    sink_spec = ActorSpec(sink, inputs=1, outputs=0)
    with pytest.raises(ValueError, match="Channels do not match"):
        source_spec.bind(ActorIO(context, (), channels[:1]))
    run_actor_network(
        context,
        actors=[
            source_spec.bind(ActorIO(context, (), channels)),
            *(sink_spec.bind(ActorIO(context, (channel,), ())) for channel in channels),
        ],
    )
    assert sorted(received) == [0, 1]


@pytest.mark.parametrize("outputs", [-1, 1.5])
def test_spec_rejects_invalid_output_count(outputs: int | float) -> None:
    with pytest.raises(ValueError, match="output count"):
        ActorSpec(lambda io: None, inputs=0, outputs=outputs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "modes, accepted",
    [
        (set(), False),
        ({MetadataMode.NO_MESSAGES}, True),
        ({MetadataMode.MESSAGE_BEFORE}, False),
    ],
)
def test_metadata_support_is_explicit(
    modes: set[MetadataMode], *, accepted: bool
) -> None:
    spec = ActorSpec(lambda io: None, inputs=0, metadata=modes)
    assert spec.metadata == frozenset(modes)
    modes.clear()
    assert supports_metadata(spec.metadata, MetadataMode.NO_MESSAGES) == accepted
    builder = ActorGraphBuilder()
    if accepted:
        assert builder.add(spec) is not None
    else:
        with pytest.raises(ValueError, match="metadata policy"):
            builder.add(spec)


def test_builder_requires_explicit_spec() -> None:
    builder = ActorGraphBuilder()
    with pytest.raises(TypeError, match="ActorSpec"):
        builder.add(lambda io: None)  # type: ignore[arg-type]


def test_native_actor_completion(context: Context) -> None:
    from rapidsmpf.streaming.experimental._testing import _native_actor

    source = ActorSpec(_native_actor, inputs=0)
    sink = ActorSpec(_native_actor, inputs=1, outputs=0)
    builder = ActorGraphBuilder()
    builder.add(sink, builder.add(source))
    builder.build().run(context)

    channel: Channel = context.create_channel()
    run_actor_network(
        context,
        actors=[
            source.bind(ActorIO(context, (), (channel,))),
            sink.bind(ActorIO(context, (channel,), ())),
        ],
    )


@pytest.mark.parametrize("python_failure", [False, True])
def test_native_waiter_released_on_graph_failure(
    context: Context,
    *,
    python_failure: bool,
) -> None:
    from functools import partial

    from rapidsmpf.streaming.experimental._testing import _native_actor

    async def fail(io: ActorIO) -> None:
        raise RuntimeError("Python test actor failed")

    builder = ActorGraphBuilder()
    builder.add(
        ActorSpec(_native_actor, inputs=1, outputs=0),
        builder.add(ActorSpec(partial(_native_actor, wait=True), inputs=0)),
    )
    failing = fail if python_failure else partial(_native_actor, fail=True)
    builder.add(ActorSpec(failing, inputs=0, outputs=0))
    if python_failure:
        with pytest.raises(ExceptionGroup) as errors:
            builder.build().run(context)
        assert "Python test actor failed" in str(errors.value.exceptions[0])
    else:
        with pytest.raises(RuntimeError, match="Native test actor failed"):
            builder.build().run(context)


def test_successful_component_does_not_close_other_channels(context: Context) -> None:
    seen: list[int] = []

    async def empty(io: ActorIO) -> None:
        pass

    async def source(io: ActorIO) -> None:
        await asyncio.sleep(0)
        for i in range(5):
            assert await io.send(_message(context, i))

    async def sink(io: ActorIO) -> None:
        while (message := await io.receive()) is not None:
            _validate(context, message, len(seen))
            seen.append(len(seen))

    builder = ActorGraphBuilder()
    builder.add(ActorSpec(empty, inputs=0, outputs=0))
    builder.add(
        ActorSpec(sink, inputs=1, outputs=0), builder.add(ActorSpec(source, inputs=0))
    )
    builder.build().run(context)
    assert seen == list(range(5))


def test_factory_setup_failure_closes_channels(context: Context) -> None:
    import inspect

    created: list[Coroutine[Any, Any, None]] = []
    captured: list[Channel] = []
    executed: list[bool] = []

    def source(io: ActorIO) -> Coroutine[Any, Any, None]:
        output = io.output
        assert output is not None
        captured.append(output)

        async def execute() -> None:
            executed.append(True)

        actor = execute()
        created.append(actor)
        return actor

    def fail(io: ActorIO) -> NoReturn:
        raise RuntimeError("Factory setup failed")

    builder = ActorGraphBuilder()
    builder.add(
        ActorSpec(fail, inputs=1, outputs=0), builder.add(ActorSpec(source, inputs=0))
    )
    with pytest.raises(RuntimeError, match="Factory setup failed"):
        builder.build().instantiate(context)
    assert not executed
    assert inspect.getcoroutinestate(created[0]) == inspect.CORO_CLOSED

    async def verify(io: ActorIO) -> None:
        async with asyncio.timeout(5):
            assert await captured[0].recv(context) is None

    verifier = ActorSpec(verify, inputs=0, outputs=0)
    run_actor_network(context, actors=[verifier.bind(ActorIO(context, (), ()))])
    # A new graph can still run on the caller's context.
    fresh = ActorGraphBuilder()
    fresh.add(verifier)
    fresh.build().run(context)


@pytest.mark.parametrize("before_start", [False, True])
def test_cancelled_binding_closes_unstarted_coroutine(
    context: Context,
    *,
    before_start: bool,
) -> None:
    import inspect

    async def exercise() -> None:
        entered_metadata = asyncio.Event()
        ran = False

        class PausingChannel:
            async def shutdown_metadata(self, context: Context) -> None:
                entered_metadata.set()
                await asyncio.Event().wait()

            async def shutdown(self, context: Context) -> None:
                pass

        async def execute() -> None:
            nonlocal ran
            ran = True

        actor = execute()
        spec = ActorSpec(lambda io: actor, inputs=1, outputs=0)
        bound = spec.bind(ActorIO(context, (cast("Channel", PausingChannel()),), ()))
        assert isinstance(bound, Coroutine)
        try:
            task = asyncio.create_task(bound)
            if not before_start:
                await entered_metadata.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not ran
            assert inspect.getcoroutinestate(actor) == inspect.CORO_CLOSED
        finally:
            actor.close()

    asyncio.run(exercise())
