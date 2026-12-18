# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable, Coroutine, Iterable
from enum import IntEnum
from typing import Any

from rapidsmpf.streaming.core.actor import CppActor
from rapidsmpf.streaming.core.channel import Channel
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.core.message import Message

class MetadataMode(IntEnum):
    NO_MESSAGES = ...
    MESSAGE_BEFORE = ...

class MetadataSupport(IntEnum):
    BOTH = ...
    NO_MESSAGES = ...
    MESSAGE_BEFORE = ...

class InputProgress(IntEnum):
    UNSPECIFIED = ...
    CHUNKWISE = ...
    DRAIN_FIRST = ...

def supports_metadata(support: MetadataSupport, mode: MetadataMode) -> bool: ...

class ActorIO:
    context: Context
    inputs: tuple[Channel, ...]
    outputs: tuple[Channel, ...]
    @property
    def output(self) -> Channel | None: ...
    collective_ids: tuple[int, ...]
    metadata_mode: MetadataMode
    def __init__(
        self,
        context: Context,
        inputs: Iterable[Channel],
        outputs: Iterable[Channel],
        collective_ids: Iterable[int] = (),
        metadata_mode: MetadataMode = ...,
    ) -> None: ...
    async def receive(self, port: int = 0) -> Message | None: ...
    async def send(self, message: Message) -> bool: ...

class ActorSpec:
    inputs: int
    outputs: int
    collective_id_count: int
    metadata: MetadataSupport
    progress: InputProgress
    execute: Callable[[ActorIO], Coroutine[Any, Any, None] | CppActor]
    def __init__(
        self,
        execute: Callable,
        *,
        inputs: int,
        outputs: int = 1,
        collective_id_count: int = 0,
        metadata: MetadataSupport = ...,
        progress: InputProgress = ...,
    ) -> None: ...
    def bind(self, io: ActorIO) -> Coroutine[Any, Any, None] | CppActor: ...

class DataReference: ...

class ActorGraph:
    def instantiate(self, context: Context) -> list: ...
    def run(self, context: Context) -> None: ...

class ActorGraphBuilder:
    def __init__(
        self,
        *,
        metadata_mode: MetadataMode = ...,
        fanout_factory: Callable | None = None,
    ) -> None: ...
    def add(
        self,
        factory: ActorSpec | Callable,
        input: DataReference | tuple[DataReference, ...] | None = None,
        *,
        output: bool | None = None,
        collective_id_count: int = 0,
    ) -> DataReference | None: ...
    def build(self, *, collective_ids: Iterable[int] = ()) -> ActorGraph: ...
