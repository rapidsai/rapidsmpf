# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from rapidsmpf.memory.buffer_resource import BufferResource, SpillRecorder
from rapidsmpf.memory.content_description import ContentDescription
from rapidsmpf.memory.reservation_events import ReservationContext
from rapidsmpf.streaming.core.message import Message, PayloadT

class SpillableMessages:
    def __init__(
        self,
        br: BufferResource,
        *,
        reservation_context: ReservationContext | None = None,
    ) -> None: ...
    def insert(
        self,
        message: Message[PayloadT],
        *,
        reservation_context: ReservationContext | None = None,
    ) -> int: ...
    def extract(self, *, mid: int) -> Message[PayloadT]: ...
    def spill(
        self,
        *,
        mid: int,
        br: BufferResource,
        recorder: SpillRecorder | None = None,
    ) -> int: ...
    def get_content_descriptions(self) -> dict[int, ContentDescription]: ...
