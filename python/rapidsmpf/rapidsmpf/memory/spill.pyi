# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Iterable

from rapidsmpf.memory.buffer_resource import BufferResource, SpillRecorder
from rapidsmpf.memory.packed_data import PackedData
from rapidsmpf.memory.reservation_events import ReservationContext

def spill_partitions(
    partitions: Iterable[PackedData],
    br: BufferResource,
    *,
    reservation_context: ReservationContext | None = None,
    recorder: SpillRecorder | None = None,
) -> list[PackedData]: ...
def unspill_partitions(
    partitions: Iterable[PackedData],
    br: BufferResource,
    allow_overbooking: bool,
    reservation_context: ReservationContext | None = None,
) -> list[PackedData]: ...
