# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import SpillCause, SpillRecorder

class SpillManager:
    def add_spill_function(
        self, func: Callable[[int, SpillRecorder], int], priority: int
    ) -> int: ...
    def remove_spill_function(self, function_id: int) -> None: ...
    def spill(
        self,
        amount: int,
        mem_type: MemoryType | None = None,
        *,
        cause: SpillCause | None = None,
    ) -> int: ...
    def spill_to_make_headroom(
        self,
        headroom: int = 0,
        mem_type: MemoryType | None = None,
        *,
        cause: SpillCause | None = None,
    ) -> tuple[int, int]: ...
    def spilling_now(self, mem_type: MemoryType) -> bool: ...
    def spill_generation(self, mem_type: MemoryType) -> int: ...
