# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc
from typing import TYPE_CHECKING

import pytest

import rmm.mr

from rapidsmpf.config import Options
from rapidsmpf.memory.buffer_resource import BufferResource
from rapidsmpf.streaming.core.context import Context

if TYPE_CHECKING:
    from rapidsmpf.communicator.communicator import Communicator


def test_construction_failure(comm: Communicator) -> None:
    br = BufferResource(rmm.mr.CudaMemoryResource())
    options = Options({"memory_reserve_timeout": "invalid"})
    with pytest.raises(ValueError, match="parse_duration"):
        Context(comm.logger, br, options)
    gc.collect()
    # A spill function left by the failed construction would access the destroyed
    # `Context` here. Without ASAN this is not guaranteed to fail.
    br.spill_manager.spill(1)
