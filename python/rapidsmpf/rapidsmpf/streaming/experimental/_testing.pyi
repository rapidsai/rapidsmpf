# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from rapidsmpf.streaming.core.actor import CppActor
from rapidsmpf.streaming.experimental.actor_graph import ActorIO

def _native_actor(
    io: ActorIO, *, fail: bool = False, wait: bool = False
) -> CppActor: ...
