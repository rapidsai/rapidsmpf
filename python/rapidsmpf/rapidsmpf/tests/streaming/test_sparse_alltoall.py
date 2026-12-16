# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.streaming.coll.sparse_alltoall import SparseAlltoall
from rapidsmpf.testing import generate_packed_data, validate_packed_data

if TYPE_CHECKING:
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.packed_data import PackedData
    from rapidsmpf.streaming.core.context import Context


def make_packed_data(context: Context, value: int) -> PackedData:
    stream = context.br().stream_pool.get_stream()
    return generate_packed_data(1, value, stream, context.br())


def test_sparse_alltoall_non_participating_ranks(
    context: Context,
    comm: Communicator,
) -> None:
    if comm.nranks < 2:
        pytest.skip("Need at least two ranks")
    if comm.rank == 0:
        srcs = []
        dsts = [1]
    elif comm.rank == 1:
        srcs = [0]
        dsts = []
    else:
        srcs = []
        dsts = []

    exchange = SparseAlltoall(
        context,
        comm,
        0,
        srcs,
        dsts,
    )

    if comm.rank == 0:
        exchange.insert(1, make_packed_data(context, 11))
        exchange.insert(1, make_packed_data(context, 29))

    asyncio.run(exchange.insert_finished(context))

    if comm.rank == 1:
        results = exchange.extract(0)
        assert len(results) == 2
        validate_packed_data(results[0], 1, 11)
        validate_packed_data(results[1], 1, 29)


@pytest.mark.parametrize("include_remote", [False, True])
@pytest.mark.parametrize("n_inserts", [0, 3])
@pytest.mark.parametrize("extract", [False, True])
def test_self_sends(
    context: Context,
    comm: Communicator,
    *,
    include_remote: bool,
    n_inserts: int,
    extract: bool,
) -> None:
    peers = [comm.rank]
    if include_remote:
        peers.extend(rank for rank in range(comm.nranks) if rank != comm.rank)
    br = context.br()
    available = br.memory_available(MemoryType.DEVICE)

    async def run() -> None:
        async def wait_for_release() -> None:
            while br.memory_available(MemoryType.DEVICE) != available:
                await asyncio.sleep(0.001)

        # Reuse the operation id after closing, including with unextracted data.
        for _ in range(2):
            async with SparseAlltoall(context, comm, 0, peers, peers) as exchange:
                for dst in peers:
                    for ordinal in range(n_inserts):
                        exchange.insert(
                            dst, make_packed_data(context, comm.rank * 100 + ordinal)
                        )
                await exchange.insert_finished()
                if extract:
                    for src in peers:
                        results = exchange.extract(src)
                        assert len(results) == n_inserts
                        for ordinal, result in enumerate(results):
                            validate_packed_data(result, 1, src * 100 + ordinal)
                        if results:
                            del result
                        del results
                        assert exchange.extract(src) == []
            # The C++ waiter can still own the collective while its frame unwinds.
            await asyncio.wait_for(wait_for_release(), timeout=5)

    asyncio.run(run())
