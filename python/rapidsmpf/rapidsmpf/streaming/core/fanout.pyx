# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libcpp.memory cimport make_unique
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rapidsmpf.memory.reservation_events cimport (ReservationContext,
                                                  cpp_ReservationContext,
                                                  unwrap_reservation_context)
from rapidsmpf.streaming.core.actor cimport CppActor, cpp_Actor
from rapidsmpf.streaming.core.channel cimport Channel
from rapidsmpf.streaming.core.context cimport Context
from rapidsmpf.streaming.core.fanout cimport FanoutPolicy


def fanout(
    Context ctx,
    Channel ch_in,
    chs_out,
    FanoutPolicy policy,
    *,
    ReservationContext reservation_context=None,
):
    """
    Broadcast messages from one input channel to multiple output channels.

    The actor continuously receives messages from the input channel and forwards
    them to all output channels according to the selected fanout policy.

    Fanout uses message copy callbacks to duplicate payloads. Bounded fanout
    moves the original message to one output. Unbounded fanout buffers messages
    in spillable storage so consumers can advance independently. Metadata is not
    forwarded by this operation.

    Parameters
    ----------
    ctx
        The actor context to use.
    ch_in
        Input channel from which messages are received.
    chs_out
        Output channels to which messages are broadcast.
    policy
        Use :attr:`~.FanoutPolicy.BOUNDED` only when every branch can drain
        independently, including metadata and EOF, without depending on another
        branch or rank. Otherwise use :attr:`~.FanoutPolicy.UNBOUNDED`.
    reservation_context
        Optional telemetry attribution token for message-copy reservations.

    Returns
    -------
    Streaming actor representing the fanout operation.

    Raises
    ------
    ValueError
        If an unknown fanout policy is specified.

    Notes
    -----
    Consumers receive independently owned messages. Payload copying and moving
    follow the callbacks registered by the payload type.

    >>> import rapidsmpf.streaming.core as streaming
    >>> with streaming.Context(...) as ctx:
    ...     ch_in = ctx.create_channel()
    ...     ch_out1 = ctx.create_channel()
    ...     ch_out2 = ctx.create_channel()
    ...     actor = streaming.fanout(
    ...         ctx,
    ...         ch_in,
    ...         [ch_out1, ch_out2],
    ...         streaming.FanoutPolicy.BOUNDED,
    ...     )
    """
    cdef vector[shared_ptr[cpp_Channel]] _chs_out
    if len(chs_out) == 0:
        raise ValueError("output channels cannot be empty")
    owner = []
    for ch_out in chs_out:
        if not isinstance(ch_out, Channel):
            raise TypeError("All elements in chs_out must be Channel instances")
        owner.append(ch_out)
        _chs_out.push_back((<Channel>ch_out)._handle)

    cdef cpp_Actor _ret
    cdef cpp_ReservationContext c_reservation_context = (
        unwrap_reservation_context(reservation_context)
    )
    with nogil:
        _ret = cpp_fanout(
            ctx._handle,
            ch_in._handle,
            move(_chs_out),
            policy,
            c_reservation_context,
        )
    return CppActor.from_handle(make_unique[cpp_Actor](move(_ret)), owner)
