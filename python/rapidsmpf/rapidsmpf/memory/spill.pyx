# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Spill and unspill packed partitions between device and host memory."""

from cython.operator cimport dereference as deref
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.memory.buffer_resource cimport (AllowOverbooking,
                                               BufferResource, SpillReason,
                                               SpillRecorder,
                                               cpp_BufferResource,
                                               cpp_SpillRecorder)
from rapidsmpf.memory.packed_data cimport (PackedData, cpp_PackedData,
                                           packed_data_vector_to_list)
from rapidsmpf.memory.reservation_events cimport (ReservationContext,
                                                  cpp_ReservationContext,
                                                  unwrap_reservation_context)


cdef vector[cpp_PackedData] _partitions_py_to_cpp(partitions):
    cdef vector[cpp_PackedData] ret
    for part in partitions:
        if not (<PackedData?>part).c_obj:
            raise ValueError("PackedData was empty")
        ret.push_back(move(deref((<PackedData?>part).c_obj)))
    return move(ret)


cdef extern from "<rapidsmpf/memory/spill.hpp>" nogil:
    cdef vector[cpp_PackedData] cpp_spill_partitions \
        "rapidsmpf::spill_partitions"(
            vector[cpp_PackedData] partitions,
            cpp_BufferResource* br,
            cpp_ReservationContext reservation_context,
        ) except +ex_handler

    cdef vector[cpp_PackedData] cpp_spill_partitions_recorded \
        "rapidsmpf::spill_partitions"(
            vector[cpp_PackedData] partitions,
            cpp_BufferResource* br,
            cpp_ReservationContext reservation_context,
            cpp_SpillRecorder recorder,
        ) except +ex_handler

    cdef vector[cpp_PackedData] cpp_unspill_partitions \
        "rapidsmpf::unspill_partitions"(
            vector[cpp_PackedData] partitions,
            cpp_BufferResource* br,
            AllowOverbooking allow_overbooking,
            cpp_ReservationContext reservation_context,
        ) except +ex_handler


def spill_partitions(
    object partitions,
    BufferResource br,
    *,
    ReservationContext reservation_context=None,
    SpillRecorder recorder=None,
):
    """
    Spill partitions from device memory to host memory.

    Moves the buffer of each ``PackedData`` from device memory to host memory using
    the provided buffer resource and the buffer's CUDA stream. Partitions already
    in host memory are returned unchanged.

    For device-resident partitions, a host memory reservation is made before moving
    the buffer. If the reservation fails due to insufficient host memory, an
    exception is raised. Overbooking is not allowed.

    The input partitions are released and are left empty on return.

    Parameters
    ----------
    partitions
        The partitions to spill.
    br
        Buffer resource used to reserve host memory and perform the move.
    reservation_context
        Optional telemetry reservation context for the spill reservation, and the
        owner of the recorded spills.
    recorder
        The recorder of the spill request this spill belongs to, as given to a
        spill function. If ``None``, the spills are recorded in the session of
        ``br`` with ``SpillReason.UNKNOWN`` and ``reservation_context`` as their
        trigger.

    Returns
    -------
    A list of partitions whose buffers reside in host memory.

    Raises
    ------
    ReservationError
        If host memory reservation fails.
    """
    cdef cpp_BufferResource* _br = br.ptr()
    cdef vector[cpp_PackedData] _partitions = _partitions_py_to_cpp(partitions)
    cdef vector[cpp_PackedData] _ret
    cdef cpp_ReservationContext c_reservation_context = (
        unwrap_reservation_context(reservation_context)
    )
    cdef cpp_BufferResource* recorder_br
    cdef SpillReason reason
    cdef cpp_ReservationContext trigger
    if recorder is None:
        with nogil:
            _ret = cpp_spill_partitions(
                move(_partitions),
                _br,
                c_reservation_context,
            )
    else:
        recorder_br = recorder.buffer_resource()
        reason = recorder._reason
        trigger = recorder.trigger.c_obj
        with nogil:
            _ret = cpp_spill_partitions_recorded(
                move(_partitions),
                _br,
                c_reservation_context,
                cpp_SpillRecorder(deref(recorder_br), reason, trigger),
            )
    return packed_data_vector_to_list(move(_ret), br)


def unspill_partitions(
    object partitions,
    BufferResource br,
    object allow_overbooking,
    *,
    ReservationContext reservation_context=None,
):
    """
    Move spilled partitions back to device memory.

    Each partition is inspected to determine whether its buffer resides in device
    memory. Buffers already in device memory are left untouched. Host-resident buffers
    are moved to device memory using the provided buffer resource and the buffer's CUDA
    stream.

    If insufficient device memory is available, the buffer resource's spill manager is
    invoked to free memory. If overbooking occurs and spilling fails to reclaim enough
    memory, behavior depends on ``allow_overbooking``.

    The input partitions are released and are left empty on return.

    Parameters
    ----------
    partitions
        The partitions to unspill, potentially containing host-resident data.
    br
        Buffer resource responsible for memory reservation and spills.
    allow_overbooking
        If False, ensures enough memory is freed to satisfy the reservation;
        otherwise, allows overbooking even if spilling was insufficient.
    reservation_context
        Optional telemetry reservation context for the unspill reservation.

    Returns
    -------
    A list of partitions whose buffers reside in device memory.

    Raises
    ------
    ReservationError
        If overbooking exceeds the amount spilled and ``allow_overbooking is False``.
    """
    if not isinstance(allow_overbooking, bool):
        raise TypeError("allow_overbooking must be a bool")
    cdef cpp_BufferResource* _br = br.ptr()
    cdef vector[cpp_PackedData] _partitions = _partitions_py_to_cpp(partitions)
    cdef vector[cpp_PackedData] _ret
    cdef AllowOverbooking ab = (
        AllowOverbooking.YES if allow_overbooking else AllowOverbooking.NO
    )
    cdef cpp_ReservationContext c_reservation_context = (
        unwrap_reservation_context(reservation_context)
    )
    with nogil:
        _ret = cpp_unspill_partitions(
            move(_partitions),
            _br,
            ab,
            c_reservation_context,
        )
    return packed_data_vector_to_list(move(_ret), br)
