# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython cimport no_gc_clear
from cython.operator cimport dereference as deref
from cython.operator cimport preincrement
from libc.stdint cimport uint64_t
from libcpp.map cimport map as cpp_map
from libcpp.memory cimport make_shared, shared_ptr
from libcpp.utility cimport move

from rapidsmpf.memory.buffer_resource cimport (BufferResource, SpillReason,
                                               SpillRecorder,
                                               cpp_SpillRecorder)
from rapidsmpf.memory.content_description cimport content_description_from_cpp
from rapidsmpf.memory.reservation_events cimport (ReservationContext,
                                                  cpp_ReservationContext,
                                                  unwrap_reservation_context)


@no_gc_clear
cdef class SpillableMessages:
    """
    Container for individually spillable messages.

    This class manages a collection of messages that can be spilled,
    extracted, or inspected independently. Each inserted message is assigned
    a unique identifier that can later be used to extract or spill it.
    The container is thread-safe for concurrent insertions, extractions,
    and spills.

    Parameters
    ----------
    br
        A BufferResource to keep alive.
    reservation_context
        Optional telemetry attribution token for spill reservations.

    Examples
    --------
    >>> msgs = SpillableMessages(br)
    >>> mid = msgs.insert(msg)
    >>> msgs.spill(mid=mid, br=br)
    >>> recovered = msgs.extract(mid=mid)
    """
    def __init__(
        self,
        BufferResource br not None,
        *,
        ReservationContext reservation_context=None,
    ):
        cdef cpp_ReservationContext c_reservation_context = (
            unwrap_reservation_context(reservation_context)
        )
        self._handle = make_shared[cpp_SpillableMessages](
            cpp_SpillOrder.EARLIEST_FIRST, c_reservation_context
        )
        self._br = br

    def __dealloc__(self):
        with nogil:
            self._handle.reset()

    @staticmethod
    cdef from_handle(shared_ptr[cpp_SpillableMessages] handle, BufferResource br):
        """Create a new instance from an existing C++ handle."""
        cdef SpillableMessages ret = SpillableMessages.__new__(SpillableMessages)
        ret._handle = move(handle)
        ret._br = br
        return ret

    def insert(
        self,
        Message message not None,
        *,
        ReservationContext reservation_context=None,
    ):
        """
        Insert a new message into the container.

        Parameters
        ----------
        message
            The message to insert.
        reservation_context
            Optional telemetry attribution of the message while it is held. It is
            used for the reservations that spill the message and reported as the
            owner of its spills. If None, the container's default context is used.

        Returns
        -------
        The unique identifier assigned to the inserted message.
        """
        cdef uint64_t ret
        cdef cpp_ReservationContext c_reservation_context
        if reservation_context is None:
            with nogil:
                ret = deref(self._handle).insert(move(message._handle))
        else:
            c_reservation_context = reservation_context.c_obj
            with nogil:
                ret = deref(self._handle).insert(
                    move(message._handle), c_reservation_context
                )
        return ret

    def extract(self, *, uint64_t mid):
        """
        Extract a message by its identifier.

        Parameters
        ----------
        mid
            Identifier of the message to extract.

        Returns
        -------
        The extracted message instance.
        """
        cdef cpp_Message ret
        with nogil:
            ret = deref(self._handle).extract(mid)
        return Message.from_handle(move(ret))

    def spill(
        self,
        *,
        uint64_t mid,
        BufferResource br not None,
        SpillRecorder recorder = None,
    ):
        """
        Spill a specific message to an external buffer resource.

        Parameters
        ----------
        mid
            Identifier of the message to spill.
        br
            Buffer resource used for spill allocations.
        recorder
            The recorder of the spill request this spill belongs to, as given to a
            spill function. The spill is recorded in the session of its buffer
            resource, which may differ from ``br``. If ``None``, the spill is
            recorded in the session of ``br`` with ``SpillReason.UNKNOWN`` and no
            trigger.

        Returns
        -------
        The number of bytes spilled.
        """
        if recorder is None:
            recorder = SpillRecorder(br)
        cdef cpp_BufferResource* _br = br.ptr()
        cdef cpp_BufferResource* recorder_br = recorder.buffer_resource()
        cdef SpillReason reason = recorder._reason
        cdef cpp_ReservationContext trigger = recorder.trigger.c_obj
        cdef size_t ret
        with nogil:
            ret = deref(self._handle).spill(
                mid, _br, cpp_SpillRecorder(deref(recorder_br), reason, trigger)
            )
        return ret

    def get_content_descriptions(self):
        """
        Retrieve content descriptions for all messages.

        Returns
        -------
        A dict from message identifiers to content descriptions.
        """
        cdef cpp_map[cpp_SpillableMessages.cpp_MessageId, cpp_ContentDescription] cds
        with nogil:
            cds = deref(self._handle).get_content_descriptions()
        cdef cpp_map[
            cpp_SpillableMessages.cpp_MessageId, cpp_ContentDescription
        ].iterator it = cds.begin()

        ret = {}
        while it != cds.end():
            ret[deref(it).first] = content_description_from_cpp(deref(it).second)
            preincrement(it)
        return ret
