# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stddef cimport size_t
from libc.stdint cimport uint8_t, uint64_t
from libcpp.map cimport map as cpp_map
from libcpp.memory cimport shared_ptr

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.memory.buffer_resource cimport (BufferResource,
                                               cpp_BufferResource,
                                               cpp_SpillRecorder)
from rapidsmpf.memory.content_description cimport cpp_ContentDescription
from rapidsmpf.memory.reservation_events cimport cpp_ReservationContext
from rapidsmpf.streaming.core.message cimport Message, cpp_Message


cdef extern from "<rapidsmpf/streaming/core/spillable_messages.hpp>" nogil:
    cdef enum class cpp_SpillOrder \
            "rapidsmpf::streaming::SpillableMessages::SpillOrder"(uint8_t):
        EARLIEST_FIRST
        LATEST_FIRST

    cdef cppclass cpp_SpillableMessages"rapidsmpf::streaming::SpillableMessages":
        ctypedef uint64_t cpp_MessageId"MessageId"

        cpp_SpillableMessages(
            cpp_SpillOrder spill_order, cpp_ReservationContext reservation_context
        ) except +ex_handler
        cpp_MessageId insert(cpp_Message message) except +ex_handler
        cpp_MessageId insert(
            cpp_Message message, cpp_ReservationContext reservation_context
        ) except +ex_handler
        cpp_Message extract(cpp_MessageId mid) except +ex_handler
        size_t spill(
            cpp_MessageId mid,
            cpp_BufferResource *br,
            const cpp_SpillRecorder& recorder,
        ) except +ex_handler
        cpp_map[cpp_MessageId, cpp_ContentDescription] \
            get_content_descriptions() except +ex_handler


cdef class SpillableMessages:
    cdef shared_ptr[cpp_SpillableMessages] _handle
    # Keep the BufferResource alive as long as this object is so that when this
    # object is deallocated the associated stream and memory resource are still alive.
    # Unlike other rapidsmpf objects that do this, under normal execution flow
    # SpillableMessages should not actually hold any GPU memory in a situation where the
    # BufferResource has been deallocated. However, when an exception is raised and a
    # context is shut down, there could be unspilled (on-device) messages that have not
    # been consumed, and they will end up being cleaned up later by the gc. The
    # BufferResource must still be alive at that point.
    cdef BufferResource _br

    @staticmethod
    cdef from_handle(shared_ptr[cpp_SpillableMessages] handle, BufferResource br)
