# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport int32_t, uint64_t
from libcpp.memory cimport shared_ptr

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.coll.allgather cimport Ordered as cpp_Ordered
from rapidsmpf.communicator.communicator cimport Communicator, cpp_Communicator
from rapidsmpf.memory.packed_data cimport cpp_PackedData
from rapidsmpf.memory.reservation_events cimport cpp_ReservationContext
from rapidsmpf.streaming.coll.collective cimport Collective
from rapidsmpf.streaming.core.actor cimport cpp_Actor
from rapidsmpf.streaming.core.channel cimport cpp_Channel
from rapidsmpf.streaming.core.context cimport cpp_Context


cdef extern from "<rapidsmpf/streaming/coll/allgather.hpp>" nogil:
    cdef cpp_Actor cpp_allgather \
        "rapidsmpf::streaming::actor::allgather"(
            shared_ptr[cpp_Context] ctx,
            shared_ptr[cpp_Communicator] comm,
            shared_ptr[cpp_Channel] ch_in,
            shared_ptr[cpp_Channel] ch_out,
            int32_t op_id,
            cpp_Ordered ordered,
            cpp_ReservationContext reservation_context,
        ) except +ex_handler

    cdef cppclass cpp_AllGather"rapidsmpf::streaming::AllGather":
        cpp_AllGather(
            shared_ptr[cpp_Context] ctx,
            shared_ptr[cpp_Communicator],
            int32_t op_id,
            cpp_ReservationContext reservation_context,
        ) except +ex_handler
        void insert(uint64_t, cpp_PackedData) except +ex_handler
        void insert_finished() except +ex_handler
        bint is_complete() noexcept
        const shared_ptr[cpp_Communicator]& comm() except +ex_handler


cdef class AllGather(Collective):
    cdef shared_ptr[cpp_AllGather] _handle
    cdef Communicator _comm
    cdef bint in_context
