# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint8_t, uint64_t
from libcpp cimport bool as bool_t
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector
from rmm.librmm.cuda_stream_pool cimport cuda_stream_pool
from rmm.librmm.cuda_stream_ref cimport stream_ref
from rmm.librmm.memory_resource cimport (any_resource, device_accessible,
                                         device_async_resource_ref)
from rmm.pylibrmm.cuda_stream_pool cimport CudaStreamPool
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.config cimport Options, cpp_Options
from rapidsmpf.memory.buffer cimport Buffer, MemoryType, cpp_Buffer
from rapidsmpf.memory.host_memory_resource cimport (HostMemoryResource,
                                                    cpp_HostMemoryResource)
from rapidsmpf.memory.memory_reservation cimport cpp_MemoryReservation
from rapidsmpf.memory.pinned_memory_resource cimport (PinnedMemoryResource,
                                                      cpp_PinnedMemoryResource,
                                                      cpp_PinnedPoolProperties)
from rapidsmpf.memory.reservation_events cimport (ReservationContext,
                                                  cpp_ReservationContext)
from rapidsmpf.memory.spill_manager cimport SpillManager, cpp_SpillManager
from rapidsmpf.rmm_resource_adaptor cimport (RmmResourceAdaptor,
                                             cpp_RmmResourceAdaptor)
from rapidsmpf.statistics cimport Statistics, cpp_Statistics
from rapidsmpf.utils.time cimport cpp_Duration


cdef extern from "<filesystem>" nogil:
    cdef cppclass cpp_path "std::filesystem::path":
        cpp_path() noexcept
        cpp_path(string) except +
        string string() except +

cdef extern from "<rapidsmpf/disk/disk_resource.hpp>" nogil:
    cdef cppclass cpp_DiskResource "rapidsmpf::DiskResource":
        const cpp_path& directory() noexcept

cdef extern from "<rapidsmpf/memory/reservation_events.hpp>" namespace "rapidsmpf":
    cdef cppclass cpp_ReservationEvent "rapidsmpf::ReservationEvent":
        int64_t timestamp_ns
        cpp_ReservationContext reservation_context
        MemoryType memory_type
        int64_t byte_delta

cdef extern from "<rapidsmpf/memory/spill_events.hpp>" namespace "rapidsmpf":
    cpdef enum class SpillReason(uint8_t):
        UNKNOWN
        DEVICE_RESERVATION
        SHUFFLE_HEADROOM
        SHUFFLE_PLACEMENT
        FORCED_RECEIVE
        PERIODIC
        HEADROOM_REQUEST

    cdef cppclass cpp_SpillEvent "rapidsmpf::SpillEvent":
        int64_t start_ns
        int64_t end_ns
        SpillReason reason
        cpp_ReservationContext trigger
        cpp_ReservationContext owner
        MemoryType source_type
        MemoryType destination_type
        uint64_t bytes

cdef extern from "<rapidsmpf/memory/memory_events.hpp>" namespace "rapidsmpf":
    cdef cppclass cpp_MemoryEventBatch "rapidsmpf::MemoryEventBatch":
        vector[cpp_ReservationEvent] reservation_events
        uint64_t dropped_reservation_event_count
        vector[cpp_SpillEvent] spill_events
        uint64_t dropped_spill_event_count

    cdef cppclass cpp_ReservationEventBatch "rapidsmpf::ReservationEventBatch":
        vector[cpp_ReservationEvent] reservation_events
        uint64_t dropped_reservation_event_count

    cdef cppclass cpp_SpillEventBatch "rapidsmpf::SpillEventBatch":
        vector[cpp_SpillEvent] spill_events
        uint64_t dropped_spill_event_count

cdef extern from "<rapidsmpf/memory/buffer_resource.hpp>" nogil:
    cdef enum class AllowOverbooking"rapidsmpf::AllowOverbooking"(bool_t):
        NO
        YES

cdef extern from "<rapidsmpf/memory/buffer_resource.hpp>" nogil:
    cdef cppclass cpp_StreamPool "rapidsmpf::StreamPool":
        cpp_StreamPool(shared_ptr[cuda_stream_pool])

    cdef cppclass cpp_BufferResource "rapidsmpf::BufferResource":
        @staticmethod
        shared_ptr[cpp_BufferResource] create(
            any_resource[device_accessible],
            optional[cpp_PinnedPoolProperties],
            unordered_map[MemoryType, int64_t],
            optional[cpp_Duration],
            shared_ptr[cpp_StreamPool],
            shared_ptr[cpp_Statistics],
            optional[cpp_path],
            cpp_Duration,
            AllowOverbooking,
            size_t,
            size_t,
        ) except +ex_handler
        int64_t memory_available_for_reservation(
            MemoryType mem_type
        ) except +ex_handler
        int64_t memory_available(MemoryType mem_type) except +ex_handler
        bool_t is_reservable(MemoryType mem_type) noexcept
        int64_t memory_limit(MemoryType mem_type) noexcept
        void set_memory_limit(MemoryType mem_type, int64_t limit) except +ex_handler
        void start_memory_event_recording() except +ex_handler
        cpp_MemoryEventBatch drain_memory_events() except +ex_handler
        cpp_ReservationEventBatch drain_reservation_events() except +ex_handler
        cpp_SpillEventBatch drain_spill_events() except +ex_handler
        cpp_MemoryEventBatch stop_memory_event_recording() except +ex_handler
        cpp_SpillManager &spill_manager() except +ex_handler
        size_t release(cpp_MemoryReservation&, size_t) except +ex_handler
        shared_ptr[cpp_Statistics] statistics() except +ex_handler
        device_async_resource_ref device_mr() noexcept
        cpp_RmmResourceAdaptor& device_mr_adaptor() noexcept
        optional[cpp_PinnedMemoryResource] try_pinned_mr() except +ex_handler
        const shared_ptr[cpp_DiskResource]& disk_resource() noexcept
        cpp_Duration memory_reserve_timeout() noexcept
        AllowOverbooking allow_overbooking_by_default() noexcept
        size_t max_reservation_events() noexcept
        size_t max_spill_events() noexcept
        unique_ptr[cpp_Buffer] make_buffer(
            size_t size,
            stream_ref stream,
            cpp_MemoryReservation& reservation,
        ) except +ex_handler

cdef extern from "<rapidsmpf/memory/spill_events.hpp>" namespace "rapidsmpf" nogil:
    cdef cppclass cpp_SpillCause "rapidsmpf::SpillCause":
        SpillReason reason
        cpp_ReservationContext trigger

    cdef cppclass cpp_SpillRecorder "rapidsmpf::SpillRecorder":
        cpp_SpillRecorder(
            cpp_BufferResource& br,
            cpp_SpillCause cause,
        ) noexcept
        const cpp_SpillCause& cause() noexcept

cdef class ReservationEvent:
    cdef readonly int64_t timestamp_ns
    cdef readonly ReservationContext reservation_context
    cdef MemoryType _memory_type
    cdef readonly int64_t byte_delta


cdef class SpillEvent:
    cdef readonly int64_t start_ns
    cdef readonly int64_t end_ns
    cdef SpillReason _reason
    cdef readonly ReservationContext trigger
    cdef readonly ReservationContext owner
    cdef MemoryType _source_type
    cdef MemoryType _destination_type
    cdef readonly uint64_t bytes


cdef class SpillCause:
    cdef cpp_SpillCause _cause
    cdef readonly ReservationContext trigger

    @staticmethod
    cdef SpillCause from_cpp(const cpp_SpillCause& cause)


cdef class SpillRecorder:
    cdef const cpp_SpillRecorder* _recorder
    cdef unique_ptr[cpp_SpillRecorder] _owned_recorder
    cdef BufferResource _owner
    cdef readonly SpillCause cause

    @staticmethod
    cdef SpillRecorder from_cpp(const cpp_SpillRecorder& recorder)
    cdef const cpp_SpillRecorder* get_recorder(self) except NULL


cdef class MemoryEventBatch:
    cdef readonly list reservation_events
    cdef readonly uint64_t dropped_reservation_event_count
    cdef readonly list spill_events
    cdef readonly uint64_t dropped_spill_event_count


cdef class ReservationEventBatch:
    cdef readonly list reservation_events
    cdef readonly uint64_t dropped_reservation_event_count


cdef class SpillEventBatch:
    cdef readonly list spill_events
    cdef readonly uint64_t dropped_spill_event_count


cdef class BufferResource:
    cdef object __weakref__
    cdef shared_ptr[cpp_BufferResource] _handle
    cdef readonly SpillManager spill_manager
    cdef cpp_BufferResource* ptr(self)
    cdef DeviceMemoryResource _device_mr
    cdef CudaStreamPool _stream_pool
    cdef Statistics _statistics
    cpdef RmmResourceAdaptor device_mr_adaptor(self)


cdef class OwningDeviceMemoryResource(DeviceMemoryResource):
    cdef any_resource[device_accessible] c_obj

    @staticmethod
    cdef OwningDeviceMemoryResource _create(
        any_resource[device_accessible] resource,
    )
