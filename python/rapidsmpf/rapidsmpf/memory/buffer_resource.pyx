# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pathlib

from cython cimport no_gc_clear
from cython.operator cimport dereference as deref
from libc.stdint cimport int64_t, uint64_t
from libcpp cimport bool as bool_t
from libcpp.memory cimport make_shared, make_unique, shared_ptr, unique_ptr
from libcpp.optional cimport optional
from libcpp.pair cimport pair
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rmm.pylibrmm import CudaStreamFlags

from rmm.pylibrmm.stream cimport Stream

from rapidsmpf.utils.memory import check_reservation_size

from rmm.librmm.memory_resource cimport any_device_resource
from rmm.librmm.memory_resource cimport \
    device_resource_ref as rmm_device_resource_ref
from rmm.pylibrmm.cuda_stream_pool cimport CudaStreamPool
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from rapidsmpf._detail.memory_resource cimport make_any_device_resource
from rapidsmpf.memory.buffer cimport Buffer, cpp_Buffer
from rapidsmpf.memory.reservation_events cimport (ReservationContext,
                                                  cpp_ReservationContext,
                                                  unwrap_reservation_context)


cdef extern from *:
    """
    #include <cuda/memory_resource>

    // Construct RMM's device_resource_ref from an owning any_resource.
    // The free template in RMM only declares overloads for concrete RMM
    // types, this overload covers `cuda::mr::any_device_resource`.
    std::optional<cython_device_async_resource_ref>
    cpp_make_device_async_resource_ref_from_any(
        cuda::mr::any_device_resource& mr
    ) {
        // `cython_device_async_resource_ref` is declared inline in RMM's
        // `librmm/memory_resource.pxd`.
        return std::optional<cython_device_async_resource_ref>(
            cuda::mr::device_resource_ref(mr)
        );
    }
    """
    optional[rmm_device_resource_ref] cpp_make_device_async_resource_ref_from_any(
        any_device_resource&
    ) except +ex_handler


from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.memory.host_memory_resource cimport (HostMemoryResource,
                                                    cpp_HostMemoryResource)
from rapidsmpf.memory.memory_reservation cimport MemoryReservation
from rapidsmpf.memory.pinned_memory_resource cimport (
    PinnedMemoryResource, cpp_PinnedMemoryResource, cpp_PinnedPoolProperties,
    create_pinned_pool_properties_from_cpp,
    pinned_pool_properties_from_options)
from rapidsmpf.rmm_resource_adaptor cimport RmmResourceAdaptor
from rapidsmpf.statistics cimport Statistics


cdef extern from * nogil:
    """
    namespace {
    // Copy the `HostMemoryResource` behind `br->host_mr()`. The copy promotes the
    // resource's back-reference, so the result keeps `br` alive.
    std::optional<rapidsmpf::HostMemoryResource>
    cpp_br_host_mr(rapidsmpf::BufferResource& br) {
        auto ref = br.host_mr();
        // `host_mr()` always wraps a `HostMemoryResource`, so the cast cannot fail;
        // the check is purely defensive.
        auto* mr = cuda::mr::resource_cast<rapidsmpf::HostMemoryResource>(&ref);
        RAPIDSMPF_EXPECTS(mr != nullptr, "host_mr() is not a HostMemoryResource");
        return *mr;
    }

    std::pair<std::unique_ptr<rapidsmpf::MemoryReservation>, std::size_t>
    cpp_br_reserve(
        std::shared_ptr<rapidsmpf::BufferResource> br,
        rapidsmpf::MemoryType mem_type,
        size_t size,
        bool allow_overbooking,
        rapidsmpf::ReservationContext reservation_context
    ) {
        auto ab = allow_overbooking ? rapidsmpf::AllowOverbooking::YES
                                    :rapidsmpf::AllowOverbooking::NO;
        auto [res, ob] = br->reserve(mem_type, size, ab, reservation_context);
        return {std::make_unique<rapidsmpf::MemoryReservation>(std::move(res)), ob};
    }

    std::unique_ptr<rapidsmpf::MemoryReservation>
    cpp_br_reserve_device_memory_and_spill(
        std::shared_ptr<rapidsmpf::BufferResource> br,
        size_t size,
        bool allow_overbooking,
        rapidsmpf::ReservationContext reservation_context
    ) {
        auto ab = allow_overbooking ? rapidsmpf::AllowOverbooking::YES
                                    :rapidsmpf::AllowOverbooking::NO;
        return std::make_unique<rapidsmpf::MemoryReservation>(
            br->reserve_device_memory_and_spill(size, ab, reservation_context)
        );
    }

    std::unique_ptr<rapidsmpf::MemoryReservation>
    cpp_br_reserve_or_fail(
        std::shared_ptr<rapidsmpf::BufferResource> br,
        size_t size,
        std::vector<rapidsmpf::MemoryType> mem_types,
        rapidsmpf::ReservationContext reservation_context
    ) {
        return std::make_unique<rapidsmpf::MemoryReservation>(
            br->reserve_or_fail(size, mem_types, reservation_context)
        );
    }

    }  // namespace
    """
    optional[cpp_HostMemoryResource] cpp_br_host_mr(
        cpp_BufferResource&
    ) except +ex_handler
    pair[unique_ptr[cpp_MemoryReservation], size_t] cpp_br_reserve(
        shared_ptr[cpp_BufferResource],
        MemoryType,
        size_t,
        bool_t,
        cpp_ReservationContext,
    ) except +ex_handler
    unique_ptr[cpp_MemoryReservation] cpp_br_reserve_device_memory_and_spill(
        shared_ptr[cpp_BufferResource],
        size_t,
        bool_t,
        cpp_ReservationContext,
    ) except +ex_handler
    unique_ptr[cpp_MemoryReservation] cpp_br_reserve_or_fail(
        shared_ptr[cpp_BufferResource],
        size_t,
        vector[MemoryType],
        cpp_ReservationContext,
    ) except +ex_handler


cdef class ReservationEvent:
    """
    A change in reserved bytes recorded by a ``BufferResource``.

    Parameters
    ----------
    timestamp_ns
        Non-decreasing Unix timestamp in nanoseconds.
    reservation_context
        Opaque attribution token passed when the reservation was made.
    memory_type
        Memory type of the reservation.
    byte_delta
        Change in reserved bytes: positive on reserve, negative on release.
    """

    def __init__(
        self,
        *,
        int64_t timestamp_ns,
        ReservationContext reservation_context,
        MemoryType memory_type,
        int64_t byte_delta,
    ):
        self.timestamp_ns = timestamp_ns
        self.reservation_context = reservation_context
        self._memory_type = memory_type
        self.byte_delta = byte_delta

    @property
    def memory_type(self):
        """Memory type of the reservation."""
        return self._memory_type

    def __eq__(self, other):
        if not isinstance(other, ReservationEvent):
            return NotImplemented
        cdef ReservationEvent o = other
        return (
            self.timestamp_ns == o.timestamp_ns
            and self.reservation_context == o.reservation_context
            and self._memory_type == o._memory_type
            and self.byte_delta == o.byte_delta
        )

    def __repr__(self):
        return (
            f"ReservationEvent(timestamp_ns={self.timestamp_ns}, "
            f"reservation_context={self.reservation_context}, "
            f"memory_type={self.memory_type!r}, byte_delta={self.byte_delta})"
        )


cdef class SpillEvent:
    """
    A committed move of buffered data recorded by a ``BufferResource``.

    Committed means that the data's new location is recorded and its source
    memory is released from the host's point of view. A stream-ordered copy,
    e.g. from device to host, may still be in flight on its CUDA stream.

    One event is recorded per source memory type released by a spill.

    Parameters
    ----------
    start_ns
        Unix timestamp in nanoseconds when the move began, after the destination
        reservation succeeded.
    end_ns
        Unix timestamp in nanoseconds when the move committed. The interval is
        host-observed, it does not measure completion of stream-ordered copies.
    reason
        Why the move happened.
    trigger
        Who caused the move. Unattributed on background threads and when the
        initiator gave none. For an unspill, this is the destination
        reservation's context.
    owner
        Who held the moved data, if known. For an unspill, this is unattributed.
    source_type
        Memory type the data was released from.
    destination_type
        Memory type the data was moved to.
    bytes
        Payload bytes released from ``source_type``.
    """

    def __init__(
        self,
        *,
        int64_t start_ns,
        int64_t end_ns,
        SpillReason reason,
        ReservationContext trigger,
        ReservationContext owner,
        MemoryType source_type,
        MemoryType destination_type,
        uint64_t bytes,
    ):
        self.start_ns = start_ns
        self.end_ns = end_ns
        self._reason = reason
        self.trigger = trigger
        self.owner = owner
        self._source_type = source_type
        self._destination_type = destination_type
        self.bytes = bytes

    @property
    def reason(self):
        """Why the move happened."""
        return self._reason

    @property
    def source_type(self):
        """Memory type the data was released from."""
        return self._source_type

    @property
    def destination_type(self):
        """Memory type the data was moved to."""
        return self._destination_type

    def __eq__(self, other):
        if not isinstance(other, SpillEvent):
            return NotImplemented
        cdef SpillEvent o = other
        return (
            self.start_ns == o.start_ns
            and self.end_ns == o.end_ns
            and self._reason == o._reason
            and self.trigger == o.trigger
            and self.owner == o.owner
            and self._source_type == o._source_type
            and self._destination_type == o._destination_type
            and self.bytes == o.bytes
        )

    def __repr__(self):
        return (
            f"SpillEvent(start_ns={self.start_ns}, end_ns={self.end_ns}, "
            f"reason={self.reason!r}, trigger={self.trigger}, owner={self.owner}, "
            f"source_type={self.source_type!r}, "
            f"destination_type={self.destination_type!r}, bytes={self.bytes})"
        )


cdef class SpillCause:
    """
    Attribution shared by all moves made for one spill request.

    Parameters
    ----------
    reason
        Why the spill was requested. Defaults to ``SpillReason.UNKNOWN``.
    trigger
        Who requested the spill, or ``None`` if it is unattributed.
    """

    def __init__(self, *, SpillReason reason=SpillReason.UNKNOWN, trigger=None):
        if self.trigger is not None:
            raise RuntimeError("SpillCause is already initialized")
        self._cause.reason = reason
        self._cause.trigger = unwrap_reservation_context(trigger)
        self.trigger = ReservationContext.from_cpp(self._cause.trigger)

    @staticmethod
    cdef SpillCause from_cpp(const cpp_SpillCause& cause):
        cdef SpillCause ret = SpillCause.__new__(SpillCause)
        ret._cause = cause
        ret.trigger = ReservationContext.from_cpp(cause.trigger)
        return ret

    @property
    def reason(self):
        """Why the spill was requested."""
        return self._cause.reason

    def __repr__(self):
        return f"SpillCause(reason={self.reason!r}, trigger={self.trigger})"


cdef class SpillRecorder:
    """
    The cause of a spill request and where its spills are recorded.

    Spill functions are given the recorder of the request that called them. They
    pass it to the containers they spill from, e.g. ``SpillableMessages.spill()``,
    which record each move with it. A recorder given to a spill function is only
    valid until the spill function returns.

    Parameters
    ----------
    br
        The buffer resource whose memory-event recording session receives the
        events.
    cause
        Attribution of the spill request. If ``None``, the reason is unknown
        and the trigger is unattributed.
    """

    def __init__(
        self,
        BufferResource br not None,
        *,
        SpillCause cause=None,
    ):
        if self._recorder != NULL:
            raise RuntimeError("SpillRecorder is already initialized")
        self.cause = SpillCause() if cause is None else cause
        self._owner = br
        self._owned_recorder = make_unique[cpp_SpillRecorder](
            deref(br.ptr()), self.cause._cause
        )
        self._recorder = self._owned_recorder.get()

    @staticmethod
    cdef SpillRecorder from_cpp(const cpp_SpillRecorder& recorder):
        # The manager owns the recorder for the callback. Snapshot the Python
        # metadata so it remains readable after the borrowed pointer expires.
        cdef SpillRecorder ret = SpillRecorder.__new__(SpillRecorder)
        ret._recorder = &recorder
        ret.cause = SpillCause.from_cpp(recorder.cause())
        return ret

    cdef const cpp_SpillRecorder* get_recorder(self) except NULL:
        if self._recorder == NULL:
            raise ValueError(
                "SpillRecorder used after the spill function it was given to returned"
            )
        return self._recorder

    @property
    def reason(self):
        """Why the recorded spills happen."""
        return self.cause.reason

    @property
    def trigger(self):
        """Who requested the recorded spills."""
        return self.cause.trigger

    def __repr__(self):
        return f"SpillRecorder(reason={self.reason!r}, trigger={self.trigger})"


cdef class MemoryEventBatch:
    """
    Memory events returned by draining or stopping a recording session.

    Parameters
    ----------
    reservation_events
        Recorded reservation events, in recording order.
    dropped_reservation_event_count
        Number of reservation events that could not be recorded.
    spill_events
        Recorded spills and device unspills, in recording order.
        Multi-buffer unspill operations report one event per source
        tier after the operation succeeds.
    dropped_spill_event_count
        Number of spill and unspill events that could not be recorded.
    """

    def __init__(
        self,
        *,
        list reservation_events,
        uint64_t dropped_reservation_event_count=0,
        list spill_events=None,
        uint64_t dropped_spill_event_count=0,
    ):
        self.reservation_events = reservation_events
        self.dropped_reservation_event_count = dropped_reservation_event_count
        self.spill_events = [] if spill_events is None else spill_events
        self.dropped_spill_event_count = dropped_spill_event_count

    def __repr__(self):
        return (
            "MemoryEventBatch("
            f"reservation_events=<{len(self.reservation_events)} events>, "
            "dropped_reservation_event_count="
            f"{self.dropped_reservation_event_count}, "
            f"spill_events=<{len(self.spill_events)} events>, "
            f"dropped_spill_event_count={self.dropped_spill_event_count})"
        )


cdef class ReservationEventBatch:
    """Recorded reservation deltas, with their dropped-event count."""

    def __init__(
        self, *, list reservation_events, uint64_t dropped_reservation_event_count=0
    ):
        self.reservation_events = reservation_events
        self.dropped_reservation_event_count = dropped_reservation_event_count

    def __repr__(self):
        return (
            f"ReservationEventBatch(reservation_events=<{len(self.reservation_events)}"
            f" events>, dropped_reservation_event_count="
            f"{self.dropped_reservation_event_count})"
        )


cdef class SpillEventBatch:
    """Recorded spills and device unspills, with their dropped-event count."""

    def __init__(self, *, list spill_events, uint64_t dropped_spill_event_count=0):
        self.spill_events = spill_events
        self.dropped_spill_event_count = dropped_spill_event_count

    def __repr__(self):
        return (
            f"SpillEventBatch(spill_events=<{len(self.spill_events)} events>, "
            f"dropped_spill_event_count={self.dropped_spill_event_count})"
        )


cdef list _reservation_events_from_cpp(const vector[cpp_ReservationEvent]& events):
    cdef list result = []
    cdef ReservationEvent event
    cdef size_t index
    for index in range(events.size()):
        event = ReservationEvent.__new__(ReservationEvent)
        event.timestamp_ns = events[index].timestamp_ns
        event.reservation_context = ReservationContext.from_cpp(
            events[index].reservation_context
        )
        event._memory_type = events[index].memory_type
        event.byte_delta = events[index].byte_delta
        result.append(event)
    return result


cdef list _spill_events_from_cpp(const vector[cpp_SpillEvent]& events):
    cdef list result = []
    cdef SpillEvent spill
    cdef size_t index
    for index in range(events.size()):
        spill = SpillEvent.__new__(SpillEvent)
        spill.start_ns = events[index].start_ns
        spill.end_ns = events[index].end_ns
        spill._reason = events[index].reason
        spill.trigger = ReservationContext.from_cpp(events[index].trigger)
        spill.owner = ReservationContext.from_cpp(events[index].owner)
        spill._source_type = events[index].source_type
        spill._destination_type = events[index].destination_type
        spill.bytes = events[index].bytes
        result.append(spill)
    return result


cdef MemoryEventBatch _memory_event_batch_from_cpp(
    const cpp_MemoryEventBatch& batch
):
    cdef MemoryEventBatch result = MemoryEventBatch.__new__(MemoryEventBatch)
    result.reservation_events = _reservation_events_from_cpp(batch.reservation_events)
    result.dropped_reservation_event_count = batch.dropped_reservation_event_count
    result.spill_events = _spill_events_from_cpp(batch.spill_events)
    result.dropped_spill_event_count = batch.dropped_spill_event_count
    return result


@no_gc_clear
cdef class BufferResource:
    """
    Class managing buffer resources.

    This class handles memory allocation and transfers between different memory types
    (e.g., host and device). All memory operations in RapidsMPF, such as those performed
    by the Shuffler, rely on a buffer resource for memory management.

    Parameters
    ----------
    device_mr
        The RMM device memory resource used for device allocations. To ensure
        allocations are tracked for memory-limit accounting and statistics, use
        ``BufferResource.device_mr`` instead of the original ``device_mr`` after
        construction.
    pinned_pool_properties
        Configuration for the pinned host memory pool used for
        :attr:`~.MemoryType.PINNED_HOST` allocations, as a
        :class:`~rapidsmpf.memory.pinned_memory_resource.PinnedPoolProperties`.
        When ``None`` (the default), pinned host allocations are disabled and any
        attempt to allocate pinned memory will fail regardless of any
        ``memory_limits`` entry for ``PINNED_HOST``. When provided, pinned host
        memory must be supported on this system (see
        :func:`~rapidsmpf.memory.pinned_memory_resource.is_pinned_memory_resources_supported`);
        otherwise a ``RuntimeError`` is raised.
    memory_limits
        Optional mapping from :class:`~.MemoryType` to an integer byte limit.
        Memory types not present in the mapping are treated as unlimited.
    periodic_spill_check
        Enable periodic spill checks. A dedicated thread continuously checks and
        performs spilling based on memory availability. The value of
        ``periodic_spill_check`` is used as the pause between checks (in seconds).
        If None, no periodic spill check is performed.
    stream_pool
        Optional CUDA stream pool to use. If None, a new pool with 16 streams
        will be created. Must be an instance of
        ``rmm.pylibrmm.cuda_stream_pool.CudaStreamPool``.
    statistics
        The statistics instance to use. If None, a disabled statistics instance
        will be created.
    spill_directory
        Directory for disk spilling, as a ``str`` or ``os.PathLike``. When set,
        disk spilling is enabled and spill files are written to a uniquely named
        subdirectory ``<spill_directory>/<pid>-XXXXXX`` owned by this buffer
        resource (see :attr:`spill_directory`). If None, disk spilling is disabled.
    memory_reserve_timeout
        Progress timeout for memory reservation requests, in seconds. See the
        ``memory_reserve_timeout`` configuration option.
    allow_overbooking_by_default
        Whether reservation requests that don't specify an overbooking policy may
        overbook memory. See the ``allow_overbooking_by_default`` configuration option.
    max_reservation_events
        Maximum number of reservation events retained between drains while
        recording. Further events are dropped and reflected in the drained batch's
        dropped reservation event count. See the
        ``max_reservation_events`` configuration option.
    max_spill_events
        Maximum number of spill events retained between drains while recording.
        Further events are dropped and reflected in the drained batch's dropped
        spill event count. See the ``max_spill_events`` configuration option.

    Notes
    -----
    Allocation tracking only applies to allocations routed through this
    ``BufferResource``.

    To ensure allocations are included in memory-limit accounting and
    statistics, use ``BufferResource.device_mr`` for all CUDA allocations
    associated with this resource.

    Allocations performed through other memory resources, including the
    original resource passed to the constructor or allocations made outside
    ``BufferResource``, are not tracked by this class.
    """
    def __cinit__(
        self,
        DeviceMemoryResource device_mr not None,
        *,
        pinned_pool_properties = None,
        memory_limits = None,
        periodic_spill_check = 1e-3,
        CudaStreamPool stream_pool = None,
        statistics = None,
        spill_directory = None,
        memory_reserve_timeout = 0.1,
        allow_overbooking_by_default = True,
        max_reservation_events = 1_000_000,
        max_spill_events = 1_000_000,
    ):
        if max_reservation_events < 0:
            raise ValueError("max_reservation_events must not be negative")
        if max_spill_events < 0:
            raise ValueError("max_spill_events must not be negative")
        cdef unordered_map[MemoryType, int64_t] _mem_limits
        if memory_limits is not None:
            for mem_type, limit in memory_limits.items():
                _mem_limits[<MemoryType?>mem_type] = <int64_t>limit
        cdef optional[cpp_Duration] period
        if periodic_spill_check is not None:
            period = cpp_Duration(periodic_spill_check)

        # If None, create a default pool with 16 streams
        if stream_pool is None:
            stream_pool = CudaStreamPool(
                pool_size=16,
                flags=CudaStreamFlags.NON_BLOCKING,
            )
        self._stream_pool = stream_pool
        if statistics is None:
            statistics = Statistics(enable=False)

        # Keep statistics alive
        self._statistics = statistics
        # checked cast requires the GIL
        stats_handle = (<Statistics?>statistics)._handle

        # Keep the original Python memory resources alive while the C++
        # BufferResource holds resources derived from them. These anchors are
        # likely redundant: `any_device_resource(...)` deep-copies
        # the device MR into a self-sufficient owning any_resource, and
        # `cpp_PinnedMemoryResource` is copied by value into the C++ BR. Kept
        # defensively for now.
        # TODO: drop these once verified against pool/upstream-adaptor MRs.
        #       https://github.com/rapidsai/rapidsmpf/issues/1074
        self._device_mr = device_mr

        # The pinned resource is constructed internally by the C++
        # `BufferResource` from these properties. A None `pinned_pool_properties`
        # leaves the optional empty, disabling pinned host memory. Providing
        # properties on a system without pinned-host-memory support raises a
        # RuntimeError. A default constructed `cpp_PinnedPoolProperties` already
        # carries the C++ default NUMA node, so a `numa_id` of None keeps that default.
        cdef cpp_PinnedPoolProperties _props
        cdef optional[cpp_PinnedPoolProperties] cpp_pinned_pool
        if pinned_pool_properties is not None:
            _props.initial_pool_size = <size_t>pinned_pool_properties.initial_pool_size
            if pinned_pool_properties.max_pool_size is not None:
                _props.max_pool_size = <size_t>pinned_pool_properties.max_pool_size
            if pinned_pool_properties.numa_id is not None:
                _props.numa_id = <int>pinned_pool_properties.numa_id
            cpp_pinned_pool = _props
        cdef cpp_Duration cpp_memory_reserve_timeout = cpp_Duration(
            memory_reserve_timeout
        )
        cdef AllowOverbooking cpp_allow_overbooking = (
            AllowOverbooking.YES if allow_overbooking_by_default else AllowOverbooking.NO
        )
        cdef size_t cpp_max_reservation_events = <size_t>max_reservation_events
        cdef size_t cpp_max_spill_events = <size_t>max_spill_events
        cdef optional[cpp_path] cpp_spill_directory
        if spill_directory is not None:
            cpp_spill_directory = cpp_path(<string>os.fsencode(spill_directory))
        with nogil:
            # TODO: Replace this RMM pool with a cuda-python stream pool once a suitable
            # one is available with all the necessary CCCL interop.
            self._handle = cpp_BufferResource.create(
                any_device_resource(device_mr.get_mr()),
                cpp_pinned_pool,
                move(_mem_limits),
                period,
                make_shared[cpp_StreamPool](stream_pool.c_obj),
                stats_handle,
                cpp_spill_directory,
                cpp_memory_reserve_timeout,
                cpp_allow_overbooking,
                cpp_max_reservation_events,
                cpp_max_spill_events,
            )
        self.spill_manager = SpillManager._create(self)

    @classmethod
    def from_options(
        cls,
        DeviceMemoryResource mr not None,
        Options options not None,
        Statistics statistics=None,
    ):
        """
        Construct a BufferResource from configuration options.

        This factory method creates a BufferResource using configuration options to
        initialize all components. The supplied device memory resource is wrapped
        internally for allocation tracking — callers don't need to pre-wrap it.

        Parameters
        ----------
        mr
            A device-accessible RMM memory resource.
        options
            Configuration options.
        statistics
            The statistics instance to use. The caller is responsible for creating and
            owning this object. Defaults to ``Statistics.disabled()``.

        Returns
        -------
        A BufferResource instance configured according to the options.
        """
        if statistics is None:
            statistics = Statistics.disabled()

        # Derive the pinned pool configuration from the options; an empty optional
        # means pinned host memory is disabled.
        cdef optional[cpp_PinnedPoolProperties] props
        cdef unordered_map[MemoryType, int64_t] limits
        with nogil:
            props = pinned_pool_properties_from_options(options._handle)
            limits = cpp_memory_limits_from_options(options._handle, props)
        pinned_pool_properties = (
            create_pinned_pool_properties_from_cpp(props.value())
            if props.has_value() else None
        )
        memory_limits = {kv.first: kv.second for kv in limits}

        return cls(
            device_mr=mr,
            pinned_pool_properties=pinned_pool_properties,
            memory_limits=memory_limits,
            periodic_spill_check=periodic_spill_check_from_options(options),
            stream_pool=stream_pool_from_options(options),
            statistics=statistics,
            spill_directory=spill_dir_from_options(options),
            memory_reserve_timeout=memory_reserve_timeout_from_options(options),
            allow_overbooking_by_default=allow_overbooking_by_default_from_options(
                options
            ),
            max_reservation_events=max_reservation_events_from_options(options),
            max_spill_events=max_spill_events_from_options(options),
        )

    def __dealloc__(self):
        """
        Deallocate resource without holding the GIL.

        This is important to ensure owned resources, like the underlying C++
        `SpillManager` object is destroyed, ensuring any threads can be
        joined without risk of deadlocks if both thread compete for the GIL.
        """
        with nogil:
            self._handle.reset()

    cdef cpp_BufferResource* ptr(self):
        """
        A raw pointer to the underlying C++ `BufferResource`.

        Returns
        -------
            The raw pointer.
        """
        return self._handle.get()

    @property
    def stream_pool(self):
        """
        The stream pool associated with this buffer resource.

        Returns
        -------
        An RMM CudaStreamPool.
        """
        return self._stream_pool

    @property
    def device_mr(self):
        """
        The tracked device memory resource.

        Allocations made through this resource count against the ``BufferResource``
        memory limits and appear in its statistics.

        Returns
        -------
        The tracked device memory resource.
        """
        cdef optional[any_device_resource] mr
        with nogil:
            mr = make_any_device_resource(deref(self._handle).device_mr())
        return OwningDeviceMemoryResource._create(mr.value())

    cpdef RmmResourceAdaptor device_mr_adaptor(self):
        """
        The internal device memory resource adaptor with a back-reference installed.

        Returns a copyable ``RmmResourceAdaptor`` that holds shared ownership of this
        ``BufferResource``, keeping it alive for as long as the returned adaptor (or
        any copies of it) lives.

        This is the only way to obtain an ``RmmResourceAdaptor``; use it when you need
        to pass one to APIs that copy the adaptor, such as
        :meth:`~rapidsmpf.statistics.Statistics.memory_profiling` or
        :meth:`~rapidsmpf.statistics.Statistics.report`.

        Returns
        -------
        A back-ref'd ``RmmResourceAdaptor`` whose copies keep this ``BufferResource``
        alive.
        """
        return RmmResourceAdaptor._from_cpp(deref(self._handle).device_mr_adaptor())

    @property
    def host_mr(self):
        """
        The tracked memory resource used for pageable host memory allocations.

        The returned handle holds shared ownership of this ``BufferResource``,
        keeping it alive for as long as the handle (or any copy of it) lives.

        Returns
        -------
        The pageable host memory resource.
        """
        cdef optional[cpp_HostMemoryResource] mr
        with nogil:
            mr = cpp_br_host_mr(deref(self._handle))
        return HostMemoryResource.from_handle(mr.value())

    @property
    def pinned_mr(self):
        """
        The memory resource used for pinned host memory allocations.

        The returned handle holds shared ownership of this ``BufferResource``,
        keeping it alive for as long as the handle (or any copy of it) lives.

        Returns
        -------
        The pinned host memory resource, or None if pinned host allocations
        are disabled.
        """
        cdef optional[cpp_PinnedMemoryResource] opt
        with nogil:
            opt = deref(self._handle).try_pinned_mr()
        return PinnedMemoryResource.from_handle(opt) if opt.has_value() else None

    @property
    def spill_directory(self):
        """
        The directory owned by this buffer resource for disk spilling.

        This is a uniquely named subdirectory ``<spill_directory>/<pid>-XXXXXX``
        of the ``spill_directory`` given at construction.

        Returns
        -------
        The spill directory path, or None if disk spilling is disabled.
        """
        cdef shared_ptr[cpp_DiskResource] disk = deref(self._handle).disk_resource()
        if disk.get() == NULL:
            return None
        return pathlib.Path(os.fsdecode(deref(disk).directory().string()))

    @property
    def memory_reserve_timeout(self):
        """
        Progress timeout for memory reservation requests.

        Returns
        -------
        The timeout in seconds.
        """
        return deref(self._handle).memory_reserve_timeout().count()

    @property
    def allow_overbooking_by_default(self):
        """
        Overbooking policy for reservation requests that don't specify one.

        Returns
        -------
        True if such requests may overbook memory, otherwise False.
        """
        return (
            deref(self._handle).allow_overbooking_by_default()
            == AllowOverbooking.YES
        )

    @property
    def max_reservation_events(self):
        """
        Maximum number of reservation events retained between drains.

        Returns
        -------
        The maximum number of retained reservation events.
        """
        return deref(self._handle).max_reservation_events()

    @property
    def max_spill_events(self):
        """
        Maximum number of spill events retained between drains.

        Returns
        -------
        The maximum number of retained spill events.
        """
        return deref(self._handle).max_spill_events()

    def memory_available_for_reservation(self, MemoryType mem_type):
        """
        Get the memory available to a new reservation, in bytes.

        A snapshot of ``memory_available(mem_type)`` minus the outstanding
        reservations of that memory type. May be negative.

        Parameters
        ----------
        mem_type
            The memory type to query.

        Returns
        -------
        The memory available for reservation, in bytes.
        """
        cdef int64_t ret
        with nogil:
            ret = deref(self._handle).memory_available_for_reservation(mem_type)
        return ret

    def is_reservable(self, MemoryType mem_type):
        """
        Whether this buffer resource can reserve memory of the given type.

        ``DEVICE`` and ``HOST`` are always reservable, ``PINNED_HOST`` only when
        a pinned memory resource is available, and ``DISK`` only when a disk
        resource is available.

        Parameters
        ----------
        mem_type
            The memory type to query.

        Returns
        -------
        True if the memory type has a backing resource.
        """
        cdef bool_t ret
        with nogil:
            ret = deref(self._handle).is_reservable(mem_type)
        return ret

    def memory_available(self, MemoryType mem_type):
        """
        Get the current available memory of the specified memory type.
        """
        cdef int64_t ret
        with nogil:
            ret = deref(self._handle).memory_available(mem_type)
        return ret

    def memory_limit(self, MemoryType mem_type):
        """Get the configured byte limit for the specified memory type."""
        cdef int64_t ret
        with nogil:
            ret = deref(self._handle).memory_limit(mem_type)
        return ret

    def set_memory_limit(self, MemoryType mem_type, int64_t limit):
        """
        Set the byte limit for the specified memory type.

        The store is atomic, but readers (e.g. ``memory_available()`` and
        ``reserve()``) observe the limit and the allocation count independently.
        A concurrent ``set_memory_limit()`` call can change the limit between a
        caller's read of ``memory_available()`` and a subsequent allocation
        decision; callers that need a coherent view must serialize updates with
        higher-level synchronization.

        Parameters
        ----------
        mem_type
            The memory type whose limit is being updated.
        limit
            The new byte limit. Negative values are allowed; they make
            ``memory_available(mem_type)`` always negative and so trigger
            continuous spilling.
        """
        with nogil:
            deref(self._handle).set_memory_limit(mem_type, limit)

    def start_memory_event_recording(self):
        """
        Start a memory event recording session.

        Records reservation events and spill events. Recording serializes event
        appends on this buffer resource. Events are retained until recording is
        drained or stopped, at most ``max_reservation_events`` reservation events
        and ``max_spill_events`` spill events.
        """
        with nogil:
            deref(self._handle).start_memory_event_recording()

    def drain_memory_events(self):
        """
        Atomically return buffered events while keeping recording active.

        Returns
        -------
        A ``MemoryEventBatch`` with the recorded events.
        """
        cdef cpp_MemoryEventBatch batch
        with nogil:
            batch = deref(self._handle).drain_memory_events()
        return _memory_event_batch_from_cpp(batch)

    def drain_reservation_events(self):
        """
        Atomically drain buffered reservation events.

        Resets the reservation drop count. Recording stays active, and buffered
        spill events and their dropped-event count are unchanged. Releases may
        refer to reservations returned by an earlier drain in the same session.

        Returns
        -------
        ReservationEventBatch
            The buffered reservation events and their dropped-event count.
            An empty batch if recording is disabled.
        """
        cdef cpp_ReservationEventBatch batch
        with nogil:
            batch = deref(self._handle).drain_reservation_events()
        cdef ReservationEventBatch result = ReservationEventBatch.__new__(
            ReservationEventBatch
        )
        result.reservation_events = _reservation_events_from_cpp(
            batch.reservation_events
        )
        result.dropped_reservation_event_count = batch.dropped_reservation_event_count
        return result

    def drain_spill_events(self):
        """
        Atomically drain buffered spill and device unspill events.

        Resets the spill drop count.
        Recording stays active, and buffered reservation events and their
        dropped-event count are unchanged.

        Returns
        -------
        SpillEventBatch
            The buffered spill and device unspill events and their dropped-event
            count. An empty batch if recording is disabled.
        """
        cdef cpp_SpillEventBatch batch
        with nogil:
            batch = deref(self._handle).drain_spill_events()
        cdef SpillEventBatch result = SpillEventBatch.__new__(SpillEventBatch)
        result.spill_events = _spill_events_from_cpp(batch.spill_events)
        result.dropped_spill_event_count = batch.dropped_spill_event_count
        return result

    def stop_memory_event_recording(self):
        """Disable recording and return the final ``MemoryEventBatch``."""
        cdef cpp_MemoryEventBatch batch
        with nogil:
            batch = deref(self._handle).stop_memory_event_recording()
        return _memory_event_batch_from_cpp(batch)

    def reserve(
        self,
        MemoryType mem_type,
        size_t size,
        *,
        bool_t allow_overbooking,
        ReservationContext reservation_context=None,
    ):
        """
        Reserve an amount of the specified memory type.

        Creates a new reservation of the specified size and memory type to inform the
        system about upcoming buffer allocations.

        If overbooking is allowed, a reservation of the requested ``size`` is returned
        even if the memory is not currently available. In that case, the caller must
        guarantee that at least the overbooked amount of memory will be freed before
        the reservation is used.

        If overbooking is not allowed, a reservation of size zero is returned on
        failure.

        Parameters
        ----------
        mem_type
            The target memory type.
        size
            The number of bytes to reserve.
        allow_overbooking
            Whether overbooking is permitted.
        reservation_context
            Optional telemetry attribution token for the reservation.

        Returns
        -------
        A tuple (reservation, overbooked_bytes):
            - On success, the reservation's size equals ``size``.
            - On failure, the reservation's size equals zero (a zero-sized reservation
              never fails).
        """
        check_reservation_size(size)
        cdef pair[unique_ptr[cpp_MemoryReservation], size_t] ret
        cdef cpp_ReservationContext c_reservation_context = (
            unwrap_reservation_context(reservation_context)
        )
        with nogil:
            ret = cpp_br_reserve(
                self._handle,
                mem_type,
                size,
                allow_overbooking,
                c_reservation_context,
            )
        return MemoryReservation.from_handle(move(ret.first), self), ret.second

    def reserve_device_memory_and_spill(
        self,
        size_t size,
        *,
        bool_t allow_overbooking,
        ReservationContext reservation_context=None,
    ):
        """
        Reserve device memory and spill if necessary.

        Attempts to reserve the requested amount of device memory. If insufficient
        memory is available, spilling is triggered to free space. When overbooking
        is allowed, the reservation may succeed even if spilling was not sufficient
        to fully satisfy the request.

        Parameters
        ----------
        size
            The amount of memory to reserve.
        allow_overbooking
            Whether to allow overbooking. If false, ensures enough memory is freed
            to satisfy the reservation. If true, the reservation may succeed even
            if spilling was insufficient.
        reservation_context
            Optional telemetry attribution token for the reservation.

        Returns
        -------
        The resulting memory reservation.

        Raises
        ------
        ReservationError
            If overbooking is disabled and the buffer resource cannot free enough
            device memory through spilling to satisfy the request.
        """
        check_reservation_size(size)
        cdef unique_ptr[cpp_MemoryReservation] ret
        cdef cpp_ReservationContext c_reservation_context = (
            unwrap_reservation_context(reservation_context)
        )
        with nogil:
            ret = cpp_br_reserve_device_memory_and_spill(
                self._handle, size, allow_overbooking, c_reservation_context
            )
        return MemoryReservation.from_handle(move(ret), self)

    def reserve_or_fail(
        self,
        size_t size,
        list mem_types,
        *,
        ReservationContext reservation_context=None,
    ):
        """
        Make a memory reservation or fail based on the given order of memory types.

        Attempts to reserve memory by iterating over ``mem_types`` in the given order
        of preference. For each memory type, a reservation without overbooking is
        requested. If no memory type can satisfy the request, a ``RuntimeError`` is
        raised.

        Parameters
        ----------
        size
            The number of bytes to reserve.
        mem_types
            List of :class:`~.MemoryType` values specifying the order of preference
            in which memory types are tried.
        reservation_context
            Optional telemetry attribution token for the reservation.

        Returns
        -------
        A :class:`~.MemoryReservation` for the first memory type that could satisfy
        the request.

        Raises
        ------
        RuntimeError
            If no memory type in ``mem_types`` could satisfy the reservation.
        """
        check_reservation_size(size)
        cdef vector[MemoryType] cpp_mem_types
        for mt in mem_types:
            cpp_mem_types.push_back(<MemoryType?>mt)
        cdef unique_ptr[cpp_MemoryReservation] ret
        cdef cpp_ReservationContext c_reservation_context = (
            unwrap_reservation_context(reservation_context)
        )
        with nogil:
            ret = cpp_br_reserve_or_fail(
                self._handle, size, cpp_mem_types, c_reservation_context
            )
        return MemoryReservation.from_handle(move(ret), self)

    def release(self, MemoryReservation reservation not None, size_t size):
        """
        Consume a portion of the reserved memory.

        Reduces the remaining size of the reserved memory by the specified amount.

        Parameters
        ----------
        reservation
            The memory reservation to consume from.
        size
            The number of bytes to consume.

        Returns
        -------
        The remaining size of the reserved memory after consumption.

        Raises
        ------
        ReservationError
            If the released size exceeds the total reserved size.
        """
        cdef size_t ret
        with nogil:
            ret = deref(self._handle).release(deref(reservation._handle), size)
        return ret

    def make_buffer(self, size_t size, Stream stream not None, MemoryReservation reservation not None):
        """
        Allocate a buffer backed by the given memory reservation.

        Parameters
        ----------
        size
            Size of the buffer in bytes. Must not exceed the reservation size.
        stream
            CUDA stream to associate with the buffer.
        reservation
            Memory reservation that covers this allocation. The reservation's
            memory type determines whether the buffer is device or host backed.

        Returns
        -------
        A :class:`~rapidsmpf.memory.buffer.Buffer` of the requested size.

        Raises
        ------
        ValueError
            If ``size`` exceeds the reservation size.

        Notes
        -----
        The buffer is stream-ordered on ``stream``, for host memory types too, so
        a new host buffer may need its stream synchronized before host access
        (e.g. :meth:`~rapidsmpf.memory.buffer.Buffer.host_view`).
        """
        cdef unique_ptr[cpp_Buffer] handle
        with nogil:
            handle = move(
                deref(self._handle).make_buffer(
                    size, stream.view(), deref(reservation._handle)
                )
            )
        return Buffer.from_handle(move(handle), self, stream)

    @property
    def statistics(self):
        """
        Gets the statistics instance associated with this buffer resource.

        Returns
        -------
        The Statistics instance.
        """
        return self._statistics


cdef extern from "<rapidsmpf/memory/buffer_resource.hpp>" nogil:
    cdef int64_t cpp_device_limit_from_options \
        "rapidsmpf::device_limit_from_options"(
            cpp_Options options
        ) except +ex_handler

    cdef unordered_map[MemoryType, int64_t] cpp_memory_limits_from_options \
        "rapidsmpf::memory_limits_from_options"(
            cpp_Options options,
            const optional[cpp_PinnedPoolProperties]& pinned_pool_properties,
        ) except +ex_handler

    cdef optional[cpp_Duration] cpp_periodic_spill_check_from_options \
        "rapidsmpf::periodic_spill_check_from_options"(
            cpp_Options options
        ) except +ex_handler

    cdef cpp_Duration cpp_memory_reserve_timeout_from_options \
        "rapidsmpf::memory_reserve_timeout_from_options"(
            cpp_Options options
        ) except +ex_handler

    cdef AllowOverbooking cpp_allow_overbooking_by_default_from_options \
        "rapidsmpf::allow_overbooking_by_default_from_options"(
            cpp_Options options
        ) except +ex_handler

    cdef size_t cpp_max_reservation_events_from_options \
        "rapidsmpf::max_reservation_events_from_options"(
            cpp_Options options
        ) except +ex_handler

    cdef size_t cpp_max_spill_events_from_options \
        "rapidsmpf::max_spill_events_from_options"(
            cpp_Options options
        ) except +ex_handler


cdef extern from "<rapidsmpf/disk/disk_resource.hpp>" nogil:
    cdef optional[cpp_path] cpp_spill_dir_from_options \
        "rapidsmpf::spill_dir_from_options"(
            cpp_Options options
        ) except +ex_handler


cdef extern from "<rapidsmpf/memory/host_memory_resource.hpp>" nogil:
    cdef optional[int64_t] cpp_host_limit_from_options \
        "rapidsmpf::host_limit_from_options"(
            cpp_Options options
        ) except +ex_handler


def device_limit_from_options(Options options not None):
    """
    Get the ``spill_device_limit`` parameter from configuration options.

    Reads the ``spill_device_limit`` option, falling back to 80% of total device
    memory when unset.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    int
        The device memory limit in bytes.
    """
    cdef int64_t ret
    with nogil:
        ret = cpp_device_limit_from_options(options._handle)
    return ret


def host_limit_from_options(Options options not None):
    """
    Get the ``spill_host_limit`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    int or None
        The pageable-host limit in bytes, or ``None`` when disabled (unbounded).

    Raises
    ------
    ValueError
        If the limit resolves to zero.
    """
    cdef optional[int64_t] ret
    with nogil:
        ret = cpp_host_limit_from_options(options._handle)
    return ret.value() if ret.has_value() else None


def periodic_spill_check_from_options(Options options not None):
    """
    Get the ``periodic_spill_check`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    The duration of the pause between spill checks in seconds, or ``None`` if
    periodic spill checks are disabled.
    """
    cdef optional[cpp_Duration] ret
    with nogil:
        ret = cpp_periodic_spill_check_from_options(options._handle)
    return ret.value().count() if ret.has_value() else None


def memory_reserve_timeout_from_options(Options options not None):
    """
    Get the ``memory_reserve_timeout`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    The progress timeout for memory reservation requests, in seconds.
    """
    cdef cpp_Duration ret
    with nogil:
        ret = cpp_memory_reserve_timeout_from_options(options._handle)
    return ret.count()


def allow_overbooking_by_default_from_options(Options options not None):
    """
    Get the ``allow_overbooking_by_default`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    True if reservation requests that don't specify an overbooking policy may
    overbook memory, otherwise False.
    """
    cdef AllowOverbooking ret
    with nogil:
        ret = cpp_allow_overbooking_by_default_from_options(options._handle)
    return ret == AllowOverbooking.YES


def max_reservation_events_from_options(Options options not None):
    """
    Get the ``max_reservation_events`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    The maximum number of reservation events retained between drains.

    Raises
    ------
    ValueError
        If the value is negative or cannot be parsed.
    """
    cdef size_t ret
    with nogil:
        ret = cpp_max_reservation_events_from_options(options._handle)
    return ret


def max_spill_events_from_options(Options options not None):
    """
    Get the ``max_spill_events`` parameter from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    The maximum number of spill events retained between drains.

    Raises
    ------
    ValueError
        If the value is negative or cannot be parsed.
    """
    cdef size_t ret
    with nogil:
        ret = cpp_max_spill_events_from_options(options._handle)
    return ret


def spill_dir_from_options(Options options not None):
    """
    Get the ``disk_spill_dir`` parameter from configuration options.

    Disabled values (e.g. ``"false"`` or ``"none"``) and an unset option
    yield None.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    The configured spill directory, or None if disk spilling is disabled.

    Raises
    ------
    ValueError
        If the option is whitespace-only.
    """
    cdef optional[cpp_path] ret
    with nogil:
        ret = cpp_spill_dir_from_options(options._handle)
    return (
        pathlib.Path(os.fsdecode(ret.value().string())) if ret.has_value() else None
    )


def stream_pool_from_options(Options options not None):
    """
    Create a new CUDA stream pool from configuration options.

    Parameters
    ----------
    options
        Configuration options.

    Returns
    -------
    Pool of CUDA streams used throughout RapidsMPF for operations that do not take
    an explicit CUDA stream.
    """
    cdef int pool_size = options.get(
        "num_streams",
        return_type=int,
        factory=int,
    )
    if pool_size < 1:
        raise ValueError(
            "the `num_streams` options must be greater than 0"
        )
    return CudaStreamPool(
        pool_size=pool_size,
        flags=CudaStreamFlags.NON_BLOCKING,
    )


cdef class OwningDeviceMemoryResource(DeviceMemoryResource):
    """
    Owning ``DeviceMemoryResource``.

    Useful for exposing device memory resources to Python in a form that is
    compatible with cuDF/RMM APIs while preserving ownership semantics.

    Notes
    -----
    RMM does not currently provide an equivalent owning wrapper. If one is
    added in the future, this class can likely be replaced by the
    RMM-provided implementation.
    """
    @staticmethod
    cdef OwningDeviceMemoryResource _create(
        any_device_resource resource,
    ):
        cdef OwningDeviceMemoryResource self = (
            OwningDeviceMemoryResource.__new__(OwningDeviceMemoryResource)
        )
        # Owning storage for the underlying CCCL resource. The base class's
        # `c_ref` is a non-owning view into `c_obj`.
        self.c_obj = resource
        self.c_ref = cpp_make_device_async_resource_ref_from_any(self.c_obj)
        return self
