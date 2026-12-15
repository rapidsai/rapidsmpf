# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython.operator cimport dereference as deref
from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint64_t
from libcpp cimport bool as bool_t

from rapidsmpf._detail.exception_handling cimport (
    CppExcept, ex_handler, throw_py_as_cpp_exception,
    translate_py_to_cpp_exception)
from rapidsmpf.memory.buffer cimport MemoryType
from rapidsmpf.memory.buffer_resource cimport (BufferResource, SpillCause,
                                               SpillRecorder, cpp_SpillCause,
                                               cpp_SpillRecorder)

import weakref


cdef object _call_python_spill_function(
    object func,
    size_t amount,
    const cpp_SpillRecorder& cpp_recorder,
):
    """Call ``func(amount, recorder)``, invalidating the recorder when it returns."""
    cdef SpillRecorder recorder = SpillRecorder.from_cpp(cpp_recorder)
    try:
        return func(amount, recorder)
    finally:
        recorder._recorder = NULL


cdef size_t cython_invoke_python_spill_function(
    void* py_spill_function,
    size_t amount,
    const cpp_SpillRecorder& recorder,
) noexcept nogil:
    """
    Invokes a Python spill function from C++ in a Cython-safe manner.

    This function calls a Python spill function while ensuring proper exception
    handling. If a Python exception occurs, it is translated into a corresponding
    C++ exception.

    Notice, we use the `noexcept` keyword to make sure Cython doesn't translate the
    C++ function back into a Python function.

    Parameters
    ----------
    py_spill_function
        A pointer to a Python callable that implements a spill function.
    amount
        The amount of memory (in bytes) to be spilled.
    recorder
        The C++ spill recorder for this request.

    Returns
    -------
    The amount of memory actually spilled, as returned by the Python function.

    Raises
    ------
    Converts Python exceptions to C++ exceptions using `throw_py_as_cpp_exception`.
    """
    cdef CppExcept err
    with gil:
        try:
            return _call_python_spill_function(
                <object?>py_spill_function, amount, recorder
            )
        except BaseException as e:
            err = translate_py_to_cpp_exception(e)
    throw_py_as_cpp_exception(err)

# To run a Python spill function in C++ with catchable exceptions, we use this function
# to create a lambda function that uses `cython_invoke_python_spill_function` to run
# the Python. The returned lambda function can then be given to the C++ SpillManager.
# Python spill functions only take an amount and a recorder, so they are only called
# for DEVICE memory and spill nothing for other memory types.
cdef extern from *:
    """
    template<typename T1, typename T2>
    rapidsmpf::SpillManager::SpillFunction cython_to_cpp_closure_lambda(
        T1 wrapper, T2 py_spill_function
    ) {
        return [wrapper, py_spill_function](
            std::size_t amount,
            rapidsmpf::MemoryType mem_type,
            rapidsmpf::SpillRecorder const& recorder
        ) -> std::size_t {
            return mem_type == rapidsmpf::MemoryType::DEVICE
                       ? wrapper(py_spill_function, amount, recorder)
                       : 0;
        };
    }
    """
    cpp_SpillFunction cython_to_cpp_closure_lambda(
         size_t (*wrapper)(
             void *,
             size_t,
             const cpp_SpillRecorder&,
         ),
         void *py_spill_function
    ) except +ex_handler nogil

cdef class SpillManager:
    """
    Class manages memory spilling to free up device memory when needed.

    The SpillManager is responsible for registering, prioritizing, and executing
    spill functions to ensure efficient memory management.
    """
    def __init__(self):
        raise TypeError("Please get a `SpillManager` from a buffer resource instance")

    def __dealloc__(self):
        """
        Deallocate resource without holding the GIL.

        This is important to ensure owned resources, like the underlying C++
        `SpillManager` object is destroyed, ensuring any threads can be
        joined without risk of deadlocks if both thread compete for the GIL.
        """
        with nogil:
            self._handle = NULL

    @classmethod
    def _create(cls, BufferResource br not None):
        """Construct a SpillManager associated the specified buffer resource.

        This shouldn't be used directly instead use `BufferResource.spill_manage)`.

        Parameters
        ----------
        br
            The associated buffer resource.

        Returns
        -------
        The new spill manager instance.
        """
        cdef SpillManager ret = cls.__new__(cls)
        with nogil:
            ret._handle = &(deref(br._handle).spill_manager())
        ret._br = weakref.ref(br)
        ret._spill_functions = {}
        return ret

    def _valid_buffer_resource(self):
        """Raise if the buffer resource has been deleted."""
        if self._br() is None:
            raise ValueError("The BufferResource must outlive the spill manager")

    def add_spill_function(self, func, int priority):
        """
        Adds a spill function with a given priority to the spill manager.

        The spill function is prioritized according to the specified priority value.

        Parameters
        ----------
        func
            The spill function to be added. It is called as ``func(amount, recorder)``
            with the requested number of bytes and the ``SpillRecorder`` of the spill
            request, and only for ``MemoryType.DEVICE``. It passes ``recorder`` to the
            containers it spills from, so that their spills are attributed to the
            request, and returns the number of bytes spilled.
        priority
            The priority level of the spill function (higher values indicate higher
            priority).

        Returns
        -------
        The ID assigned to the newly added spill function.
        """
        self._valid_buffer_resource()
        cdef size_t func_id
        with nogil:
            func_id = deref(self._handle).add_spill_function(
                cython_to_cpp_closure_lambda(
                    cython_invoke_python_spill_function, <void *>func
                ),
                priority
            )
        self._spill_functions[func_id] = func
        return func_id

    def remove_spill_function(self, int function_id):
        """
        Removes a spill function from the spill manager.

        This method unregisters the spill function associated with the given ID and
        removes it from the priority list. If no more spill functions remain, the
        periodic spill thread is paused.

        Parameters
        ----------
        The ID of the spill function to be removed.
        """
        self._valid_buffer_resource()
        with nogil:
            deref(self._handle).remove_spill_function(function_id)
        del self._spill_functions[function_id]

    def spill(
        self,
        size_t amount,
        mem_type=None,
        *,
        SpillCause cause=None,
    ):
        """
        Initiates spilling to free up a specified amount of memory.

        This method iterates through registered spill functions in priority order,
        invoking them until at least the requested amount of memory has been spilled
        or no more spilling is possible. Must not be called from a spill function,
        which would deadlock on the spill lock.

        Parameters
        ----------
        amount
            The amount of memory (in bytes) to spill.
        mem_type
            The memory type to spill from, ``MemoryType.DEVICE`` if not given.
        cause
            Attribution recorded with every move this request makes. If ``None``,
            the reason is unknown and the trigger is unattributed.

        Raises
        ------
        ValueError
            If ``mem_type`` cannot be spilled, e.g. ``MemoryType.DISK``.

        Returns
        -------
        The actual amount of memory spilled (in bytes), which may be more, less,
        or equal to the requested amount.
        """
        self._valid_buffer_resource()
        cdef MemoryType mt = (
            MemoryType.DEVICE if mem_type is None else <MemoryType?>mem_type
        )
        cdef cpp_SpillCause cpp_cause
        if cause is not None:
            cpp_cause = cause._cause
        cdef size_t ret
        with nogil:
            ret = deref(self._handle).spill(amount, mt, cpp_cause)
        return ret

    def spill_to_make_headroom(
        self,
        int64_t headroom = 0,
        mem_type=None,
        *,
        SpillCause cause = None,
    ):
        """
        Spill until ``headroom`` bytes of ``mem_type`` are available for reservation.

        Waits for any spill that is already running and then reads the deficit
        under the spill lock, so memory freed by that spill is not spilled again.
        Spill functions are called in priority order until the headroom is
        available or no more spilling is possible. Must not be called from a spill
        function, which would deadlock on the spill lock.

        Parameters
        ----------
        headroom
            The target headroom in bytes. A negative headroom spills only once the
            memory available for reservation drops below ``headroom``.
        mem_type
            The memory type to make headroom in, ``MemoryType.DEVICE`` if not given.
        cause
            Attribution recorded with every move this request makes. If ``None``,
            the reason is unknown and the trigger is unattributed.

        Returns
        -------
        A tuple ``(deficit, spilled)``. ``deficit`` is how far the memory available
        for reservation fell short of ``headroom``, read under the spill lock, and
        zero when the headroom was already available. ``spilled`` is what was
        spilled towards it, which may be less than ``deficit`` if there was too
        little spillable data, or more, since data is spilled in whole buffers.

        Raises
        ------
        ValueError
            If ``mem_type`` cannot be spilled, e.g. ``MemoryType.DISK``, or if the
            buffer resource has been deleted.
        """
        self._valid_buffer_resource()
        cdef MemoryType mt = (
            MemoryType.DEVICE if mem_type is None else <MemoryType?>mem_type
        )
        cdef cpp_SpillCause cpp_cause
        if cause is not None:
            cpp_cause = cause._cause
        cdef cpp_HeadroomResult ret
        with nogil:
            ret = deref(self._handle).spill_to_make_headroom(headroom, mt, cpp_cause)
        return (ret.deficit, ret.spilled)

    def spilling_now(self, MemoryType mem_type):
        """
        Whether a spill that frees ``mem_type`` is executing right now.

        Spills freeing other memory types are not counted. Does not block on any
        lock, so it may be called from inside a spill function.

        Parameters
        ----------
        mem_type
            The memory type being freed.

        Returns
        -------
        True while at least one spill of ``mem_type`` is running.

        Raises
        ------
        ValueError
            If the buffer resource has been deleted.
        """
        self._valid_buffer_resource()
        cdef bool_t ret
        with nogil:
            ret = deref(self._handle).spilling_now(mem_type)
        return ret

    def spill_generation(self, MemoryType mem_type):
        """
        Number of spills freeing ``mem_type`` that have completed.

        Increments once per spill request that asked for a non-zero amount, after
        its spill functions have returned or raised, also when nothing was spilled.
        Spill requests include ``spill()``, ``spill_to_make_headroom()`` and the
        headroom spills of the periodic spill thread. For headroom requests, the
        amount is the deficit. Does not block on any lock.
        Always ``0`` for a memory type that cannot be spilled, such as
        ``MemoryType.DISK``.

        Parameters
        ----------
        mem_type
            The memory type being freed.

        Returns
        -------
        A monotonically increasing count.

        Raises
        ------
        ValueError
            If the buffer resource has been deleted.
        """
        self._valid_buffer_resource()
        cdef uint64_t ret
        with nogil:
            ret = deref(self._handle).spill_generation(mem_type)
        return ret
