# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stddef cimport size_t
from libc.stdint cimport int64_t, uint64_t
from libcpp cimport bool as bool_t
from libcpp.memory cimport shared_ptr

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.memory.buffer cimport MemoryType
from rapidsmpf.memory.buffer_resource cimport cpp_SpillCause


cdef extern from "<rapidsmpf/memory/spill_manager.hpp>" nogil:
    cdef cppclass cpp_SpillFunction "rapidsmpf::SpillManager::SpillFunction":
        pass

    cdef struct cpp_HeadroomResult "rapidsmpf::SpillManager::HeadroomResult":
        size_t deficit
        size_t spilled

    cdef cppclass cpp_SpillManager "rapidsmpf::SpillManager":
        size_t add_spill_function(
            cpp_SpillFunction spill_function, int priority
        ) except +ex_handler
        void remove_spill_function(
            size_t function_id
        ) except +ex_handler
        size_t spill(
            size_t amount, MemoryType mem_type, cpp_SpillCause cause
        ) except +ex_handler
        cpp_HeadroomResult spill_to_make_headroom(
            int64_t headroom, MemoryType mem_type, cpp_SpillCause cause
        ) except +ex_handler
        bool_t spilling_now(MemoryType mem_type) noexcept
        uint64_t spill_generation(MemoryType mem_type) noexcept


cdef class SpillManager:
    cdef cpp_SpillManager *_handle
    cdef object _br
    cdef dict _spill_functions
