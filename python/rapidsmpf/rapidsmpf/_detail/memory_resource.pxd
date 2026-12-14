# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from rmm.librmm.memory_resource cimport any_device_resource

from rapidsmpf._detail.exception_handling cimport ex_handler


cdef extern from * nogil:
    """
    #include <cuda/memory_resource>
    #include <optional>

    struct rapidsmpf_device_resource_ref {
        std::optional<cuda::mr::device_resource_ref> ref;

        rapidsmpf_device_resource_ref() noexcept = default;

        template <typename T>
        rapidsmpf_device_resource_ref(T const& r) noexcept
          : ref(static_cast<cuda::mr::device_resource_ref>(r)) {}

        operator cuda::mr::device_resource_ref() const noexcept {
            return ref.value();
        }
    };

    inline cuda::mr::any_device_resource rapidsmpf_make_any_device_resource(
        rapidsmpf_device_resource_ref const& r) {
        return cuda::mr::any_device_resource(
            static_cast<cuda::mr::device_resource_ref>(r));
    }
    """
    cdef cppclass device_resource_ref "rapidsmpf_device_resource_ref":
        device_resource_ref() noexcept

    any_device_resource make_any_device_resource \
        "rapidsmpf_make_any_device_resource"(device_resource_ref) except +ex_handler
