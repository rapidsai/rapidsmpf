# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cdef extern from "<rapidsmpf/streaming/experimental/graph.hpp>" nogil:
    cpdef enum class MetadataMode "rapidsmpf::streaming::experimental::metadata_mode":
        NO_MESSAGES
        MESSAGE_BEFORE

    cpdef enum class InputProgress "rapidsmpf::streaming::experimental::input_progress":
        UNSPECIFIED
        CHUNKWISE
        DRAIN_FIRST
