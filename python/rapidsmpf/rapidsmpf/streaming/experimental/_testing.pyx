# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private native actors for testing builder-managed channel lifecycle."""

from libcpp.memory cimport make_unique, shared_ptr

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.streaming.core.actor cimport CppActor, cpp_Actor
from rapidsmpf.streaming.core.channel cimport Channel, cpp_Channel


cdef extern from * nogil:
    """
    #include <rapidsmpf/streaming/core/channel.hpp>
    #include <stdexcept>
    namespace {
    rapidsmpf::streaming::Actor raw_actor(
        std::shared_ptr<rapidsmpf::streaming::Channel> input, bool fail) {
        if (input) {
            auto metadata = co_await input->receive_metadata();
            if (!metadata.empty()) {
                throw std::runtime_error("Expected no native test metadata");
            }
            // This must be released by the graph when a disconnected peer fails.
            auto message = co_await input->receive();
            if (!message.empty()) {
                throw std::runtime_error("Expected an empty native test input");
            }
        }
        if (fail) { throw std::runtime_error("Native test actor failed"); }
        // Intentionally no channel completion: the binding owns that lifecycle.
        co_return;
    }
    }
    """
    cpp_Actor raw_actor(shared_ptr[cpp_Channel], bint) except +ex_handler


def _native_actor(io, *, fail=False, wait=False):
    """Return a native empty source, waiting sink, or failing actor without cleanup."""
    cdef shared_ptr[cpp_Channel] input
    if io.inputs:
        input = (<Channel>io.inputs[0])._handle
    elif wait:
        input = (<Channel>io.outputs[0])._handle
    return CppActor.from_handle(make_unique[cpp_Actor](raw_actor(input, fail)), io)
