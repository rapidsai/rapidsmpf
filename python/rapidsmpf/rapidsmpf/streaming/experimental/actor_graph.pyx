# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental payload-independent actor specifications and graph construction."""

from cython.operator cimport dereference as deref
from libc.stddef cimport size_t
from libc.stdint cimport int32_t
from libcpp cimport bool as cpp_bool
from libcpp.memory cimport make_shared, make_unique, shared_ptr, unique_ptr
from libcpp.set cimport set as cpp_set
from libcpp.utility cimport move
from libcpp.vector cimport vector

from collections.abc import Coroutine

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.streaming.core.actor cimport CppActor, cpp_Actor
from rapidsmpf.streaming.core.channel cimport Channel, cpp_Channel
from rapidsmpf.streaming.core.context cimport Context, cpp_Context

from rapidsmpf.streaming.core.actor import run_actor_network
from rapidsmpf.streaming.core.cancellation import shutdown_channels
from rapidsmpf.streaming.core.fanout import FanoutPolicy, fanout


cdef extern from "<rapidsmpf/streaming/experimental/graph.hpp>" nogil:
    cdef cppclass cpp_requirements "rapidsmpf::streaming::experimental::actor_requirements":
        size_t collective_id_count
        cpp_set[MetadataMode] metadata
        InputProgress progress

    cdef cppclass cpp_reference "rapidsmpf::streaming::experimental::data_reference":
        size_t actor_index()

    cdef cppclass cpp_ports "rapidsmpf::streaming::experimental::actor_ports":
        vector[shared_ptr[cpp_Channel]] inputs
        shared_ptr[cpp_Channel] output
        vector[int32_t] collective_ids

    cdef cppclass cpp_fanout "rapidsmpf::streaming::experimental::fanout_ports":
        shared_ptr[cpp_Channel] input
        vector[shared_ptr[cpp_Channel]] outputs
        cpp_bool bounded
        size_t producer_index

    cdef cppclass cpp_connections "rapidsmpf::streaming::experimental::graph_connections":
        vector[cpp_ports] actors
        vector[cpp_fanout] fanouts
        vector[shared_ptr[cpp_Channel]] channels

    cdef cppclass cpp_actor_io "rapidsmpf::streaming::experimental::actor_io":
        shared_ptr[cpp_Context] context
        vector[shared_ptr[cpp_Channel]] inputs
        vector[shared_ptr[cpp_Channel]] outputs
        MetadataMode metadata

    cdef cppclass cpp_execution_state "rapidsmpf::streaming::experimental::detail::actor_execution_state":
        cpp_execution_state(vector[shared_ptr[cpp_Channel]]) except +ex_handler

    cpp_Actor complete_bound_actor "rapidsmpf::streaming::experimental::detail::complete_bound_actor"(
        cpp_Actor, cpp_actor_io, shared_ptr[cpp_execution_state]
    ) except +ex_handler

    cdef cppclass cpp_plan "rapidsmpf::streaming::experimental::graph_plan":
        cpp_connections wire(const cpp_Context&) except +ex_handler

    void run_native "rapidsmpf::streaming::run_actor_network"(vector[cpp_Actor]) except +ex_handler

    cdef cppclass cpp_builder "rapidsmpf::streaming::experimental::actor_graph_builder":
        pass

cdef extern from * nogil:
    """
    #include <rapidsmpf/streaming/experimental/graph.hpp>
    namespace {
    namespace graph = rapidsmpf::streaming::experimental;
    auto add_graph_actor(graph::actor_graph_builder& builder,
                         std::vector<graph::data_reference const*> const& inputs,
                         std::size_t outputs, graph::actor_requirements requirements) {
        return std::make_unique<graph::data_reference>(builder.add(inputs, outputs, requirements));
    }
    auto freeze_graph(graph::actor_graph_builder& builder, std::vector<rapidsmpf::OpID> ids,
                      graph::metadata_mode mode) {
        return std::unique_ptr<graph::graph_plan>{new graph::graph_plan(builder.build(
            [ids = std::move(ids)](auto counts) mutable {
                std::size_t needed{};
                for (auto count : counts) { needed += count; }
                RAPIDSMPF_EXPECTS(needed <= ids.size(), "Not enough collective IDs",
                                 std::invalid_argument);
                ids.resize(needed);
                return graph::collective_ids{std::move(ids), {}};
            }, mode))};
    }
    void close_graph_channels(std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> channels) {
        for (auto& channel : channels) { coro::sync_wait(channel->shutdown()); }
    }
    }
    """
    unique_ptr[cpp_reference] add_graph_actor(
        cpp_builder&, const vector[const cpp_reference*]&, size_t, cpp_requirements
    ) except +ex_handler
    unique_ptr[cpp_plan] freeze_graph(
        cpp_builder&, vector[int32_t], MetadataMode
    ) except +ex_handler

    void close_graph_channels(vector[shared_ptr[cpp_Channel]]) except +ex_handler


cdef object _complete_native(CppActor actor, io, shared_ptr[cpp_execution_state] state,
                             owner):
    cdef cpp_actor_io native_io
    cdef Channel channel
    cdef unique_ptr[cpp_Actor] handle = actor.release_handle()
    native_io.context = (<Context?>io.context)._handle
    native_io.metadata = io.metadata_mode
    for channel in io.inputs:
        native_io.inputs.push_back(channel._handle)
    for channel in io.outputs:
        native_io.outputs.push_back(channel._handle)
    return CppActor.from_handle(make_unique[cpp_Actor](complete_bound_actor(
        move(deref(handle)), move(native_io), state,
    )), (actor, owner, io))


cdef shared_ptr[cpp_execution_state] _standalone_state(io):
    cdef vector[shared_ptr[cpp_Channel]] channels
    cdef Channel channel
    for channel in (*io.inputs, *io.outputs):
        channels.push_back(channel._handle)
    return make_shared[cpp_execution_state](move(channels))


def supports_metadata(support, mode):
    """Return whether a declared actor supports a channel metadata protocol."""
    modes = frozenset(MetadataMode(value) for value in support)
    return MetadataMode(mode) in modes


class ActorIO:
    """Input and output channels with borrowed execution resources for a payload-independent actor.

    ``receive`` and ``send`` transfer Messages. Actors handle metadata directly on
    their channels according to ``metadata_mode``. Collective IDs remain reserved
    by the caller until execution finishes.
    """

    def __init__(self, context, inputs, outputs, collective_ids=(),
                 metadata_mode=MetadataMode.NO_MESSAGES):
        self.context = context
        self.inputs = tuple(inputs)
        self.outputs = tuple(outputs)
        self.collective_ids = tuple(collective_ids)
        self.metadata_mode = MetadataMode(metadata_mode)

    @property
    def output(self):
        """Return the sole output, or None for a sink. Reject multiple outputs."""
        if len(self.outputs) > 1:
            raise ValueError("Actor has multiple outputs; use io.outputs")
        return self.outputs[0] if self.outputs else None

    async def receive(self, port=0):
        """Receive a Message from an ordered input channel, or None at EOF."""
        return await self.inputs[port].recv(self.context)

    async def send(self, message):
        """Transfer a Message to the output and report whether it remains open."""
        if self.output is None:
            raise ValueError("Actor has no output channel")
        return await self.output.send(self.context, message)


class ActorSpec:
    """Declare an actor independently of graph construction.

    ``execute(io)`` returns a coroutine or CppActor. ``bind`` also works with channels
    connected by an embedding system. A spec declares capabilities and does not add
    metadata messages or implement their application-specific interpretation.
    Supported metadata modes are captured as an immutable explicit set, so adding
    a mode does not silently expand an existing actor's capabilities.
    Progress guarantees cover initial metadata and EOF, including dependencies on
    other branches and ranks. Leave progress unspecified unless guaranteed.
    """

    def __init__(self, execute, *, inputs, outputs=1, collective_id_count=0,
                 metadata=(MetadataMode.NO_MESSAGES,),
                 progress=InputProgress.UNSPECIFIED):
        if not callable(execute):
            raise TypeError("Actor execute must be callable")
        if not isinstance(inputs, int) or inputs < 0:
            raise ValueError("Actor input count must be a nonnegative integer")
        if not isinstance(outputs, int) or outputs < 0:
            raise ValueError("Actor output count must be a nonnegative integer")
        if not isinstance(collective_id_count, int) or collective_id_count < 0:
            raise ValueError("Collective ID count must be a nonnegative integer")
        self.execute = execute
        self.inputs = inputs
        self.outputs = outputs
        self.collective_id_count = collective_id_count
        self.metadata = frozenset(MetadataMode(mode) for mode in metadata)
        self.progress = InputProgress(progress)
        self._sealed = True

    def __setattr__(self, name, value):
        if getattr(self, "_sealed", False):
            raise AttributeError("Actor specifications are immutable")
        object.__setattr__(self, name, value)

    def bind(self, io):
        """Bind channels and manage actor completion and channel shutdown."""
        actor = self._bind(io)
        if isinstance(actor, CppActor):
            return _complete_native(actor, io, _standalone_state(io), self)
        if not isinstance(actor, Coroutine):
            raise TypeError("Actor factory must return a coroutine or CppActor")
        return _run_python_actor(
            io.context, actor, io.inputs, io.outputs, io.metadata_mode,
        )

    def _bind(self, io):
        """Validate channels and create the raw actor for graph assembly."""
        if self.progress != InputProgress.UNSPECIFIED and self.inputs != 1:
            raise ValueError("Declared input progress requires exactly one input")
        if self.progress == InputProgress.CHUNKWISE and self.outputs != 1:
            raise ValueError("Chunkwise progress needs exactly one output")
        if len(io.inputs) != self.inputs or len(io.outputs) != self.outputs:
            raise ValueError("Channels do not match the actor specification")
        if len(io.collective_ids) != self.collective_id_count:
            raise ValueError("Collective IDs do not match the actor specification")
        if not supports_metadata(self.metadata, io.metadata_mode):
            raise ValueError("Actor needs a metadata policy compatible with the graph")
        return self.execute(io)


cdef class DataReference:
    """A copyable reference to an output belonging to one builder."""
    cdef unique_ptr[cpp_reference] _handle

    def __init__(self):
        raise TypeError("Use ActorGraphBuilder.add() to create a data reference")

    @property
    def actor_index(self):
        """Return the producing actor's index within its builder."""
        return self._handle.get()[0].actor_index()


cdef class _CoroutineOwner:
    cdef object actor

    def __cinit__(self, actor):
        self.actor = actor

    cdef close(self):
        actor, self.actor = self.actor, None
        if actor is not None:
            actor.close()

    def __dealloc__(self):
        self.close()


def _run_python_actor(context, actor, inputs, outputs, metadata_mode=None,
                      graph_channels=()):
    return _execute_python_actor(context, _CoroutineOwner(actor), inputs, outputs,
                                 metadata_mode, graph_channels)


async def _execute_python_actor(context, _CoroutineOwner owner, inputs, outputs,
                                metadata_mode, graph_channels):
    try:
        if metadata_mode == MetadataMode.NO_MESSAGES:
            for channel in (*inputs, *outputs):
                await channel.shutdown_metadata(context)
        await owner.actor
        await shutdown_channels(context, *inputs)
        for channel in outputs:
            await channel.drain(context)
    except BaseException:
        await shutdown_channels(context, *graph_channels)
        raise
    finally:
        try:
            await shutdown_channels(context, *inputs, *outputs)
        finally:
            owner.close()


cdef class ActorGraph:
    """A single-use graph instantiated against a caller-owned Context."""
    cdef unique_ptr[cpp_plan] _handle
    cdef tuple _factories
    cdef MetadataMode _metadata_mode
    cdef object _fanout_factory

    def __init__(self):
        raise TypeError("Use ActorGraphBuilder.build() to create a graph")

    def instantiate(self, Context context not None):
        """Bind actors for the existing runner, consuming this graph once."""
        cdef unique_ptr[cpp_plan] handle
        cdef cpp_connections wiring
        cdef size_t j
        cdef shared_ptr[cpp_execution_state] state
        if not self._handle:
            raise ValueError("Graph has already been instantiated")
        handle = move(self._handle)
        with nogil:
            wiring = handle.get()[0].wire(context._handle.get()[0])
        if (wiring.fanouts.size()
                and self._metadata_mode != MetadataMode.NO_MESSAGES
                and self._fanout_factory is None):
            raise ValueError(
                "Metadata-first shared outputs require a metadata-aware fanout_factory"
            )
        state = make_shared[cpp_execution_state](wiring.channels)
        graph_channels = tuple(Channel.from_handle(wiring.channels[j])
                               for j in range(wiring.channels.size()))
        bound = []
        actors = []
        try:
            for i, factory in enumerate(self._factories):
                inputs = tuple(Channel.from_handle(wiring.actors[i].inputs[j])
                               for j in range(wiring.actors[i].inputs.size()))
                output = (Channel.from_handle(wiring.actors[i].output)
                          if wiring.actors[i].output else None)
                ids = tuple(wiring.actors[i].collective_ids)
                io = ActorIO(context, inputs, (output,) if output is not None else (),
                             ids, self._metadata_mode)
                actor = factory._bind(io)
                if not isinstance(actor, (CppActor, Coroutine)):
                    raise TypeError("Actor factory must return a coroutine or CppActor")
                bound.append((actor, io))
            for i in range(wiring.fanouts.size()):
                input = Channel.from_handle(wiring.fanouts[i].input)
                outputs = [Channel.from_handle(wiring.fanouts[i].outputs[j])
                           for j in range(wiring.fanouts[i].outputs.size())]
                policy = (FanoutPolicy.BOUNDED if wiring.fanouts[i].bounded
                          else FanoutPolicy.UNBOUNDED)
                io = ActorIO(context, (input,), outputs, metadata_mode=self._metadata_mode)
                actor = (fanout(context, input, outputs, policy)
                         if self._fanout_factory is None else
                         self._fanout_factory(io, policy, wiring.fanouts[i].producer_index))
                if not isinstance(actor, (CppActor, Coroutine)):
                    raise TypeError("Fanout factory must return a coroutine or CppActor")
                bound.append((actor, io))
            for actor, io in bound:
                actors.append(_complete_native(actor, io, state, self)
                              if isinstance(actor, CppActor) else
                              _run_python_actor(context, actor, io.inputs, io.outputs,
                                                io.metadata_mode, graph_channels))
        except BaseException:
            for actor in actors:
                if isinstance(actor, Coroutine):
                    actor.close()
            for actor, _ in bound:
                if isinstance(actor, Coroutine):
                    actor.close()
            with nogil:
                close_graph_channels(wiring.channels)
            raise
        return actors

    def run(self, Context context not None):
        """Run once using the existing RapidsMPF mixed actor runner."""
        cdef vector[cpp_Actor] handles
        actors = self.instantiate(context)
        if all(isinstance(actor, CppActor) for actor in actors):
            for actor in actors:
                handles.push_back(move(deref((<CppActor>actor).release_handle())))
            with nogil:
                run_native(move(handles))
        else:
            run_actor_network(context, actors=actors)


cdef class ActorGraphBuilder:
    """Record actor specifications and let RapidsMPF validate and wire the graph.

    ``fanout_factory(io, policy, producer_index)`` may supply a
    metadata-aware actor. Until native metadata forwarding is available, shared
    outputs in MESSAGE_BEFORE mode require this explicit factory. Actors
    and factories must implement the declared metadata protocol. The producer index
    matches the original output reference's ``actor_index``.
    """
    cdef cpp_builder _handle
    cdef list _factories
    cdef MetadataMode _metadata_mode
    cdef object _fanout_factory

    def __cinit__(self, *, MetadataMode metadata_mode=MetadataMode.NO_MESSAGES,
                  fanout_factory=None):
        self._factories = []
        self._metadata_mode = metadata_mode
        self._fanout_factory = fanout_factory

    def add(self, factory, input=None):
        """Add a spec with ordered inputs, returning its output reference if any."""
        cdef vector[const cpp_reference*] references
        cdef cpp_requirements requirements
        cdef DataReference reference, result
        inputs = input if isinstance(input, tuple) else (() if input is None else (input,))
        if not isinstance(factory, ActorSpec):
            raise TypeError("Actor must be an ActorSpec")
        if factory.outputs > 1:
            raise ValueError("ActorGraphBuilder.add() supports at most one output")
        if len(inputs) != factory.inputs:
            raise ValueError("Input does not match the actor specification")
        if not supports_metadata(factory.metadata, self._metadata_mode):
            raise ValueError("Actor needs a metadata policy compatible with the graph")
        requirements.collective_id_count = factory.collective_id_count
        requirements.metadata = factory.metadata
        requirements.progress = factory.progress
        for reference in inputs:
            if reference is None or not reference._handle:
                raise TypeError("Actor inputs must be initialized data references")
            references.push_back(reference._handle.get())
        result = DataReference.__new__(DataReference)
        result._handle = add_graph_actor(self._handle, references, factory.outputs, requirements)
        self._factories.append(factory)
        return result if factory.outputs else None

    def build(self, *, collective_ids=()):
        """Freeze topology and assign caller-reserved collective IDs in actor order."""
        cdef ActorGraph graph = ActorGraph.__new__(ActorGraph)
        cdef vector[int32_t] ids = list(collective_ids)
        graph._handle = freeze_graph(self._handle, move(ids), self._metadata_mode)
        graph._factories = tuple(self._factories)
        graph._metadata_mode = self._metadata_mode
        graph._fanout_factory = self._fanout_factory
        self._factories.clear()
        return graph
