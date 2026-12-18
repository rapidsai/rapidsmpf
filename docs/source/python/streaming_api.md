# Python Streaming API Reference


## Core features
```{eval-rst}
.. automodule:: rapidsmpf.streaming.core
   :members:
```

## Collectives

```{eval-rst}
.. automodule:: rapidsmpf.streaming.coll
   :members:
   :inherited-members:
```

## Data chunks

```{eval-rst}
.. automodule:: rapidsmpf.streaming.chunks
   :members:
```

## Experimental graph construction

`rapidsmpf.streaming.experimental.actor_graph` provides actor specifications and graph wiring
without imposing a table payload. An `ActorSpec` declares input and output counts,
collective ID requirements, metadata support and input progress guarantees.
Its `bind(ActorIO(...))` method also works with explicitly wired channels.
The `metadata` argument lists supported modes explicitly, for example
`metadata={MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE}`. The spec
captures a `frozenset`, so future modes are not supported unless explicitly added.

`ActorGraphBuilder` validates connections and selects bounded fanout only when
all branches have declared independent progress through to an input drainer.
Other shared outputs use spillable unbounded fanout. Actors receive and send
opaque `Message` objects. Table or array libraries can provide their own helpers.

`MetadataMode.MESSAGE_BEFORE` means every producer sends one initial
metadata message, including for an empty data stream. Consumers read metadata
before data. The metadata payload and its meaning belong to the actor library.
Until native fanout supports this convention, shared outputs in this mode
require an explicit `fanout_factory(context, input, outputs, policy, mode)`.
That factory owns forwarding, draining and shutdown for both channel streams.

Build a graph once, then call `graph.run(context)` or pass
`graph.instantiate(context)` to the existing actor runner. The caller owns the
context and reserves collective IDs until execution completes. These APIs are
experimental and currently require the existing GPU runtime.

```{eval-rst}
.. automodule:: rapidsmpf.streaming.experimental.actor_graph
   :members:
```

An `ActorSpec` declares `inputs` and `outputs` as nonnegative counts. Specifications
may describe multiple outputs for direct binding to supplied channels. The initial
`ActorGraphBuilder.add()` accepts at most one output. A future API may connect
multiple outputs, with exactly one consumer connection per output. No such
registration method is provided yet.

`ActorIO.inputs` and `ActorIO.outputs` hold the ordered channel collections.
`ActorIO.output` is a convenience for zero or one output and raises when the actor
has several outputs. The factory signature is `execute(io)`, returning a Python
coroutine or `CppActor`; a distinct factory class is not required for each actor.
