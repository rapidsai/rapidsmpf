# Experimental actor graphs

Actors exchange messages through channels. The graph builder creates those
channels and connects the actors. Use it to assemble a custom GPU pipeline or
translate an execution plan into a network of actors. Messages can carry tables,
arrays, or other data.

The C++ API has Python bindings. Both are experimental. See the {doc}`C++ <../cpp/streaming>` and
{doc}`Python <../python/streaming_api>` examples.

## Building a pipeline

A function such as a scan or map returns an **actor specification**: its
configuration, a factory to create the actor, and requirements such as input
counts and metadata support.

Pass the specification to `builder.add()`. For an actor with inputs, also pass the
output references returned by earlier `add()` calls. Multiple inputs are ordered.
Reusing a reference connects several consumers to the same output. The builder
adds fanout to serve them.

Nothing runs during registration. `build()` validates the connections, and
`run(context)` creates and executes the actors. Each factory receives actor I/O
containing channels, context, collective IDs, and metadata mode.

For now, each registered actor has at most one output.

## Metadata

A graph chooses one metadata mode. Every actor must explicitly support it:

- `NO_MESSAGES` sends data without metadata. This is the default.
- `MESSAGE_BEFORE` sends exactly one metadata message before any data, even for
  an empty stream. The producer then closes its metadata stream.

The actor library defines what metadata means. Consumers read metadata before
data or close their input. Actors enforce this ordering.

Native fanout currently forwards data only. Shared outputs in `MESSAGE_BEFORE`
mode need a metadata-aware `fanout_factory` until native support is available.

## Shared outputs

Unbounded fanout buffers messages in spillable storage, allowing consumers to
advance independently. Bounded fanout waits for every consumer to accept each
message. It can use less buffering, but needs guarantees that consumers will
keep reading:

- `DRAIN_FIRST`: the actor can drain or close its input while its outputs remain unread.
- `CHUNKWISE`: the actor handles one input chunk and emits its result before
  reading the next. It keeps consuming while its output can advance.

Bounded fanout requires every branch to reach a single-input `DRAIN_FIRST` actor
through only single-input, single-output `CHUNKWISE` actors. Otherwise the builder
uses unbounded fanout. These promises include metadata and end of input, and must
hold without waiting on sibling branches or dependent work on other ranks.

## Execution

A graph runs once with a caller-owned context. Execution completes channels and
closes the graph's channels on failure. It does not shut down the caller's context.
All ranks must register matching graphs and collective requirements, and the
caller must retain collective ID reservations until execution finishes.
