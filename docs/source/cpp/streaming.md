# Streaming Engine

```{doxygennamespace} rapidsmpf::streaming
:members:
:content-only:
```

## Actors

```{doxygennamespace} rapidsmpf::streaming::actor
:members:
:content-only:
```

## Experimental graph construction

Pass configured actor specifications to `add()` and connect them with output
references. The functions creating those specifications declare the required
input and output counts. See {doc}`../background/actor-graphs` for shared behavior.

Using the example functions defined below, a caller-owned
`std::shared_ptr<rapidsmpf::streaming::Context> context`, and a
`std::vector<rapidsmpf::streaming::Message> messages`:

```cpp
std::vector<streaming::Message> received;
graph::actor_graph_builder builder;
auto source = builder.add(message_source(messages));
builder.add(collect_messages(received), source);
builder.build().run(context);
```

`run()` blocks the calling thread until execution finishes. Call it from a host
thread that does not run the graph's executor.

### Defining the example actors

These are local example functions, not additional library APIs. They adapt the
existing native push and pull utilities. Declare them before the composition
code above. Both vectors must remain alive until `run()` returns. The source
moves the messages out of its vector.

```cpp
#include <rapidsmpf/streaming/core/leaf_actor.hpp>
#include <rapidsmpf/streaming/experimental/graph.hpp>

#include <utility>
#include <vector>

namespace streaming = rapidsmpf::streaming;
namespace graph = streaming::experimental;

graph::actor_spec message_source(std::vector<streaming::Message>& messages) {
    return {
        .factory = [&messages](graph::actor_io io) {
            return streaming::actor::push_to_channel(
                io.context, io.output(), std::move(messages));
        },
        .input_count = 0,
        .output_count = 1,
    };
}

graph::actor_spec collect_messages(std::vector<streaming::Message>& received) {
    return {
        .factory = [&received](graph::actor_io io) {
            return streaming::actor::pull_from_channel(
                io.context, io.inputs[0], received);
        },
        .input_count = 1,
        .output_count = 0,
    };
}
```

`add()` checks that supplied input connections match the specification. The
builder creates the channels and passes them to each factory at execution.
Factories use `std::function`, so their captures must be copyable. A factory can
capture a `std::shared_ptr` to own state that cannot be copied.

```{doxygennamespace} rapidsmpf::streaming::experimental
:members:
:content-only:
```
