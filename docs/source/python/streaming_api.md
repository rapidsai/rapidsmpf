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

Pass configured actor specifications to `add()` and connect them with output
references. See {doc}`../background/actor-graphs` for shared behavior.

Using the example functions defined below, and a caller-owned `context` and
collection of `Message` objects in `messages`:

```python
from rapidsmpf.streaming.experimental.actor_graph import ActorGraphBuilder

received = []
builder = ActorGraphBuilder()
source = builder.add(message_source(messages))
builder.add(collect_messages(received), source)
builder.build().run(context)
```

### Defining the example actors

These local functions return specifications. Define them before running the
composition code above. The counts describe each actor's requirements and are
written once here, rather than at each `add()` call.

```python
from rapidsmpf.streaming.experimental.actor_graph import ActorSpec

def message_source(messages):
    async def execute(io):
        for message in messages:
            if not await io.send(message):
                return
    return ActorSpec(execute, inputs=0, outputs=1)

def collect_messages(received):
    async def execute(io):
        while (message := await io.receive()) is not None:
            received.append(message)
    return ActorSpec(execute, inputs=1, outputs=0)
```

`add()` checks the number of supplied inputs against the specification. The
binding supplies channels and handles completion for Python coroutines and native
actors.
Factories may consume captured state. Reuse a specification only if its factory
supports repeated binding.

```{eval-rst}
.. automodule:: rapidsmpf.streaming.experimental.actor_graph
   :members:
```
