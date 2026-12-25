"""Coalesce concurrent synchronous HTTP reads before threadpool admission."""
import asyncio
import inspect
from functools import wraps
from threading import Lock
from weakref import WeakKeyDictionary
from typing import get_type_hints

from anyio.to_thread import run_sync
from hermes_constants import get_hermes_home

# Concurrent in-flight reads allowed per decorated function on one event loop: enough
# parallel slots for concurrent filters while still bounding how many workers a poll
# burst can tie up in the threadpool. Each coalesced_read has its own per-loop budget;
# consumers do not share one admission gate.
_MAX_CONCURRENT_READS = 8


def _freeze(value):
    if isinstance(value, dict):
        return (type(value), frozenset((_freeze(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(map(_freeze, value)))
    if isinstance(value, (set, frozenset)):
        return (type(value), frozenset(map(_freeze, value)))
    return (type(value), value)


class _Flight:
    """One in-flight read, shared by every caller awaiting the same key."""

    __slots__ = ("abandoned", "guard", "started", "task", "waiters")

    def __init__(self):
        self.task: asyncio.Task
        self.waiters = 0
        self.started = False
        self.guard = Lock()
        self.abandoned = False


class _LoopReads:
    """One decorated function's in-flight reads and bounded admission gate on one loop."""

    __slots__ = ("admission", "pending")

    def __init__(self):
        self.pending = {}
        self.admission = asyncio.Semaphore(_MAX_CONCURRENT_READS)


def coalesced_read(func, *, thread_runner=run_sync):
    """Return an async, in-flight-only wrapper around a synchronous read.

    Identical home + bound arguments share one in-flight result per decorated
    function and event loop. Distinct keys run concurrently up to
    ``_MAX_CONCURRENT_READS`` in-flight reads per decorated function and event
    loop, so one slow filter does not serialize unrelated reads and a poll burst
    still cannot occupy the threadpool without limit. The result is shared by
    every waiting caller and must not be mutated. Nothing is cached after
    completion. Arguments must be hashable or built-in containers of hashable
    values and must not be mutated during the read. A custom async thread_runner
    must await the supplied zero-argument callable through a context-preserving
    threadpool, not abandon running work.
    """
    signature = inspect.signature(func)
    hints = get_type_hints(func, include_extras=True)
    signature = signature.replace(
        parameters=[p.replace(annotation=hints.get(p.name, p.annotation))
                    for p in signature.parameters.values()],
        return_annotation=hints.get("return", signature.return_annotation),
    )
    states = WeakKeyDictionary()

    @wraps(func)
    async def wrapped(*args, **kwargs):
        loop = asyncio.get_running_loop()
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = (str(get_hermes_home()), _freeze(bound.arguments))
        state = states.get(loop)
        if state is None:
            state = _LoopReads()
            states[loop] = state
        flight = state.pending.get(key)
        if flight is None or flight.task.done():
            flight = _Flight()

            def read_if_needed():
                # The pool can queue work after our own admission gate opens.
                with flight.guard:
                    if flight.abandoned:
                        return None
                    flight.started = True
                return func(*args, **kwargs)

            async def execute():
                try:
                    async with state.admission:
                        return await thread_runner(read_if_needed)
                finally:
                    if state.pending.get(key) is flight:
                        state.pending.pop(key, None)
                    if not state.pending and states.get(loop) is state:
                        states.pop(loop, None)

            task = loop.create_task(execute())
            flight.task = task
            state.pending[key] = flight
            # Observe failures even if every HTTP caller has disconnected.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        flight.waiters += 1
        try:
            # A disconnected caller must not release admission for a live worker.
            return await asyncio.shield(flight.task)
        finally:
            flight.waiters -= 1
            if flight.waiters == 0 and not flight.task.done():
                with flight.guard:
                    flight.abandoned = not flight.started
                if flight.abandoned:
                    if state.pending.get(key) is flight:
                        state.pending.pop(key, None)
                    flight.task.cancel()
                    if not state.pending and states.get(loop) is state:
                        states.pop(loop, None)

    wrapped.__signature__ = signature
    wrapped.__annotations__ = hints
    return wrapped
