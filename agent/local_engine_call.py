"""Call a local engine's plugin code with a deadline the framework enforces.

``LocalEngine.ensure_ready`` is told its ``budget_s`` and the other methods are documented as cheap,
but nothing made a misbehaving plugin keep to that: a port probe with no timeout or a lock the
plugin deadlocks on would hang the chat turn that called it, and inside
:func:`agent.local_engine_gpu.make_room` every other engine's chat waiting on its lock. This module
runs the call on a worker thread and stops *waiting* for it at the deadline, raising
:class:`~agent.local_engine.EngineUnavailable`. The worker itself cannot be killed and keeps running.
A later call for the same engine, operation and model (from the same profile, and on the same side
of ``make_room``) joins it instead of starting another, so a hung plugin holds at most one thread per
operation; once one caller has timed out on it, the others fail at once instead of each waiting.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import threading
from typing import Callable, TypeVar

from agent.local_engine import EngineUnavailable, LocalEngine
from agent.memory_provider import spawn_context_thread
from hermes_constants import get_hermes_home

T = TypeVar("T")

# Listing and capability reads back picker paints and turn setup: they must be quick.
QUICK_CALL_TIMEOUT_S = 10.0
# Ejecting frees GPU memory and may wait for a server to release it.
EJECT_TIMEOUT_S = 30.0
# ensure_ready gets its own budget plus this much before the framework stops waiting.
READY_GRACE_S = 10.0

# True while agent.local_engine_gpu.make_room holds its lock: plugin code it calls must not nest a
# make_room. A ContextVar, so it reaches the worker threads below.
in_make_room: contextvars.ContextVar[bool] = contextvars.ContextVar("in_make_room", default=False)

_inflight: dict[tuple, concurrent.futures.Future] = {}
_timed_out: set[tuple] = set()  # keys whose in-flight call already ran out a caller's deadline
# Re-entrant: add_done_callback runs _forget at once, on this thread, when the call already finished.
_inflight_lock = threading.RLock()


def _start(fn: Callable[[], T], name: str) -> concurrent.futures.Future:
    future: concurrent.futures.Future = concurrent.futures.Future()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn())
        except BaseException as exc:  # health: allow BLE001 -- handed to the waiting caller, which re-raises it
            future.set_exception(exc)

    # The caller's context (its profile scope, make_room's re-entry flag) travels with the call.
    spawn_context_thread(run, name=name).start()
    return future


def call_engine(engine: LocalEngine, operation: str, fn: Callable[[], T], timeout_s: float) -> T:
    """``fn()`` (a call into ``engine``'s plugin code), or :class:`EngineUnavailable` when it has not
    returned within ``timeout_s``. ``operation`` names the call for the message and for joining a call
    still in flight, so it must include every argument that changes the answer (e.g. the model id).
    Exceptions ``fn`` raises reach the caller unchanged."""
    # A joined call runs in its starter's context, so only callers that share it may join.
    key = (id(engine), operation, str(get_hermes_home()), in_make_room.get())
    with _inflight_lock:
        future = _inflight.get(key)
        if future is None or future.done():
            future = _start(fn, f"local-engine-{engine.name}-{operation}")
            _inflight[key] = future
            _timed_out.discard(key)
            future.add_done_callback(lambda done: _forget(key, done))
        wait_s = 0.0 if key in _timed_out else timeout_s
    try:
        return future.result(timeout=wait_s)
    except concurrent.futures.TimeoutError:
        with _inflight_lock:
            if _inflight.get(key) is future:
                _timed_out.add(key)
        raise EngineUnavailable(
            f"The local engine '{engine.name}' did not answer ({operation}) within {timeout_s:.0f} s. "
            "Restart it from Local Models, or pick another model with /model.") from None


def _forget(key: tuple, future: concurrent.futures.Future) -> None:
    with _inflight_lock:
        if _inflight.get(key) is future:
            del _inflight[key]
            _timed_out.discard(key)
