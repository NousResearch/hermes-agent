"""Call a local engine's plugin code with a deadline the framework enforces.

``LocalEngine.ensure_ready`` is told its ``budget_s`` and the other methods are documented as cheap,
but nothing made a misbehaving plugin keep to that: a port probe with no timeout or a lock the
plugin deadlocks on would hang the chat turn that called it, and inside
:func:`agent.local_engine_gpu.make_room` every other engine's chat waiting on its lock. This module
runs the call on a worker thread and stops *waiting* for it at the deadline, raising
:class:`~agent.local_engine.EngineUnavailable`. The worker itself cannot be killed and keeps running.
A later call for the same engine, operation and model joins it instead of starting another, so a
hung plugin holds at most one thread per operation.
"""

from __future__ import annotations

import concurrent.futures
import threading
from typing import Callable, TypeVar

from agent.local_engine import EngineUnavailable, LocalEngine
from agent.memory_provider import spawn_context_thread

T = TypeVar("T")

# Listing and capability reads back picker paints and turn setup: they must be quick.
QUICK_CALL_TIMEOUT_S = 10.0
# Ejecting frees GPU memory and may wait for a server to release it.
EJECT_TIMEOUT_S = 30.0
# ensure_ready gets its own budget plus this much before the framework stops waiting.
READY_GRACE_S = 10.0

_inflight: dict[tuple[int, str], concurrent.futures.Future] = {}
_inflight_lock = threading.Lock()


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
    key = (id(engine), operation)
    with _inflight_lock:
        future = _inflight.get(key)
        if future is None or future.done():
            future = _start(fn, f"local-engine-{engine.name}-{operation}")
            _inflight[key] = future
    try:
        return future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError:
        raise EngineUnavailable(
            f"The local engine '{engine.name}' did not answer ({operation}) within {timeout_s:.0f} s. "
            "Restart it from Local Models, or pick another model with /model.") from None
    finally:
        with _inflight_lock:
            if future.done() and _inflight.get(key) is future:
                del _inflight[key]
