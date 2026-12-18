"""Small drivers for the auxiliary recovery ladder.

Pure helpers shared by ``agent/auxiliary_client.py`` (the ladder generators and
their callers): outcome capture that keeps a failure from chaining into the next
``except`` block, the sync/async ladder drivers (a ``wait`` step sleeps), call
latency timestamps, and the pre-stream semaphore release. Kept in their own
module so the auxiliary client (over its line cap) does not grow with them.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional


def _outcome(call: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, Optional[Exception]]:
    """``(result, None)`` or ``(None, error)``: a failure handled after ``except`` ends never chains into the next."""
    try:
        return call(*args, **kwargs), None
    except Exception as exc:  # health: allow BLE001 -- returned to the caller, which classifies and re-raises it
        return None, exc


async def _aoutcome(awaitable: Any) -> tuple[Any, Optional[Exception]]:
    try:
        return await awaitable, None
    except Exception as exc:  # health: allow BLE001 -- returned to the caller, which classifies and re-raises it
        return None, exc


def _drive_ladder(ladder, perform: Callable[[Any], Any]) -> Any:
    """Run a ladder generator, feeding each step's result (or exception) back in; a ``wait`` step sleeps."""
    resume, value = ladder.send, None
    while True:
        try:
            step = resume(value)
        except StopIteration as stop:
            return stop.value
        value, exc = _outcome(time.sleep, step.args[0]) if step.kind == "wait" else _outcome(perform, step)
        resume, value = (ladder.send, value) if exc is None else (ladder.throw, exc)


async def _drive_ladder_async(ladder, perform: Callable[[Any], Any]) -> Any:
    """Async twin of :func:`_drive_ladder` (``perform`` is awaited)."""
    import asyncio
    resume, value = ladder.send, None
    while True:
        try:
            step = resume(value)
        except StopIteration as stop:
            return stop.value
        value, exc = await _aoutcome(asyncio.sleep(step.args[0]) if step.kind == "wait" else perform(step))
        resume, value = (ladder.send, value) if exc is None else (ladder.throw, exc)


def _elapsed_ms(started_at: float, now: Optional[float] = None) -> int:
    """Whole milliseconds since ``started_at`` (clamped at 0)."""
    return max(0, int(((time.monotonic() if now is None else now) - started_at) * 1000))


def _stamp_latency_once(latency_info: Optional[dict[str, int]], key: str, started_at: float) -> None:
    """Record ``key`` in ``latency_info`` the first time it fires."""
    if latency_info is not None and key not in latency_info:
        latency_info[key] = _elapsed_ms(started_at)


def _release_sync_semaphore_after_stream(stream: Any, semaphore: threading.BoundedSemaphore):
    """Release a permit only after a streaming response is consumed or closed."""
    try:
        yield from stream
    finally:
        try:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        finally:
            semaphore.release()
