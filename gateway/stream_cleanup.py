"""Stream-consumer teardown for the gateway turn's ``finally`` half.

Kept out of ``gateway/run_turn.py`` so the turn module does not grow past its line cap.
``flush_stream_consumer`` owns the lifecycle guarantee: a turn that ends without the
runner's ``_finish_stream_consumer`` (the worker raised past it) must still seal the
stream consumer — with an explicit ``finish(incomplete=True)`` — instead of cancelling
a preview that was never finalized.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

# How long cleanup waits for a still-running turn worker to deliver its own
# authoritative finish(final_text) before it seals the stream as incomplete (same
# budget as wait_stream_task). Only consulted when the worker is still alive
# (the inactivity-timeout path) — a dead worker seals immediately.
STREAM_CLEANUP_GRACE_S = 5.0


async def wait_stream_task(stream_task) -> None:
    """Give the stream consumer task 5s to flush, then cancel it."""
    try:
        await asyncio.wait_for(stream_task, timeout=5.0)
    except (TimeoutError, asyncio.CancelledError):
        stream_task.cancel()
        with suppress(asyncio.CancelledError):
            await stream_task


async def flush_stream_consumer(turn_ctx: Any, stream_task: Any, *, turn_worker_alive: bool = False) -> None:
    """Flush the turn's stream consumer, sealing an unfinished one as incomplete.

    - No consumer was created: nothing to flush, cancel instead of waiting out 5s.
    - The worker is still alive (inactivity timeout): give it one grace window to
      deliver its own authoritative ``finish(final_text)``; that final wins.
    - Still unfinished afterwards (the worker died before ``_finish_stream_consumer``
      ran): ``finish(incomplete=True)`` seals the partial with the incomplete notice
      through the normal finalize path. Cancellation alone only best-effort edits the
      preview on edit transports and leaves native/draft bubbles open.
    """
    if not stream_task:
        return
    holder = turn_ctx.stream_consumer_holder
    consumer = holder[0] if holder else None
    if consumer is None:
        stream_task.cancel()
        with suppress(asyncio.CancelledError):
            await stream_task
        return
    if turn_worker_alive and not getattr(consumer, "finished", False):
        await asyncio.wait({stream_task}, timeout=STREAM_CLEANUP_GRACE_S)
    if not getattr(consumer, "finished", False):
        consumer.finish(incomplete=True)
    await wait_stream_task(stream_task)
