"""Running a turn's one-shot post-delivery callback (``BasePlatformAdapter.register_post_delivery_callback``).

Shared by the adapter task that delivered a messaging reply (``_process_message_background``) and the
session authority's drain, which settles every turn no adapter task brackets (``session_ingress``).
"""
import asyncio
import contextlib
import inspect
from typing import Any


def turn_run_generation(event: Any) -> int | None:
    """The run generation stamped on one turn's own event (``_hmwa_prepare_turn``; on authority routes
    ``session_ingress._hand_over_turn_marker`` hands it to the event of the lifecycle that sends the
    reply), or None. Per turn, unlike the adapter's session guard Event, which every turn running
    while one adapter task holds the guard shares."""
    generation = getattr(event, "_hermes_run_generation", None)
    return generation if isinstance(generation, int) and not isinstance(generation, bool) else None


async def run_post_delivery_callback(callback: Any, timeout: float) -> None:
    """Run *callback* (a no-op when None): bounded, errors swallowed, so a stuck or failing callback
    never holds up the session whose reply it follows."""
    if callable(callback):
        with contextlib.suppress(asyncio.TimeoutError, Exception):
            result = callback()
            if inspect.isawaitable(result):
                await asyncio.wait_for(result, timeout=timeout)


def pending_for_delivery(adapter, session_key: str):
    """Peek without taking custody from the shutdown spool or the queue's current generation."""
    head = adapter._pending_messages.get(session_key)
    runner = adapter.gateway_runner
    if getattr(runner, "_draining", False) is not True or getattr(head, "_admitted_before_drain", False) is True:
        return head
    overflow = runner._overflow_queue(session_key) or ()
    return next((event for event in overflow if event._admitted_before_drain is True), None)


def claim_pending(adapter, session_key: str):
    """Only the running successor dequeues. A cancelled, never-started task leaves no gap."""
    runner = adapter.gateway_runner
    if getattr(runner, "_draining", False) is True:
        return runner._take_wake_admitted_before_drain(session_key, adapter)
    return adapter._pending_messages.pop(session_key, None)


def finish_session_task(adapter, session_key: str, interrupt_event: asyncio.Event) -> None:
    """Hand late arrivals to a successor without disturbing an existing owner."""
    owner = adapter._session_tasks.get(session_key)
    if owner is not None and owner is not asyncio.current_task():
        return
    if adapter._active_sessions.get(session_key) is not interrupt_event:
        return
    if pending_for_delivery(adapter, session_key) is not None:
        adapter._spawn_drain_task(session_key)
    elif owner is not None:
        adapter._cleanup_finished_session_task(session_key, interrupt_event)
