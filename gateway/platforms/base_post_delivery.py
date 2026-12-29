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


def hold_for_shutdown(adapter, event) -> bool:
    """Leave user follow-ups in the pending slot until the shutdown spool is written."""
    return (event is not None and getattr(adapter.gateway_runner, "_draining", False) is True
            and event._admitted_before_drain is not True)

def finish_session_task(adapter, session_key: str, interrupt_event: asyncio.Event) -> None:
    """Requeue late arrivals for a new owner or spawn a drain; release only our own guard."""
    late_pending = None
    if not hold_for_shutdown(adapter, adapter._pending_messages.get(session_key)):
        late_pending = adapter._pending_messages.pop(session_key, None)
    current_task = asyncio.current_task()
    if late_pending is not None:
        existing_task = adapter._session_tasks.get(session_key)
        if existing_task is not None and existing_task is not current_task:
            # A follow-up already owns the session. Requeue instead of spawning a second drain (#17758).
            adapter._pending_messages[session_key] = late_pending
        else:
            adapter._spawn_drain_task(late_pending, session_key)
    elif current_task is not None and adapter._session_tasks.get(session_key) is current_task:
        adapter._cleanup_finished_session_task(session_key, interrupt_event)
