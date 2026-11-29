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


async def complete_queued_terminal_event(adapter: Any, event: Any, outcome: Any) -> None:
    """Settle an in-band queued turn against the terminal reply's actual delivery result."""
    terminal_event = getattr(event, "_queued_terminal_event", None)
    if terminal_event is None:
        return
    terminal_source = getattr(event, "_queued_terminal_source", None) or terminal_event.source
    try:
        from gateway.run_turn_followup_ack import _run_followup_processing_hook
        intake_adapter = getattr(getattr(adapter, "gateway_runner", None), "_intake_adapter_for", None)
        terminal_adapter = intake_adapter(terminal_source) if callable(intake_adapter) else None
        await _run_followup_processing_hook(
            terminal_adapter, terminal_event, "on_processing_complete", outcome)
    finally:
        event._queued_terminal_event = None
        event._queued_terminal_source = None


async def settle_turn_processing_outcome(
    adapter: Any, event: Any, *, filtered: bool, delivery_succeeded: bool,
    delivery_attempted: bool, response: Any, voice_only: bool,
) -> Any:
    """Derive ``ProcessingOutcome`` from actual delivery, update bot-chain state, and settle queued tail."""
    from gateway.platforms.event import ProcessingOutcome

    streamed_delivery = bool(
        getattr(event, "_streamed_final_delivery_confirmed", False)
        and getattr(event, "_streamed_final_response", "")
    )
    if filtered:
        outcome = ProcessingOutcome.FILTERED
    elif delivery_succeeded or streamed_delivery or (voice_only and not delivery_attempted):
        outcome = ProcessingOutcome.SUCCESS
    elif delivery_attempted or response:
        outcome = ProcessingOutcome.FAILURE
    else:
        outcome = ProcessingOutcome.FILTERED
    terminal_source = getattr(event, "_queued_terminal_source", None) or event.source
    if outcome == ProcessingOutcome.SUCCESS:
        note_bot_reply = getattr(getattr(adapter, "gateway_runner", None), "_note_bot_reply", None)
        if callable(note_bot_reply):
            note_bot_reply(terminal_source)
    await complete_queued_terminal_event(adapter, event, outcome)
    return outcome
