"""Processing-lifecycle hooks for runner-drained queued follow-ups.

A message that arrives mid-turn is parked in the adapter's pending slot and drained in-band by
``TurnRunner._run_agent_queued_followup``, never by ``BasePlatformAdapter._process_message_background``
— the only other call site for ``on_processing_start`` / ``on_processing_complete``. Without firing
them here every adapter that renders a read-receipt reaction from the hooks silently skips queued,
interrupting and steer-demoted messages (#72502, salvage #72503).
"""

from __future__ import annotations

import asyncio
from contextlib import suppress

from gateway.platforms.base import BasePlatformAdapter, MessageEvent, ProcessingOutcome


def _followup_processing_hooks_apply(adapter, event: MessageEvent | None) -> bool:
    """Both conditions are necessary: a real inbound platform message to acknowledge (adapters key their
    marker off ``message_id`` — Slack/Telegram/Feishu/Matrix/Photon — or off ``raw_message`` — Signal,
    Discord; synthetic drains such as ``/goal`` continuations, wake-ups and startup auto-resume must
    stay silent, even when restoration gives them a producer identity as ``message_id``), and an adapter
    that overrides ``on_processing_start``. We bracket, so
    both halves must belong to us: a complete-only adapter (Google Chat reaps its typing card there,
    webhook ends its per-delivery session) would otherwise be handed a completion for a turn whose reply
    is delivered only after the drain chain unwinds back into ``_process_message_background``."""
    if adapter is None or event is None:
        return False
    # Internal marks execution trust, not message provenance. Restored automation
    # carries its session owner and a producer identity in place of a platform ID.
    if event.internal and (event.turn_origin() is not None or "gateway_session_id" in event.metadata):
        return False
    if not (getattr(event, "message_id", None) or getattr(event, "raw_message", None)):
        return False
    start_hook = getattr(type(adapter), "on_processing_start", None)
    return start_hook is not None and start_hook is not BasePlatformAdapter.on_processing_start


def _followup_cancel_outcome(adapter) -> ProcessingOutcome:
    """Classify a cancelled follow-up exactly as ``_process_message_background`` does: only cancels the
    adapter itself routed (``/stop``, ``/new``, ``/reset``, cleanup) are CANCELLED, anything else is a
    failure. Signal and Matrix leave the in-progress marker in place on CANCELLED, so reporting an
    unexpected cancellation as CANCELLED would strand it."""
    expected = getattr(adapter, "_expected_cancelled_tasks", None)
    if expected is None:
        return ProcessingOutcome.FAILURE
    try:
        current = asyncio.current_task()
    except RuntimeError:
        current = None
    if current is None:
        return ProcessingOutcome.FAILURE
    try:
        return ProcessingOutcome.CANCELLED if current in expected else ProcessingOutcome.FAILURE
    except TypeError:
        return ProcessingOutcome.FAILURE


async def _run_followup_processing_hook(adapter, event: MessageEvent | None, hook_name: str, *args) -> None:
    """Fire one lifecycle hook for a runner-drained follow-up; no-op per ``_followup_processing_hooks_apply``."""
    if not _followup_processing_hooks_apply(adapter, event):
        return
    run_hook = getattr(adapter, "_run_processing_hook", None)
    if not callable(run_hook):
        return
    await run_hook(hook_name, event, *args)


def _withdraw_abandoned_prompts(session_key: str, cause: str) -> None:
    """Wake an abandoned turn's pending clarify and approval waits as withdrawn, not answered. Queued
    approvals are withdrawn one by one so session grants and yolo state survive (``gate.clear_session``
    would drop them); a dispatch-owned background wait whose lease can still deliver prompts is not this
    turn's and stays, matching ``unregister_gateway_notify``."""
    from approval import clarify_gateway, gate
    from approval.schedule_card import is_optional_card
    with gate._lock:
        # Retire ownership before the slot reopens. A plugin can ask a new question
        # without registering a replacement notifier, so the late worker must not clear it.
        gate._gateway_notify_cbs.pop(session_key, None)
        with suppress(Exception):
            clarify_gateway.clear_session(session_key)
        withdrawn_required = False
        for entry in list(gate._gateway_queues.get(session_key, ())):
            request_id = entry.data.get("request_id")
            if request_id and (entry.owner is None or entry.owner.callback is None):
                withdrawn_required |= gate.withdraw_gateway_approval(session_key, request_id, cause) \
                    and not is_optional_card(entry.data)
        # The person may have meant the stopped request: ask which card before allowing a suggestion.
        for entry in gate._gateway_queues.get(session_key, ()) if withdrawn_required else ():
            entry.name_required = is_optional_card(entry.data)


def _cancel_abandoned_tasks(owner, tasks, turn_ctx, runner) -> None:
    """Do not touch asyncio futures from a finalizer thread, even with debug disabled."""
    def cancel() -> None:
        for task in tasks:
            if task is not None:
                task.cancel()
        # Interrupt and cache eviction may take locks. They belong on the loop, not the GC thread.
        from gateway.run import _INTERRUPT_REASON_EVICTED, request_hard_interrupt
        with suppress(Exception):
            request_hard_interrupt(turn_ctx.agent_holder[0], _INTERRUPT_REASON_EVICTED)
        # The blocked worker polls its interrupt only about once a second, so a reply landing in that
        # window would still answer this turn's prompts. Withdraw them before the slot is released, and
        # only while this generation still owns the session: a newer turn's prompts are its own.
        # An untracked turn (no generation) is released unconditionally below, so its prompts go too.
        # A failing ownership check must never skip the release that follows.
        with suppress(Exception):
            generation = turn_ctx.run_generation
            if generation is None or runner._is_session_run_current(turn_ctx.session_key, generation):
                _withdraw_abandoned_prompts(turn_ctx.session_key, _INTERRUPT_REASON_EVICTED)
        if runner._release_running_agent_state(turn_ctx.session_key, run_generation=turn_ctx.run_generation):
            runner._evict_cached_agent(turn_ctx.session_key)
        tts = turn_ctx.streaming_tts_consumer_holder[0]
        if tts is not None and not tts.done:
            tts.abort("cleanup")

    # Before cancel() reads agent_holder, and set even when the loop is gone: a worker still building
    # its agent must not cache it or start the conversation (see TurnContext.abandoned).
    if (flag := getattr(turn_ctx, "abandoned", None)) is not None:
        flag.set()
    with suppress(RuntimeError):  # already closed loop
        owner.get_loop().call_soon_threadsafe(cancel)


async def _close_superseded_followup(adapter, event: MessageEvent | None, result):
    """A /stop or /new took the session after the follow-up's start hook fired: close it as the
    stop-routed cancel it is and hand the finished turn's result back unchanged."""
    await _run_followup_processing_hook(adapter, event, "on_processing_complete", ProcessingOutcome.CANCELLED)
    return result
