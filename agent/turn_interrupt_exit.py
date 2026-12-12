"""Shared interrupt-exit and interruptible-backoff helpers for the turn loop.

Leaf module imported downwards by ``agent.turn_recovery``, ``agent.turn_overflow``,
and ``agent.turn_api_error`` so interrupt handling lives in one place without an
import cycle between recovery and overflow modules.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from agent.message_sanitization import close_interrupted_tool_sequence
from agent.turn_retry_state import TurnRetryState

COMPRESSION_RETRY_PAUSE_S = 2.0


def is_interrupt_requested(agent: Any) -> bool:
    """Strict ``True`` check for ``agent._interrupt_requested`` so lightweight test doubles
    (``SimpleNamespace`` without the field, or ``MagicMock`` with a truthy auto-mock attribute)
    never spuriously read as interrupted."""
    return getattr(agent, "_interrupt_requested", False) is True


def abort_turn_on_interrupt(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int, *,
    abort_message: str, interrupt_text: str,
) -> dict[str, Any]:
    """Announce ``abort_message``, close any open tool sequence with ``interrupt_text``,
    persist, clear the interrupt and return the ``interrupted`` result dict (with a leftover
    ``pending_steer`` unless the interrupt is the user's own Stop)."""
    agent._vprint(f"{agent.log_prefix}⚡ {abort_message}", force=True)
    # Empty-response recovery can leave a synthetic assistant+nudge pair after an
    # already-executed tool result. Strip only that request-local scaffold before
    # closing, so this exit owner can persist its specific interrupt reason.
    agent._drop_trailing_empty_response_scaffolding(messages)
    close_interrupted_tool_sequence(messages, interrupt_text, stopped=True)
    agent._persist_session(messages, conversation_history)
    result = {
        "final_response": interrupt_text, "messages": messages, "api_calls": api_call_count,
        "completed": False, "interrupted": True,
    }
    # Only the user's own Stop drops a pending steer (hard-cancel semantics). Any other interrupt
    # (an incoming message, a watchdog) ends the turn the way the finalizer does: a ticketless
    # steer is handed back as the next user turn and a ticketed transfer stays buffered for its
    # owner to withdraw. This exit never reaches the finalizer, so the hand-back happens here.
    from agent.interrupt_control import settle_turn_end_steer
    _leftover_steer = settle_turn_end_steer(agent).leftover
    if _leftover_steer:
        result["pending_steer"] = _leftover_steer
    return result


def end_turn_on_interrupt(
    agent: Any, _retry: Optional[TurnRetryState], *, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int, abort_message: str, interrupt_text: str,
) -> Optional[dict[str, Any]]:
    """A pending interrupt's exit: ``None`` with ``_retry.restart_with_redirected_messages`` armed
    when it carries a redirect, else the ``interrupted`` result dict."""
    if _retry is not None and agent.clear_interrupt(preserve_redirect=True):
        _retry.restart_with_redirected_messages = True
        return None
    return abort_turn_on_interrupt(
        agent, messages, conversation_history, api_call_count,
        abort_message=abort_message, interrupt_text=interrupt_text,
    )


def interruptible_backoff_sleep(
    agent: Any, wait_time: float, _retry: Optional[TurnRetryState], *,
    messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int,
    abort_message: str, interrupt_text: str, activity_label: str,
) -> Optional[dict[str, Any]]:
    """Sleep ``wait_time`` in 200 ms slices so interrupts are honoured promptly, touching
    activity every ~30 s so the gateway's inactivity monitor knows we are alive.

    Checks ``is_interrupt_requested(agent)`` once before entering the wait loop (so zero-wait
    still honours Stop) and returns ``end_turn_on_interrupt``'s verdict on interrupt, or
    ``None`` when the wait completed."""
    if is_interrupt_requested(agent):
        return end_turn_on_interrupt(
            agent, _retry, messages=messages, conversation_history=conversation_history,
            api_call_count=api_call_count, abort_message=abort_message, interrupt_text=interrupt_text,
        )
    sleep_end = time.time() + wait_time
    _touch_counter = 0
    while time.time() < sleep_end:
        if is_interrupt_requested(agent):
            return end_turn_on_interrupt(
                agent, _retry, messages=messages, conversation_history=conversation_history,
                api_call_count=api_call_count, abort_message=abort_message, interrupt_text=interrupt_text,
            )
        time.sleep(0.2)
        _touch_counter += 1
        if _touch_counter % 150 == 0:  # 150 × 0.2s = 30s
            agent._touch_activity(f"{activity_label}, {int(sleep_end - time.time())}s remaining")
    # A long wait can outlive a short-lived credential (the free tier's JWT lives 15 minutes), and
    # the per-iteration pre-expiry adoption does not run between retries.
    agent._adopt_nous_key_before_expiry()
    return None


def restart_after_compression(
    agent: Any, _retry: TurnRetryState, *, messages: list[dict[str, Any]], conversation_history: Any,
    api_call_count: int,
) -> Optional[dict[str, Any]]:
    """Pause briefly, then arm the compressed-request restart. A Stop ends the pause at once with
    the ``interrupted`` result; a pending redirect arms its own restart instead."""
    stopped = interruptible_backoff_sleep(
        agent, COMPRESSION_RETRY_PAUSE_S, _retry, messages=messages,
        conversation_history=conversation_history, api_call_count=api_call_count,
        abort_message="Interrupt detected during compression retry pause, aborting.",
        interrupt_text="Operation interrupted: waiting to retry after context compression.",
        activity_label="Waiting to retry after context compression",
    )
    if stopped is not None:
        return stopped
    if not _retry.restart_with_redirected_messages:
        _retry.restart_with_compressed_messages = True
    return None
