"""Shared interrupt-exit and interruptible-backoff helpers for the turn loop.

Leaf module every caller imports directly, so interrupt handling lives in one place without an
import cycle between the recovery and overflow modules.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Optional

import hermes_time
from agent import turn_retry_receipt
from agent.message_sanitization import close_interrupted_tool_sequence
from agent.turn_retry_state import TurnRetryState

if TYPE_CHECKING:
    from agent.interrupt_control import TurnEndSettlement

_SLEEP_SLICE_S = 0.2
_TOUCH_EVERY_SLICES = 150  # ~30 s of slices between inactivity-monitor touches


def is_interrupt_requested(agent: Any) -> bool:
    """Strict ``True`` check for the declared ``agent._interrupt_requested`` field, so a ``MagicMock``
    double's truthy auto-attribute never reads as interrupted."""
    return agent._interrupt_requested is True


def abort_turn_on_interrupt(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int, *,
    abort_message: str, interrupt_text: str,
) -> dict[str, Any]:
    """Announce ``abort_message``, close any open tool sequence with ``interrupt_text``,
    persist, clear the interrupt and return the ``interrupted`` result dict (with a leftover
    ``pending_steer`` unless the interrupt is the user's own Stop)."""
    agent._vprint(f"{agent.log_prefix}⚡ {abort_message}", force=True, diagnostic=True)
    # Empty-response recovery can leave a synthetic assistant+nudge pair after an
    # already-executed tool result. Strip only that request-local scaffold before
    # closing, so this exit owner can persist its specific interrupt reason.
    agent._drop_trailing_empty_response_scaffolding(messages)
    from agent.interrupt_control import take_back_undispatched_steers
    take_back_undispatched_steers(agent, messages)
    close_interrupted_tool_sequence(messages, interrupt_text, stopped=True)
    from agent.turn_usage import flush_pending_moa_usage
    flush_pending_moa_usage(agent, interrupt=True)
    agent._persist_session(messages, conversation_history)
    result = {
        "final_response": interrupt_text, "messages": messages, "api_calls": api_call_count,
        "completed": False, "interrupted": True,
    }
    # This early return bypasses ``finalize_turn``, so it must carry the interrupting message
    # itself: the gateway re-queues it as the user's next turn and reads restart/shutdown
    # reasons from it. Read it before ``settle_turn_end`` wipes it.
    if interrupt_message := getattr(agent, "_interrupt_message", None):
        result["interrupt_message"] = interrupt_message
    # A system producer's stop is attributed to it; settle_turn_end below clears the issuer.
    from agent.interrupt_control import interrupted_by_system_reason
    if system_reason := interrupted_by_system_reason(agent):
        result["turn_exit_reason"] = system_reason
    # Only the user's own Stop drops a pending steer (hard-cancel semantics). Any other interrupt
    # (an incoming message, a watchdog) ends the turn the way the finalizer does: a ticketless
    # steer is handed back as the next user turn and a ticketed transfer stays buffered for its
    # owner to withdraw. This exit never reaches the finalizer, so the hand-back happens here.
    _leftover_steer = settle_turn_end(agent).leftover
    if _leftover_steer:
        result["pending_steer"] = _leftover_steer
    return result


def settle_turn_end(agent: Any) -> TurnEndSettlement:
    """Settle a turn's interrupt and leftover steer (``settle_turn_end_steer``) at either turn-end exit (this
    module's interrupt exit, the finalizer). The person's Stop also ends the route's open provider outage."""
    from agent.interrupt_control import settle_turn_end_steer
    settlement = settle_turn_end_steer(agent)
    if settlement.user_stop:
        from agent.provider_outage_budget import close_on_user_stop
        close_on_user_stop(agent)
    return settlement


def end_turn_on_interrupt(
    agent: Any, _retry: Optional[TurnRetryState], *, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int, abort_message: str, interrupt_text: str,
) -> Optional[dict[str, Any]]:
    """A pending interrupt's exit: ``None`` with ``_retry.restart_with_redirected_messages`` armed
    when it carries a redirect, else the ``interrupted`` result dict."""
    if _retry is not None and agent.clear_interrupt(preserve_redirect=True):
        from agent.turn_usage import flush_pending_moa_usage
        flush_pending_moa_usage(agent, interrupt=True)
        _retry.restart_with_redirected_messages = True
        return None
    return abort_turn_on_interrupt(
        agent, messages, conversation_history, api_call_count,
        abort_message=abort_message, interrupt_text=interrupt_text,
    )


def end_turn_on_compression_interrupt(
    agent: Any, _retry: Optional[TurnRetryState], *, messages: list[dict[str, Any]],
    conversation_history: Any, api_call_count: int,
) -> Optional[dict[str, Any]]:
    """``end_turn_on_interrupt`` for a Stop that landed while overflow recovery compacted or shrank
    the request: a pass cut short proves nothing about the history, so the turn ends interrupted."""
    return end_turn_on_interrupt(
        agent, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected while reducing an oversized request, aborting.",
        interrupt_text="Operation interrupted: reducing the request after the provider rejected its size.",
    )


def interruptible_backoff_sleep(
    agent: Any, wait_time: float, _retry: Optional[TurnRetryState], *,
    messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int,
    abort_message: str, interrupt_text: str, activity_label: str,
) -> Optional[dict[str, Any]]:
    """Sleep ``wait_time`` in 200 ms slices so interrupts are honoured promptly, touching
    activity every ~30 s so the gateway's inactivity monitor knows we are alive. Returns
    ``end_turn_on_interrupt``'s verdict on interrupt (a zero wait still honours a pending Stop),
    else ``None``. Timed on ``deadline_clock``: a wall-clock correction neither cuts nor stretches
    the wait, and a wait that ran out while the machine slept ends on wake."""
    started = hermes_time.deadline_clock()
    sleep_end = started + wait_time
    _touch_counter = 0
    while True:
        if is_interrupt_requested(agent):
            turn_retry_receipt.note_attempt(agent, "provider_delay", waited_s=hermes_time.deadline_clock() - started)
            stopped = end_turn_on_interrupt(
                agent, _retry, messages=messages, conversation_history=conversation_history,
                api_call_count=api_call_count, abort_message=abort_message, interrupt_text=interrupt_text,
            )
            if stopped is not None:
                turn_retry_receipt.resolve(agent, "provider_delay", turn_retry_receipt.STOPPED)
            return stopped
        now = hermes_time.deadline_clock()
        if now >= sleep_end:
            turn_retry_receipt.note_attempt(agent, "provider_delay", waited_s=now - started)
            break
        time.sleep(_SLEEP_SLICE_S)
        _touch_counter += 1
        if _touch_counter % _TOUCH_EVERY_SLICES == 0:
            remaining = max(0, int(sleep_end - hermes_time.deadline_clock()))
            agent._touch_activity(f"{activity_label}, {remaining}s remaining")
    # A long wait can outlive a short-lived credential (the free tier's JWT lives 15 minutes), and
    # the per-iteration pre-expiry adoption does not run between retries.
    agent._adopt_nous_key_before_expiry()
    return None


def restart_after_compression(
    agent: Any, _retry: TurnRetryState, *, messages: list[dict[str, Any]], conversation_history: Any,
    api_call_count: int,
) -> Optional[dict[str, Any]]:
    """Arm the compressed-request restart at once: the provider rejected the request's size, so there is
    nothing to wait out. A pending Stop ends the turn with the ``interrupted`` result instead, and a
    pending redirect arms its own restart."""
    if is_interrupt_requested(agent):
        return end_turn_on_interrupt(
            agent, _retry, messages=messages, conversation_history=conversation_history,
            api_call_count=api_call_count,
            abort_message="Interrupt detected before retrying after context compression, aborting.",
            interrupt_text="Operation interrupted: waiting to retry after context compression.",
        )
    _retry.restart_with_compressed_messages = True
    return None
