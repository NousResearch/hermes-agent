"""A provider-rejected request that no pass could shrink: does the turn wait, or is it exhausted?

``overflow_hold`` is the one answer. Exhausting a turn makes the gateway reset the session, so it needs proof: a
held lock or a latch that lapses on its own clock is never that. The other functions keep the bookkeeping the
answer reads (``CompactionTurnState``: the deferral streak, the cooldown-resend record and the overflow undercount).
"""

from __future__ import annotations

import time
from typing import Any, Protocol, assert_never, runtime_checkable

from agent.compaction.turn.preflight_flow import _cooldown_seconds
from agent.compaction.types import Refuse, WaitInFlight


def overflow_hold(agent: Any, request_tokens: int, signal: str | None) -> WaitInFlight | Refuse:
    """The shared verdict (``CompactionSession.evaluate``) on a provider-proven overflow that *signal* left unshrunk.

    *signal* is ``"lock"`` (another path holds the compaction lock) or a block reason: the one the pass
    published, the one admission declined with, or the one the session's ``on_overflow`` verdict named; None is
    no excuse, so the request is exhausted. A block that can be re-armed every turn (``unread_rows``) defers a
    bounded number of consecutive overflow turns. Only those deferrals count, in the agent's
    ``CompactionTurnState`` under the current session stamp; a lock wait, a self-clearing pause, a committed
    compaction on any path, an answered request (with usage or without) or a session-state reset clears the
    streak; a pass that committed nothing does not (``note_overflow_progress``)."""
    if not signal:
        return Refuse("unshrinkable", exhausted=True)
    from agent.compaction.decision import CompactionSnapshot, self_clearing
    from agent.compaction.turn.admission import compaction_turn_state, decision_session, session_stamp

    session = decision_session(agent)
    state, stamp = compaction_turn_state(agent), session_stamp(agent)
    lock = signal == "lock"
    storage_block = not lock and not self_clearing(signal)  # re-armed every turn while rows cannot be read
    decision = session.evaluate(
        CompactionSnapshot(
            prompt_tokens=request_tokens, threshold_tokens=session.policy.threshold,
            context_window=session.policy.context_length, strategy="sync", prepared_enabled=False, lock_held=lock,
            turn_fits_window=False, has_pending_prepared=False, is_overflow=True,
            new_messages_since_last_compaction=0,
            overflow_deferrals=state.deferral_streak(stamp) if storage_block else 0,
        ),
        # The admission is given, so the session reads no latch.
        now_monotonic=time.monotonic(), now_wall=time.time(), admission=(False, None if lock else signal),
    )
    if not decision.is_benign_deferral:
        return Refuse(decision.reason, exhausted=True)
    state.note_overflow_deferral(stamp, storage_block=storage_block)
    if decision.action == "defer_lock":
        return WaitInFlight(holder="another path")  # the pass reports a held lock, not whose it is
    return Refuse(decision.reason, exhausted=False)


def deferral_reason(hold: WaitInFlight | Refuse) -> str | None:
    """The ``compression_deferred`` reason *hold* ends the turn with; None when the turn may exhaust."""
    match hold:
        case WaitInFlight():
            return "lock"
        case Refuse(exhausted=exhausted):
            return None if exhausted else "transient_block"
        case _:
            assert_never(hold)


def overflow_noop_deferral_reason(agent: Any, request_tokens: int, signal: str | None) -> str | None:
    """``"lock"`` / ``"transient_block"`` when ``overflow_hold`` says the turn only has to wait; None when it may
    exhaust."""
    return deferral_reason(overflow_hold(agent, request_tokens, signal))


def _overflow_deferral_streak(agent: Any) -> int:
    """Consecutive ``unread_rows`` overflow deferrals counted since the agent's last session-state reset. A
    run counted before a ``/new``, ``/resume`` or ``/branch`` (or before a switch away and back) is not this
    session's run."""
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp

    return compaction_turn_state(agent).deferral_streak(session_stamp(agent))


def note_overflow_progress(agent: Any) -> None:
    """The conversation moved forward: a compaction committed or the provider answered a request. Ends any
    run of ``unread_rows`` overflow deferrals and forgets a request resent through a summary cooldown.
    Called by the one place each event happens (the compaction commit and the accepted-response ledger),
    so every compaction path and every reply, with usage or without, clears the same state."""
    from agent.compaction.turn.admission import compaction_turn_state

    compaction_turn_state(agent).note_overflow_progress()


def note_cooldown_resend(agent: Any, cooldown: Any) -> None:
    """A provider-rejected request is resent during a summary cooldown because the local estimate says it
    now fits. Remember the window it was judged against and when the cooldown lapses."""
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp

    compaction_turn_state(agent).record_cooldown_resend(
        session_stamp(agent), int(agent.context_compressor.context_length or 0),
        time.monotonic() + _cooldown_seconds(cooldown),
    )


@runtime_checkable
class _KeepsUndercount(Protocol):
    """A ``CompactionTurnState`` with the undercount. A process started before ``hermes update`` holds the older,
    slotted class: nothing is recorded there and the forced pass runs as it did."""

    def record_overflow_undercount(self, stamp: tuple[Any, int], undercount: int | None) -> None: ...
    def undercount(self, stamp: tuple[Any, int]) -> int | None: ...


def note_overflow_undercount(agent: Any, undercount: int | None) -> None:
    """Remember how far the local estimate fell short of the prompt the provider just rejected; None when that
    rejection does not vouch for the window Hermes knows."""
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp

    state = compaction_turn_state(agent)
    if isinstance(state, _KeepsUndercount):
        state.record_overflow_undercount(session_stamp(agent), undercount)


def rebuilt_request_fits_window(agent: Any, request_tokens: int) -> bool:
    """After a provider overflow: does the rebuilt request fit the window, corrected by what the estimate missed on
    the rejected one and with the output cap it will carry? False when the undercount or that cap is unknown."""
    from agent.compaction.modes.prepared import _next_output_reserve
    from agent.compaction.persistence.locks import request_exceeds_model_window
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp

    state = compaction_turn_state(agent)
    undercount = state.undercount(session_stamp(agent)) if isinstance(state, _KeepsUndercount) else None
    if undercount is None:
        return False
    reserve = _next_output_reserve(agent)
    # The reserve already includes the configured cap, so not ``request_fits_with_output_reserve``, which adds it.
    return reserve is not None and request_exceeds_model_window(agent, request_tokens + undercount + reserve) is False


def cooldown_resend_deferral(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int,
) -> dict[str, Any] | None:
    """The provider rejected again a request that was resent during a summary cooldown on a local fit
    estimate. While the cooldown holds and the provider stated no smaller window than the one the resend
    was judged against, compressing now would buy the summary calls the cooldown exists to prevent, and
    exhausting would reset a chat that only has to wait: defer the turn (``transient_block``). Returns the
    deferred turn result, or None when recovery should proceed. Consumes the record either way."""
    from agent.compaction.turn.admission import compaction_turn_state, session_stamp

    state = compaction_turn_state(agent)
    if state.overflow_cooldown_resend is None:
        return None
    record = state.take_cooldown_resend(session_stamp(agent), time.monotonic())
    # A smaller window stated since the resend: compressing to it is real progress.
    if record is None or int(agent.context_compressor.context_length or 0) < record.window:
        return None
    from agent.conversation_loop import _compression_deferred_result

    agent._persist_session(messages, conversation_history)
    return _compression_deferred_result(agent, messages, api_call_count, reason="transient_block")
