"""Goal-continuation events in the per-session FIFO: recognising them and dropping the ones a
committed goal command was authorized to drop.

``_goal_round`` is the goal round a continuation serves (``session_rules.automation.goal_round_key``:
the goal's identity and its round, digested so no goal text lands in an admission id). A queued
continuation that predates rounds carries none.

Cleanup is a separate authority from the mutation that requests it. ``/goal clear`` protects the
durable ROW with a compare-and-set, but the purge it asks for runs later, when the queue may hold a
continuation belonging to a goal that replaced the cleared one. So the purge is scoped to the round
the command committed against, and an absent or refused mutation authorizes nothing at all.
"""

from __future__ import annotations

from typing import Any

_GOAL_CONTINUATION_PREFIX = "[Continuing toward your standing goal]\nGoal:"


def is_goal_continuation_event(event_or_text: Any) -> bool:
    """True for synthetic /goal continuation turns (so pause/clear can spare real /queue items)."""
    if getattr(event_or_text, "_goal_round", None):
        return True
    text = getattr(event_or_text, "text", event_or_text) or ""
    return str(text).startswith(_GOAL_CONTINUATION_PREFIX)


def is_authorized_goal_round(event: Any, round_key: str) -> bool:
    """True when the event belongs to the exact goal round the command committed against.

    A pre-round (legacy) wake carries no round: it is treated as belonging to the current goal,
    which is the round being cleaned up, so legacy queues still drain.
    """
    event_round = getattr(event, "_goal_round", None)
    return event_round is None or event_round == round_key


def clear_pending_continuations(session_key: str, adapter: Any, overflow_queue: Any,
                                peek_session_state: Any, round_key: str | None = None) -> int:
    """Remove queued synthetic /goal continuations for one session; real /queue items are kept.

    ``round_key`` is the goal the command actually committed against. Scoped to it, a wake queued
    for a LATER goal survives: the command ended the goal it names, not whatever replaced it while
    the result was in flight. Without a round key no purge is authorized at all — an absent target
    and a refused mutation both authorize nothing, and a route-wide deletion is exactly the
    authority that must not exist.

    ``overflow_queue`` and ``peek_session_state`` are the runner's own FIFO accessors, passed in so
    this module needs no runner (and no import cycle).
    """
    if round_key is None:
        return 0
    removed = 0
    pending_slot = getattr(adapter, "_pending_messages", None) if adapter is not None else None
    if isinstance(pending_slot, dict):
        pending_event = pending_slot.get(session_key)
        if is_goal_continuation_event(pending_event) and is_authorized_goal_round(pending_event, round_key):
            pending_slot.pop(session_key, None)
            removed += 1

    overflow = overflow_queue(session_key)
    if overflow:
        kept = [e for e in overflow
                if not (is_goal_continuation_event(e) and is_authorized_goal_round(e, round_key))]
        removed += len(overflow) - len(kept)
        peek_session_state(session_key).conversation.queued_events = kept
    return removed


__all__ = [
    "clear_pending_continuations",
    "is_authorized_goal_round",
    "is_goal_continuation_event",
]
