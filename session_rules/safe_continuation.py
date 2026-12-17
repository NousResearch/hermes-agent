"""Deterministic eligibility rules for automatic answer-only continuation (D4).

Automatic continuation after a lost turn is allowed ONLY when stored transcript evidence proves:
1. No unverified detached-worker hold, no user Stop, no pending approval/clarify/wait, and no
   already-started post-tool follow-up.
2. Every tool round in the turn was strictly serial (one tool call per assistant message) and
   every tool call has its matching verified stored tool result.
3. The turn stops right on that verified tool result — no final answer is stored yet and no
   post-tool assistant step has started.

Anything uncertain pauses for human review rather than guessing or repeating an action.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from session_rules.turns import coalesce_tool_call_id


@dataclass(frozen=True, slots=True)
class SafeContinuationVerdict:
    """Decision from inspecting one lost turn's stored messages."""

    eligible: bool
    reason: str
    completed_tool_call_ids: tuple[str, ...] = ()


def _is_machinery_row(msg: Mapping[str, Any]) -> bool:
    return bool(msg.get("display_kind"))


def _has_nonempty_text(msg: Mapping[str, Any]) -> bool:
    content = msg.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, Mapping) and part.get("type") == "text" and bool(str(part.get("text") or "").strip())
            for part in content
        )
    return False


def _tool_call_id_of(tc: Any) -> str:
    raw = coalesce_tool_call_id(tc)
    return raw.strip() if isinstance(raw, str) else ""


def evaluate_safe_continuation(
    turn_messages: Sequence[Mapping[str, Any]],
    *,
    has_unverified_hold: bool = False,
    user_stopped: bool = False,
    pending_wait: bool = False,
    followup_started: bool = False,
) -> SafeContinuationVerdict:
    """Return whether *turn_messages* (starting at the turn's user row) is provably safe to
    auto-continue in answer-only mode."""
    if has_unverified_hold:
        return SafeContinuationVerdict(False, "unverified_worker_hold")
    if user_stopped:
        return SafeContinuationVerdict(False, "user_stopped")
    if pending_wait:
        return SafeContinuationVerdict(False, "pending_wait")
    if followup_started:
        return SafeContinuationVerdict(False, "followup_already_started")

    rows = [m for m in (turn_messages or ()) if isinstance(m, Mapping) and not _is_machinery_row(m)]
    if not rows or rows[0].get("role") != "user":
        return SafeContinuationVerdict(False, "missing_turn_anchor")

    awaiting: str | None = None
    completed: list[str] = []
    seen_ids: set[str] = set()
    last_role = "user"

    for msg in rows[1:]:
        role = msg.get("role")
        if role == "user":
            return SafeContinuationVerdict(False, "unexpected_user_row")
        if role == "assistant":
            if awaiting is not None:
                return SafeContinuationVerdict(False, "unanswered_tool_call")
            tool_calls = msg.get("tool_calls") or ()
            if not tool_calls:
                if _has_nonempty_text(msg):
                    return SafeContinuationVerdict(False, "already_answered", tuple(completed))
                return SafeContinuationVerdict(False, "followup_already_started", tuple(completed))
            if len(tool_calls) != 1:
                return SafeContinuationVerdict(False, "parallel_tool_round", tuple(completed))
            tc_id = _tool_call_id_of(tool_calls[0])
            if not tc_id or tc_id in seen_ids:
                return SafeContinuationVerdict(False, "unidentified_tool_call", tuple(completed))
            seen_ids.add(tc_id)
            awaiting = tc_id
            last_role = "assistant"
            continue
        if role == "tool":
            tc_id = str(msg.get("tool_call_id") or "").strip()
            if awaiting is None or not tc_id or tc_id != awaiting:
                return SafeContinuationVerdict(False, "unmatched_tool_result", tuple(completed))
            completed.append(tc_id)
            awaiting = None
            last_role = "tool"
            continue
        return SafeContinuationVerdict(False, "unexpected_message_role", tuple(completed))

    if awaiting is not None:
        return SafeContinuationVerdict(False, "unanswered_tool_call", tuple(completed))
    if not completed:
        return SafeContinuationVerdict(False, "no_verified_tool_result")
    if last_role != "tool":
        return SafeContinuationVerdict(False, "followup_already_started", tuple(completed))
    return SafeContinuationVerdict(True, "verified_post_tool_answer_only", tuple(completed))
