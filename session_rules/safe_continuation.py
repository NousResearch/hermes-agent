"""Eligibility check for finishing a lost turn with an answer-only step.

A lost turn may be finished by an answer-only step (no new tool call) ONLY when:
1. The caller read every safety fence (detached-worker hold, user Stop, pending approval / clarify /
   wait, post-tool follow-up already started) and passes each as False. A fence the caller could not
   read is ``None`` and refuses.
2. In its stored rows every tool round was serial (one call per assistant row) and every call has a
   stored tool row with the matching id that records no cancelled, interrupted, timed-out or
   unknown-effect outcome.
3. No assistant row follows the last tool row: no stop mark and no hidden or visible post-tool step.
   Producer bookkeeping user rows (MACHINERY_DISPLAY_KINDS) are skipped wherever they appear, so one
   may follow the last tool row.

Anything uncertain refuses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from session_rules.display_kinds import MACHINERY_DISPLAY_KINDS
from session_rules.machinery_kind import effective_machinery_kind
from session_rules.tool_outcomes import is_unfinished_tool_result
from session_rules.turns import coalesce_tool_call_id


class ContinuationReason(StrEnum):
    ELIGIBLE = "verified_post_tool_answer_only"
    FENCE_UNREADABLE = "fence_unreadable"
    UNVERIFIED_WORKER_HOLD = "unverified_worker_hold"
    USER_STOPPED = "user_stopped"
    PENDING_WAIT = "pending_wait"
    FOLLOWUP_ALREADY_STARTED = "followup_already_started"
    MISSING_TURN_ANCHOR = "missing_turn_anchor"
    MALFORMED_ROW = "malformed_row"
    UNEXPECTED_USER_ROW = "unexpected_user_row"
    UNEXPECTED_MESSAGE_ROLE = "unexpected_message_role"
    ALREADY_ANSWERED = "already_answered"
    PARALLEL_TOOL_ROUND = "parallel_tool_round"
    UNIDENTIFIED_TOOL_CALL = "unidentified_tool_call"
    UNANSWERED_TOOL_CALL = "unanswered_tool_call"
    UNMATCHED_TOOL_RESULT = "unmatched_tool_result"
    UNVERIFIED_TOOL_RESULT = "unverified_tool_result"
    NO_VERIFIED_TOOL_RESULT = "no_verified_tool_result"


@dataclass(frozen=True, slots=True)
class SafeContinuationVerdict:
    eligible: bool
    reason: ContinuationReason
    completed_tool_call_ids: tuple[str, ...] = ()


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


def _carries_stop_mark(msg: Mapping[str, Any]) -> bool:
    # close_interrupted_tool_sequence(stopped=True) and an interrupted partial reply store this mark.
    metadata = msg.get("display_metadata")
    return msg.get("finish_reason") == "interrupted" or (
        isinstance(metadata, Mapping) and metadata.get("interrupted") is True)


def _fence_reason(fences: Sequence[tuple[bool | None, ContinuationReason]]) -> ContinuationReason | None:
    for value, reason in fences:
        if value is True:
            return reason
    if any(value is not False for value, _ in fences):
        return ContinuationReason.FENCE_UNREADABLE
    return None


def _answer_step_reason(msg: Mapping[str, Any]) -> ContinuationReason:
    """A visible reply already answered the turn; a hidden or empty row (a held reply, a placeholder)
    is a post-tool step that started."""
    if msg.get("display_kind") is None and _has_nonempty_text(msg):
        return ContinuationReason.ALREADY_ANSWERED
    return ContinuationReason.FOLLOWUP_ALREADY_STARTED


def _scan_turn(rows: Sequence[Any]) -> tuple[ContinuationReason, tuple[str, ...]]:
    awaiting: str | None = None
    completed: list[str] = []
    for msg in rows[1:]:
        if not isinstance(msg, Mapping):
            return ContinuationReason.MALFORMED_ROW, tuple(completed)
        role = msg.get("role")
        if role == "user":
            if effective_machinery_kind(msg.get("display_kind"), msg.get("display_metadata")) in MACHINERY_DISPLAY_KINDS:
                continue
            return ContinuationReason.UNEXPECTED_USER_ROW, tuple(completed)
        if role == "assistant":
            if _carries_stop_mark(msg):
                return ContinuationReason.USER_STOPPED, tuple(completed)
            if awaiting is not None:
                return ContinuationReason.UNANSWERED_TOOL_CALL, tuple(completed)
            tool_calls = msg.get("tool_calls") or ()
            if not tool_calls:
                return _answer_step_reason(msg), tuple(completed)
            if len(tool_calls) != 1:
                return ContinuationReason.PARALLEL_TOOL_ROUND, tuple(completed)
            awaiting = coalesce_tool_call_id(tool_calls[0])
            if not awaiting or awaiting in completed:
                return ContinuationReason.UNIDENTIFIED_TOOL_CALL, tuple(completed)
            continue
        if role != "tool":
            return ContinuationReason.UNEXPECTED_MESSAGE_ROLE, tuple(completed)
        if awaiting is None or str(msg.get("tool_call_id") or "").strip() != awaiting:
            return ContinuationReason.UNMATCHED_TOOL_RESULT, tuple(completed)
        if is_unfinished_tool_result(msg):
            return ContinuationReason.UNVERIFIED_TOOL_RESULT, tuple(completed)
        completed.append(awaiting)
        awaiting = None
    if awaiting is not None:
        return ContinuationReason.UNANSWERED_TOOL_CALL, tuple(completed)
    if not completed:
        return ContinuationReason.NO_VERIFIED_TOOL_RESULT, ()
    return ContinuationReason.ELIGIBLE, tuple(completed)


def evaluate_safe_continuation(
    stored_rows: Sequence[Any],
    *,
    has_unverified_hold: bool | None,
    user_stopped: bool | None,
    pending_wait: bool | None,
    followup_started: bool | None,
) -> SafeContinuationVerdict:
    """Whether one lost turn may be finished by an answer-only step.

    ``stored_rows`` are the turn's rows exactly as stored, starting at its user row: a read with
    ``repair_alternation=False``, never the replay a request is built from. That repair prunes calls
    with no stored result, so a partly stored parallel batch would read as a finished serial round.
    Each fence is True (set), False (read and not set) or None (could not be read)."""
    fence = _fence_reason((
        (has_unverified_hold, ContinuationReason.UNVERIFIED_WORKER_HOLD),
        (user_stopped, ContinuationReason.USER_STOPPED),
        (pending_wait, ContinuationReason.PENDING_WAIT),
        (followup_started, ContinuationReason.FOLLOWUP_ALREADY_STARTED),
    ))
    if fence is not None:
        return SafeContinuationVerdict(False, fence)
    rows = list(stored_rows)
    if not rows or not isinstance(rows[0], Mapping) or rows[0].get("role") != "user":
        return SafeContinuationVerdict(False, ContinuationReason.MISSING_TURN_ANCHOR)
    reason, completed = _scan_turn(rows)
    return SafeContinuationVerdict(reason is ContinuationReason.ELIGIBLE, reason, completed)
