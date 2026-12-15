"""The unknown-outcome record a restart-resume note carries for the interrupted turn's unanswered tool calls.

Before the model sees the history, sequence repair (``session_rules.turns._prune_unanswered_tool_calls``)
drops a tool call with no recorded result, name and id included. The resume note tells the model to
inspect such a call before retrying it, so the note itself names each one; without it the model cannot
tell "never attempted" from "possibly done" (an order submitted, a message sent).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from gateway.session_transcript import TranscriptReadError
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, coalesce_tool_call_id, message_uid_or_none, tool_call_id_variants, tool_result_id_variants, uid_list,
)

# Enough of each call's arguments to identify the action; the note is not a transcript.
_ARGS_CHARS = 300
_MAX_CALLS = 8


def _last_user_uid(history: Sequence[dict]) -> str | None:
    for row in reversed(history):
        if row.get('role') == 'user':
            uid = message_uid_or_none(row)
            absorbed = uid_list(row.get(ABSORBED_MESSAGE_UIDS))
            return absorbed[-1] if uid and absorbed else uid
    return None


def _without_chatter(history):
    return [m for m in history if not (m.get('role') == 'user' and m.get('observed') and m.get('content'))]


def resume_evidence_history(store, entry, ctx, agent_history, *, separate_observed: bool):
    snapshot = ctx.history or ()
    uid = _last_user_uid(snapshot)
    if not uid or not ctx.session_id or getattr(entry, 'session_id', None) != ctx.session_id:
        return agent_history
    try:
        raw = store.load_transcript(ctx.session_id, repair_alternation=False)
    except TranscriptReadError:
        return agent_history
    if _last_user_uid(raw) != uid:
        return agent_history
    if separate_observed:
        addressed = _last_user_uid(_without_chatter(snapshot))
        raw = _without_chatter(raw)
        if not addressed or _last_user_uid(raw) != addressed:
            return agent_history
    return [m for m in raw if m.get('role') not in {'system', 'session_meta'}]


def _call_line(tc: Any) -> str:
    fn = tc.get("function") if isinstance(tc, dict) else None
    fn = fn if isinstance(fn, dict) else {}
    args = fn.get("arguments")
    args = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    if len(args) > _ARGS_CHARS:
        args = args[:_ARGS_CHARS] + "…"
    return f"- {fn.get('name') or '(unnamed tool)'} {args} (call id {coalesce_tool_call_id(tc) or 'unknown'})"


def unanswered_tool_calls_record(history: Sequence[dict]) -> str:
    """Name each tool call of the interrupted turn (after the last user row) that has no result in the
    tool run right after it, as a note suffix; ``""`` when every call was answered."""
    start = max((i + 1 for i, m in enumerate(history) if isinstance(m, dict) and m.get("role") == "user"), default=0)
    lines: list[str] = []
    turn = list(history[start:])
    for i, msg in enumerate(turn):
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls")):
            continue
        answered: set[str] = set()
        for follower in turn[i + 1:]:
            if not (isinstance(follower, dict) and follower.get("role") == "tool"):
                break
            answered.update(tool_result_id_variants(follower.get("tool_call_id")))
        lines += [_call_line(tc) for tc in msg["tool_calls"] if not tool_call_id_variants(tc) & answered]
    if not lines:
        return ""
    more = f"\n- … and {len(lines) - _MAX_CALLS} more" if len(lines) > _MAX_CALLS else ""
    return ("\n\nThese tool calls of the interrupted turn have NO recorded result (outcome UNKNOWN; they may have "
            "run) and are not shown in the history:\n" + "\n".join(lines[:_MAX_CALLS]) + more)
