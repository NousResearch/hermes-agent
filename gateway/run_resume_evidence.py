"""The unknown-outcome record a restart-resume note carries for the interrupted turn's unanswered tool calls.

Before the model sees the history, sequence repair (``session_rules.turns._prune_unanswered_tool_calls``)
drops a tool call with no recorded result, name and id included. The resume note tells the model to
inspect such a call before retrying it, so the note itself names each one; without it the model cannot
tell "never attempted" from "possibly done" (an order submitted, a message sent).

``resume_evidence_history`` supplies the rows that still hold those calls: the stored transcript read
before alternation repair. ``unanswered_tool_calls_record`` names the interrupted turn's calls in them that
have no result of their own there, and those the replay history does not show with a result (for an id
several calls share, only when the replay keeps every one those rows answer), up to 8, then a count; or
says it cannot list them when that read failed.
A profile's custom note (``gateway.resume_recovery_note``) places that record with ``{calls}``
(``render_recovery_note``).
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any, Sequence

from agent.replay_cleanup import strip_interrupted_tool_tails
from gateway.session_transcript import TranscriptReadError
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, coalesce_tool_call_id, message_uid_or_none, repair_message_sequence, tool_call_id_variants,
    tool_result_id_variants, uid_list,
)

logger = logging.getLogger(__name__)

# Enough of each call's arguments to identify the action; the note is not a transcript.
_ARGS_CHARS = 300
_MAX_CALLS = 8
_UNREAD_RECORD = ("\n\nWhether the interrupted turn made tool calls could not be read back; any action requested "
                  "after the last user message may have run. Inspect state before repeating it.")


def _last_user_uid(history: Sequence[dict]) -> str | None:
    for row in reversed(history):
        if row.get('role') == 'user':
            uid = message_uid_or_none(row)
            # A repaired snapshot merges user;user into one row; the raw read's last user is its last absorbed uid.
            absorbed = uid_list(row.get(ABSORBED_MESSAGE_UIDS))
            return absorbed[-1] if uid and absorbed else uid
    return None


def _without_chatter(history):
    return [m for m in history if not (m.get('role') == 'user' and m.get('observed') and m.get('content'))]


class _UnreadTranscript(list):
    """The loaded history standing in for a transcript that could not be read: its repair already dropped
    the unanswered calls, so the note must say it cannot list them instead of reading as every call answered."""


def resume_evidence_history(store, entry, ctx, agent_history, *, separate_observed: bool):
    """The stored transcript before alternation repair, for the resume note. Falls back to ``agent_history``
    when the rows cannot be matched to the loaded snapshot's turn (no message uid, other session, other last
    user or addressed message), and marks the fallback when the read itself fails."""
    snapshot = ctx.history or ()
    uid = _last_user_uid(snapshot)
    if not uid or not ctx.session_id or getattr(entry, 'session_id', None) != ctx.session_id:
        return agent_history
    try:
        raw = store.load_transcript(ctx.session_id, repair_alternation=False)
    except TranscriptReadError:
        logger.warning("Resume note for session %s cannot list the interrupted turn's tool calls (transcript read "
                       "failed); the note tells the model to inspect state before repeating any action", ctx.session_id)
        return _UnreadTranscript(agent_history)
    # Observed chatter appended after the snapshot changes the raw last uid; the addressed-message check decides.
    if not separate_observed and _last_user_uid(raw) != uid:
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


def _last_turn(history: Sequence[dict]) -> list[dict]:
    start = max((i + 1 for i, m in enumerate(history) if isinstance(m, dict) and m.get("role") == "user"), default=0)
    return [m for m in history[start:] if isinstance(m, dict)]


def _shown_calls(history: Sequence[dict], *, replay: bool = False) -> list[tuple[int, frozenset[str]]]:
    # ``(id() of the call in history, its id variants)`` per call the replay shows answered: the call survives
    # its sequence repair and takes one result of the tool run right after it (a Codex interim survives
    # without one, unanswered). Calls merged from several rows give a shared id's result to the latest row,
    # the one it follows. ``replay`` also drops the interrupted read-only blocks the request copy drops after
    # repair merges them (``build_api_messages``), so neither read of such a block counts as shown.
    rows = _last_turn(history)
    turn = copy.deepcopy(rows)
    origin = {id(copied): (row, id(stored)) for row, (msg, raw) in enumerate(zip(turn, rows))
              for copied, stored in zip(msg.get("tool_calls") or (), raw.get("tool_calls") or ())}
    repair_message_sequence(None, turn)
    if replay:
        turn = strip_interrupted_tool_tails(turn)
    shown: list[tuple[int, frozenset[str]]] = []
    for i, msg in enumerate(turn):
        if msg.get("role") != "assistant":
            continue
        results: list[frozenset[str]] = []
        for follower in turn[i + 1:]:
            if follower.get("role") != "tool":
                break
            results.append(tool_result_id_variants(follower.get("tool_call_id")))
        for tc in sorted(msg.get("tool_calls") or (), key=lambda call: -origin[id(call)][0]):
            ids = tool_call_id_variants(tc)
            hit = next((n for n, result in enumerate(results) if result & ids), None)
            if hit is not None:
                del results[hit]
                shown.append((origin[id(tc)][1], ids))
    return shown


def unanswered_tool_calls_record(history: Sequence[dict], shown: Sequence[dict] | None = None) -> str:
    """Name tool calls of the interrupted turn (after the last user row of ``history``) as a note suffix;
    ``""`` when it names none. ``shown`` is the replay history (default ``history``). A call is left out
    only when that occurrence in ``history`` survives sequence repair with a result of its own and
    ``shown`` keeps an answered call with a matching id; each answered call of ``shown`` leaves out at
    most one such occurrence, the first in ``history`` order. So a call with no result of its own in
    ``history`` is named even when ``shown`` pairs it with an orphan-recovery result, and while ``shown``
    keeps every call ``history`` answers, an id reused in another round of the turn never hides a call
    the model does not see answered. An unread transcript gives the could-not-read sentence instead."""
    if isinstance(history, _UnreadTranscript):
        return _UNREAD_RECORD
    answered = _shown_calls(history)
    own = {call for call, _ in answered}
    unclaimed = [ids for _, ids in _shown_calls(history if shown is None else shown, replay=True)]
    lines: list[str] = []
    for msg in _last_turn(history):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            ids = tool_call_id_variants(tc)
            claim = next((n for n, shown_ids in enumerate(unclaimed) if shown_ids & ids), None)
            if claim is None or id(tc) not in own:
                lines.append(_call_line(tc))
            else:
                del unclaimed[claim]
    if not lines:
        return ""
    more = f"\n- … and {len(lines) - _MAX_CALLS} more" if len(lines) > _MAX_CALLS else ""
    return ("\n\nThese tool calls of the interrupted turn have no result in the history (outcome UNKNOWN; they "
            "may have run):\n" + "\n".join(lines[:_MAX_CALLS]) + more)


def render_recovery_note(template: str, reason_phrase: str, message: str, calls: str) -> str:
    """A custom recovery note: ``{reason}``, ``{message}`` and ``{calls}`` substituted in one pass (any other
    brace text stays literal). A non-empty *calls* record the template does not place follows the note
    text, and a *message* it does not place follows as the built-in note's does."""
    values = {"reason": reason_phrase, "message": message, "calls": calls}
    note = re.sub(r"\{(reason|message|calls)\}", lambda m: values[m.group(1)], template)
    if "{calls}" not in template:
        note += calls
    return note + (f"\n\n{message}" if message and "{message}" not in template else "")
