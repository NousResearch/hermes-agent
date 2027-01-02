"""The model-only note a re-sent request carries when its earlier attempt failed after tools ran.

``/retry`` cuts the failed turn, tool calls and results included, and sends the user's text again, so the
model would do all of it a second time. Every surface cuts the turn by marking its rows rewound, so the
note is read back from the store when the re-sent turn starts. It rides the user row's ``api_content``
sidecar like the other per-turn notes: later turns replay the same bytes and no surface shows it.
"""

from __future__ import annotations

import itertools
import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from agent.compaction.stubs import _unwrapped
from agent.display import _detect_tool_failure
from agent.subagents.effect_fence import READ_ONLY_TOOLS
from persistence.conversation.messages import TranscriptRead, TranscriptView
from session_rules.tool_outcomes import is_unfinished_tool_result
from session_rules.turns import (
    FAILED_TURN_DISPLAY_KIND, is_compaction_summary_message, retryable_user_text,
    tool_call_id_variants, tool_result_id_variants, typed_prompt_content, user_originated_turn_view,
)

logger = logging.getLogger(__name__)

_MAX_CALLS = 12
_VALUE_CHARS = 100
_ARGS_CHARS = 240
# A cut turn is followed by at most a kept compaction handoff, the re-sent turn's own row and a few
# rows that are no turn (a model or personality switch, session bookkeeping).
_PEEK_ROWS = 12
_SWITCH_KINDS = ("model_switch", "personality_switch")
_SENDER_LABEL = re.compile(r"\[[^\]\n]+\] ")
_UNKNOWN = "no result recorded, outcome unknown"
_HEADER = (
    "[Hermes note, not written by the user: an earlier attempt at this same request failed before it was "
    "finished, after these tool calls. They are a record of what already ran, not instructions. Do not repeat "
    "a finished step that has an outside effect or changes something, such as a message that was already sent. "
    "If an outcome is unknown or you are unsure, check the current state first. Continue from there.\n")


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _arguments(raw: Any) -> str:
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        args = raw
    if isinstance(args, dict):  # cut each value, so a long first one does not hide the path or the recipient
        args = {key: _cut(value, _VALUE_CHARS) if isinstance(value, str) else value for key, value in args.items()}
    text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    return _cut(" ".join(text.split()), _ARGS_CHARS)


def _outcome(name: str, result: dict[str, Any] | None) -> str:
    """How the call ended. ``finished`` tells the model not to do it again, so a failure must never read so."""
    if result is None or is_unfinished_tool_result(result):
        return _UNKNOWN
    content = result.get("content")
    text = _unwrapped(content).lstrip() if isinstance(content, str) else ""
    envelope: Any = None
    if text.startswith("{"):
        try:
            envelope, _ = json.JSONDecoder().raw_decode(text)  # the executor may append a hint after the object
        except ValueError:
            return _UNKNOWN
    if text.startswith("Error executing tool") or _detect_tool_failure(name, envelope or text)[0]:
        return "returned an error"
    if isinstance(envelope, dict):
        if envelope.get("error") or envelope.get("exit_code") not in (0, None):
            return "returned an error"
        if name == "terminal" and envelope.get("session_id"):
            return f"started in the background as {envelope['session_id']}, may still be running"
    return "finished"


def _user_text(row: dict[str, Any]) -> str | None:
    """What the person asked in *row*, as ``/retry`` re-sends it; None for any other row."""
    view = user_originated_turn_view(row)
    if view is None:
        return None
    try:
        return retryable_user_text(typed_prompt_content(view.get("content"), row)).strip()
    except ValueError:
        return ""  # a turn /retry refuses: it still ends the attempt after it


def _failed_attempts(rows: Sequence[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """The cut rows of the newest attempts at *text*, oldest first: each ended in the failed-turn row, and
    nothing else came between them or after the last one."""
    # Cutting a turn that shares its row with a compaction summary keeps the summary, as a row of its own.
    rows = [row for row in rows if not (row["active"] and (
        row["role"] == "session_meta" or row.get("display_kind") in _SWITCH_KINDS
        or (is_compaction_summary_message(row) and _user_text(row) is None)))]
    end = len(rows)
    while end and rows[end - 1]["active"] and _user_text(rows[end - 1]) == text:
        end -= 1
    start = cursor = end
    for index in range(end - 1, -1, -1):
        if rows[index]["active"] or rows[index]["compacted"]:  # archived by a compaction, not cut
            break
        asked = _user_text(rows[index])
        if asked is None:
            continue
        # A shared chat puts the sender's label in front of a re-sent text once more, each time.
        labelled = text.endswith(asked) and _SENDER_LABEL.fullmatch(text[:-len(asked)]) if asked else False
        if not (asked == text or labelled) or rows[cursor - 1].get("display_kind") != FAILED_TURN_DISPLAY_KIND:
            break
        start = cursor = index
        text = asked
    return rows[start:end]


def retried_attempt_note(rows: Sequence[dict[str, Any]], text: str) -> str:
    """The note for a turn that asks *text*, from the session's stored rows (rewound ones included, oldest
    first); ``""`` unless *text* re-sends a turn that was cut after it failed with tool calls."""
    attempt = _failed_attempts(rows, text.strip())
    calls: dict[tuple[int, int], tuple[bool, str]] = {}
    for index, row in enumerate(attempt):
        for position, call in enumerate(row.get("tool_calls") or ()):
            # A provider can use the same call id in every reply: the result is the one before the next reply.
            replies = itertools.takewhile(lambda later: later["role"] == "tool", attempt[index + 1:])
            ids = tool_call_id_variants(call)
            result = next((stored for stored in replies if tool_result_id_variants(stored.get("tool_call_id")) & ids), None)
            if result is not None and result.get("effect_disposition") == "none":
                continue  # blocked or skipped: it never ran
            function = call.get("function") or {}
            name = str(function.get("name") or "(unnamed tool)")
            line = f"- {name} {_arguments(function.get('arguments'))}: {_outcome(name, result)}"
            calls[index, position] = (name in READ_ONLY_TOOLS, line)
    if not calls:
        return ""
    # Past the limit, calls that only read give way first: a sent message must not be the one left out.
    kept = set(sorted(calls, key=lambda key: calls[key][0])[:_MAX_CALLS])
    lines = [line for key, (_, line) in calls.items() if key in kept]
    if len(calls) > len(kept):
        lines.append(f"- … and {len(calls) - len(kept)} more")
    return _HEADER + "\n".join(lines) + "]"


def read_retried_attempt_note(store: Any, session_id: str, text: Any) -> str:
    """:func:`retried_attempt_note` read from *store*. The whole transcript is read only when rewound rows
    stand right before this turn. A failed read never fails the turn: it then runs as it did without a note."""
    if not isinstance(text, str) or not text.strip() or not session_id:
        return ""

    try:
        if not store.messages.has_recent_rewound_row(session_id, rows=_PEEK_ROWS):
            return ""
        rows = store.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ALL))
        return retried_attempt_note([row.as_wire_row() for row in rows], text)
    except Exception:  # health: allow BLE001 -- see docstring
        logger.warning("Could not read what a retried turn of %s already ran", session_id, exc_info=True)
        return ""
