"""A live-voice delegation's spoken transcript as structured row data (#160155).

The model sees what the user said aloud only in a GPT-Live delegation's voice note; the user row
records it under ``display_metadata[VOICE_TRANSCRIPT_METADATA_KEY]`` when the note is composed
(agent/turn_context.py), so compaction reads it here and never parses ``api_content``. Display views
and unrelated handoffs strip it (``without_voice_transcript``); a queued drain merges its envelopes'
windows (``merged_batch_display_metadata``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

#: ``display_metadata`` key of a GPT-Live delegation's user row: the spoken exchange its voice note carried,
#: recorded when the note is composed (agent/turn_context.py) so compaction never parses ``api_content``.
VOICE_TRANSCRIPT_METADATA_KEY = "voice_live_transcript"
#: A live-voice turn keeps the newest tail of the client's rolling spoken window, this many characters.
VOICE_CONTEXT_LIMIT = 6000


def _merge_voice_windows(windows: list[str]) -> str:
    """Consecutive rolling windows in submission order as one transcript: where a window's opening lines
    repeat the previous window's closing lines (at least two, so one coincidentally repeated line such as
    a second "yes" stays), they are kept once; an empty window resets matching. Then the newest
    VOICE_CONTEXT_LIMIT characters, as for a single turn."""
    lines: list[str] = []
    previous = 0  # length of the previous window: an overlap never reaches past it
    for window in windows:
        new = window.strip().splitlines()
        overlap = next((k for k in range(min(previous, len(new)), 1, -1) if lines[-k:] == new[:k]), 0)
        lines += new[overlap:]
        previous = len(new)
    return "\n".join(lines)[-VOICE_CONTEXT_LIMIT:].strip()


def without_voice_transcript(message: Any) -> Any:
    """``message`` without its recorded spoken transcript: model-only speech that display views and
    unrelated handoffs must not carry (a copy when it had one; anything else unchanged)."""
    metadata = message.get("display_metadata") if isinstance(message, dict) else None
    if not isinstance(metadata, dict) or VOICE_TRANSCRIPT_METADATA_KEY not in metadata:
        return message
    return {**message, "display_metadata": {k: v for k, v in metadata.items() if k != VOICE_TRANSCRIPT_METADATA_KEY}}


def merged_batch_display_metadata(envelopes: list[Any]) -> Optional[dict[str, Any]]:
    """The display metadata of one turn that drains several queued envelopes (in submission order): each
    metadata key their envelopes agree on (so a shared ``client_origin`` survives an unrelated differing
    key such as one envelope's ``title_preview``, while no prompt inherits another's reply target), with
    every live-voice envelope's spoken transcript combined in that order into the turn's single record
    (its voice note reads the same record)."""
    metadata = [m for m in envelopes if isinstance(m, dict) and m]
    spoken = [m[VOICE_TRANSCRIPT_METADATA_KEY] for m in metadata if isinstance(m.get(VOICE_TRANSCRIPT_METADATA_KEY), str)]
    rest = [r for r in (without_voice_transcript({"display_metadata": m})["display_metadata"] for m in metadata) if r]
    if not rest:
        merged = {}
    elif len(rest) == 1:
        merged = dict(rest[0])
    else:
        merged = {
            key: value for key, value in rest[0].items()
            if all(key in entry and entry[key] == value for entry in rest[1:])
        }
    if spoken:
        merged[VOICE_TRANSCRIPT_METADATA_KEY] = _merge_voice_windows(spoken)
    return merged or None


def user_row_content(msg: Mapping[str, Any], text: Any = None, *, quoted_lines: Optional[set[str]] = None,
                     budget: Optional[int] = None) -> Any:
    """A row's ``content`` (or ``text``) plus what a GPT-Live delegation said aloud before it: the model
    saw that only in the row's voice note (#160155), and the row records it under
    VOICE_TRANSCRIPT_METADATA_KEY; a row without it stays content-only. With ``quoted_lines`` (the
    verbatim block): only the user's own spoken lines not already quoted, since delegation windows
    overlap. The block's closing ``]`` sits on its own line, so each transcript line stays exact. With
    ``budget`` the oldest spoken lines go first, so a capped quote keeps the newest constraints; a line
    too long for the room left is skipped, never a stop. The kept lines stay in chronological order."""
    text = msg.get("content") if text is None else text
    if msg.get("role") != "user" or not isinstance(text, str):
        return text
    metadata = msg.get("display_metadata")
    spoken = metadata.get(VOICE_TRANSCRIPT_METADATA_KEY) if isinstance(metadata, dict) else None
    spoken = spoken.splitlines() if isinstance(spoken, str) else []
    if quoted_lines is not None:
        spoken = [line for line in spoken if line.startswith("User:") and line not in quoted_lines]
    head = "[Spoken in the live voice call before this message (transcript, newest last):\n"
    if budget is not None:
        room, kept = budget - len(text) - len(head) - 2, []  # "\n" before head, "\n]" after; 1 per line
        for line in reversed(spoken):  # a line too long for what is left is skipped, older ones still fill
            if len(line) + 1 <= room:
                room -= len(line) + 1
                kept.append(line)
        spoken = kept[::-1]
    return f"{text}\n{head}" + "\n".join(spoken) + "\n]" if spoken else text
