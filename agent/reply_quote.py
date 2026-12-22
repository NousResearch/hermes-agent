"""Quote-reply context for one user turn (HADESK-838).

A Desktop reply stores structured ``reply_to`` display metadata on the user row
(so the transcript can render the header after reload) and frames the quoted
excerpt onto the MODEL INPUT only. The persisted user text stays exactly what
the user typed, so no scaffolding reaches any client, and the cached prompt
prefix is untouched.
"""
from __future__ import annotations

from typing import Any

REPLY_METADATA_KEY = "reply_to"
_MAX_EXCERPT = 2000
_MAX_MESSAGE_ID = 256
_AUTHORS = ("assistant", "user")
_MARKERS = ("[End reply context]", "[Reply context]")


def _neutralize_markers(text: str) -> str:
    """Keep quoted text from forging the note's own delimiters."""
    for marker in _MARKERS:
        text = text.replace(marker, marker.replace("[", "(").replace("]", ")"))
    return text


def normalize_reply_to(value: Any) -> dict[str, Any] | None:
    """Validate a client/stored ``reply_to``; None for anything malformed.

    Optional wire field: older clients send nothing and older backends ignore it.
    """
    if not isinstance(value, dict):
        return None
    author = value.get("author")
    excerpt = value.get("excerpt")
    if author not in _AUTHORS or not isinstance(excerpt, str) or not excerpt.strip():
        return None
    out: dict[str, Any] = {"author": author, "excerpt": excerpt.strip()[:_MAX_EXCERPT]}
    message_id = value.get("message_id")
    if isinstance(message_id, str) and message_id:
        out["message_id"] = message_id[:_MAX_MESSAGE_ID]
    row_id = value.get("row_id")
    if isinstance(row_id, int) and not isinstance(row_id, bool) and row_id > 0:
        out["row_id"] = row_id
    if "message_id" not in out and "row_id" not in out:
        return None
    return out


def reply_context_note(reply_to: Any) -> str:
    """The per-turn model note naming the earlier message the user quoted, or ""."""
    reply = normalize_reply_to(reply_to)
    if reply is None:
        return ""
    whose = "your earlier reply" if reply["author"] == "assistant" else "their own earlier message"
    excerpt = _neutralize_markers(" ".join(reply["excerpt"].split()))
    return (
        f"[Reply context] The user is replying to {whose}. Quoted excerpt:\n"
        f"> {excerpt}\n"
        "[End reply context]"
    )


def with_reply_context(message: Any, reply_to: Any) -> Any:
    """Prepend the quote note to a model input (str or multimodal parts list)."""
    note = reply_context_note(reply_to)
    if not note:
        return message
    if isinstance(message, str):
        return f"{note}\n\n{message}"
    if isinstance(message, list):
        return [{"type": "text", "text": note}, *message]
    return message
