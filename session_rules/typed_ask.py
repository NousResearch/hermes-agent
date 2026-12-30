"""Display a stamped image turn in a transcript while preserving its model-facing content."""

from __future__ import annotations

import re
from typing import Any

from session_rules.steer_media import carries_steered_image
from session_rules.turns import (
    TYPED_ASK, _IMAGE_PART_TYPES, _display_metadata_str, flatten_message_text, steer_display_text)

# The placeholder turns._image_marker writes in place of each image in a flattened row.
_IMAGE_MARKER_LINE_RE = re.compile(r"\[screenshot(?: detail=(?:low|high|auto))?\]")


def typed_ask_view(message: Any) -> dict[str, Any] | None:
    """Return a display copy of a stamped user row or of a steer that carried images, else None.

    The turn records its ask before appending recalled memory, plugin context and gateway notes.
    Keep the parts up to that boundary, including the images following the last line of the ask.
    A TUI submit-time row can store different text from its stamp. Show the stamp in that case.
    """
    ask = _display_metadata_str(message, TYPED_ASK)
    if ask is None and carries_steered_image(message):
        return {**message, "content": steer_display_text(message)}
    if ask is None or message.get("role") != "user":
        return None

    content = message.get("content")
    if isinstance(content, str):
        shown = _lines_through_ask(content, ask)
    elif isinstance(content, list):
        shown = _parts_through_ask(content, ask)
    else:
        shown = None
    return {**message, "content": ask if shown is None else shown}


def _parts_through_ask(parts: list[Any], ask: str) -> list[Any] | None:
    """Keep the original image parts when the leading text matches the stamp.

    A turn has few parts, so each prefix can use the same text projection that produced the stamp.
    """
    for end in range(len(parts) + 1):
        if flatten_message_text(parts[:end]) == ask:
            while end < len(parts) and isinstance(parts[end], dict) and parts[end].get("type") in _IMAGE_PART_TYPES:
                end += 1
            return parts[:end]
    return None


def _lines_through_ask(text: str, ask: str) -> str | None:
    """Match the stamped lines in a flattened row, keeping image markers between or after them."""
    lines = text.split("\n")
    wanted_lines = ask.split("\n") if ask else []
    end = 0
    for wanted in wanted_lines:
        while end < len(lines) and lines[end] != wanted:
            if not _IMAGE_MARKER_LINE_RE.fullmatch(lines[end]):
                return None
            end += 1
        if end == len(lines):
            return None
        end += 1
    while end < len(lines) and _IMAGE_MARKER_LINE_RE.fullmatch(lines[end]):
        end += 1
    return "\n".join(lines[:end])
