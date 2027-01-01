"""A short visible note for MEDIA attachments the gateway could not deliver (#167655).

``BasePlatformAdapter.filter_media_delivery_paths`` records each rejected ``MEDIA:`` path with a reason.
Without a note the user gets the reply text and the surviving attachments and no hint that another one
was lost. Only the sanitized file name and the short reason are shown, never the full host path.
"""

from __future__ import annotations

import os
import re

_MAX_LISTED = 5
_MAX_NAME_LEN = 60
_UNSAFE_NAME_CHARS = re.compile(r"[^\w.\- ()]+")


def _display_name(raw: str) -> str:
    name = os.path.basename(str(raw).split("?", 1)[0].rstrip("/\\")) or "attachment"
    name = _UNSAFE_NAME_CHARS.sub("_", name)
    return name if len(name) <= _MAX_NAME_LEN else name[:_MAX_NAME_LEN - 1] + "…"


def append_media_drop_notice(text: str, dropped: list[dict]) -> str:
    """``text`` with a one-line "could not attach" note for each entry of ``dropped`` (``{"path", "reason"}``)."""
    if not dropped:
        return text
    items = [f"{_display_name(d.get('path', ''))} ({d.get('reason') or 'not deliverable'})" for d in dropped[:_MAX_LISTED]]
    if len(dropped) > _MAX_LISTED:
        items.append(f"and {len(dropped) - _MAX_LISTED} more")
    note = "⚠️ Could not attach: " + ", ".join(items)
    return f"{text}\n\n{note}" if text else note
