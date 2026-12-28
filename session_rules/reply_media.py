"""The ``MEDIA:`` lines the gateway adds to a reply whose text leaves its files out (``gateway/run_media_append.py``).

The stored reply keeps the model's own words, which is what the model reads again. The added lines are display
metadata on its row, and each history projection shows the reply as it was delivered.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

AUTO_MEDIA_KEY = "auto_media_suffix"


def auto_media_lines(message: Mapping[str, Any]) -> str:
    """The lines added to this stored reply (newline first), or ``""``."""
    metadata = message.get("display_metadata") if message.get("role") == "assistant" else None
    if isinstance(metadata, str) and AUTO_MEDIA_KEY in metadata:
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return ""
    lines = metadata.get(AUTO_MEDIA_KEY) if isinstance(metadata, Mapping) else None
    return lines if isinstance(lines, str) else ""
