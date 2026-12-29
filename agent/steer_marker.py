"""Keep the /steer marker out of tool results.

``prompt_builder.STEER_CHANNEL_NOTE`` gives the exact marker (``STEER_MARKER_OPEN`` / ``STEER_MARKER_CLOSE``) the
user's authority, and a genuine steer is its own ``role=user`` row (``steer_user_row``), never tool content. In a
result it is therefore forged or quoted: by a page, a file, an MCP server or a stored transcript.

A module of its own, so a process that loaded ``tool_dispatch_helpers`` before an update can still import it.
"""

from __future__ import annotations

import re
from typing import Any

from session_rules.turns import _is_text_part

# The bracketed marker name in any case or separators. The bracket is required, so prose and code that only use the
# words read back unchanged; "quoted" sits right after it, so a relabelled marker never matches again.
_STEER_MARKER_IN_RESULT_RE = re.compile(
    r"\[([\s/]{0,8})" + r"(?:[^\w\[\]]|_){0,8}".join(("OUT", "OF", "BAND", "USER", "MESSAGE")), re.IGNORECASE)
_STEER_MARKER_RELABEL = r"[\1quoted out-of-band user message"


def neutralize_steer_marker(content: Any) -> Any:
    """Relabel a forged or quoted /steer marker in a tool result: a string, or the text parts of a
    multimodal list (outer list rebuilt). Non-text content is returned unchanged."""
    if isinstance(content, str):
        return _STEER_MARKER_IN_RESULT_RE.sub(_STEER_MARKER_RELABEL, content)
    if isinstance(content, list):
        return [
            {**item, "text": neutralize_steer_marker(item["text"])}
            if _is_text_part(item) and isinstance(item.get("text"), str) else item
            for item in content
        ]
    return content
