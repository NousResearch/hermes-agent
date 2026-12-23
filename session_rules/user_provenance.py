"""Read-only constituent projection for merged user rows (standard library only).

Splits consecutive-user merge survivors along their recorded ``_merged_turn_spans`` or
``_merged_turn_prefix`` boundaries without mutating the row, so provenance classifiers
and compaction quote/anchor builders keep genuine human follow-ups while dropping
prepended runtime notices.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Optional

MERGED_TURN_PREFIX = "_merged_turn_prefix"
MERGED_TURN_SPANS = "_merged_turn_spans"
EXTRA_RUNTIME_USER_PREFIXES = (
    "[System: The active model for this chat has changed to ",
    "Cronjob Response: ",
    "[System note: the language server reported problems in files you edited this turn,",
)


def merged_text_constituents(message: Mapping[str, Any], content: Any) -> Optional[list[str]]:
    """Return recorded constituent texts of a merged user row, or None when unmerged/invalid."""
    if not isinstance(content, str):
        return None
    spans = message.get(MERGED_TURN_SPANS)
    if isinstance(spans, list) and spans:
        parts, pos = [], 0
        for i, span in enumerate(spans):
            if not (isinstance(span, list) and len(span) == 2 and (span[0] is None or isinstance(span[0], str))
                    and type(span[1]) is int and span[1] >= 0) or (i and content[pos:pos + 2] != "\n\n"):
                parts = None
                break
            pos += 2 if i else 0
            parts.append(content[pos:pos + span[1]])
            pos += span[1]
        if parts is not None and pos == len(content):
            return parts
    prefix = message.get(MERGED_TURN_PREFIX)
    if isinstance(prefix, str) and prefix and content.startswith(prefix + "\n\n"):
        return [prefix, content[len(prefix) + 2:]]
    return None


def project_human_user_text(
    message: Mapping[str, Any],
    *,
    content_to_text: Callable[[Any], str],
    is_runtime_text: Callable[[Any], bool],
) -> str:
    """Return genuine human text from *message*, dropping merged runtime-notice constituents."""
    content = message.get("content")
    parts = merged_text_constituents(message, content)
    if parts is not None:
        return "\n\n".join(p for p in parts if p.strip() and not is_runtime_text(p))
    raw = content_to_text(content)
    return "" if is_runtime_text(raw) else raw
