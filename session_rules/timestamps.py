"""Pure leading gateway message-timestamp prefix matching (standard library only).

Shared by ``session_rules.turns``, ``gateway.message_timestamps``, and the SQLite
conversation store so timestamp-prefixed runtime nudges and user turns are parsed
by one regex everywhere.
"""

from __future__ import annotations

import re

# Leading timestamp prefix, either the current human format
# ``[Tue 2026-04-28 13:40:53 CEST]`` or the older ISO one
# ``[2026-04-13T17:02:06+0200]`` / ``[...+02:00]`` (human tried first).
TIMESTAMP_PREFIX_RE = re.compile(
    r"^\[(?:"
    r"(?P<dow>[A-Z][a-z]{2}) "
    r"(?P<date>\d{4}-\d{2}-\d{2}) "
    r"(?P<time>\d{2}:\d{2}:\d{2})"
    r"(?: (?P<tz>[A-Za-z0-9_+\-/:]+))?"
    r"|(?P<iso>\d{4}-\d{2}-\d{2}T[^\]]+)"
    r")\]\s*"
)


def strip_leading_timestamp_prefixes(content: str) -> str:
    """Return *content* with any leading gateway timestamp prefixes removed."""
    if not isinstance(content, str) or not content:
        return content
    text = content
    while (match := TIMESTAMP_PREFIX_RE.match(text)) is not None:
        text = text[match.end():]
    return text
