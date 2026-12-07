"""Where a stored compaction summary ends: its markers count only on a line of their own."""

import re


def after_marker(text: str, marker: str) -> str | None:
    """Text after the first line starting with *marker*, or None when no line matches.

    Markers are emitted on their own lines, so only a line-start match claims the
    boundary: a marker quoted mid-line (log excerpt, code span) stays data (#165277).
    """
    match = re.search(r"^" + re.escape(marker), text, re.MULTILINE)
    if match is None:
        return None
    line_end = text.find("\n", match.start())
    return "" if line_end == -1 else text[line_end + 1:]


def before_marker(text: str, marker: str) -> str | None:
    """Text before the first line starting with *marker*, or None when no line matches."""
    match = re.search(r"^" + re.escape(marker), text, re.MULTILINE)
    return None if match is None else text[:match.start()]
