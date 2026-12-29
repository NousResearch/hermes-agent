"""Search rows that are lines of a private key read ``[REDACTED PRIVATE KEY]``, as the key does in ``read_file``.

The masking of a read needs the whole block: its armor lines say that the base64 between them is a key. A search
row is one line of it, so nothing in the row says so. The armor lines of the row's file do.
"""

from __future__ import annotations

import math
import re

from agent.redact import _redact_enabled
from tools.builtin.files.models import SearchResult

MASK = "[REDACTED PRIVATE KEY]"
# PEM, OpenSSH and PGP armor, and the line count PuTTY writes above its key lines. Portable to ``grep -E``.
_ARMOR_PATTERN = r"-----(BEGIN|END)[A-Z ]*PRIVATE KEY( BLOCK)?-----|^Private-Lines:[ \t]*[0-9]+"
_ARMOR_RE = re.compile(r"-----(BEGIN|END)[A-Z ]*PRIVATE KEY( BLOCK)?-----|^Private-Lines:[ \t]*([0-9]+)")
# A line of key material is base64 and nothing else. Only one long or padded enough to be worth a look at its file
# starts that look: a plain word is neither, so an ordinary search costs no second one. A key written without line
# breaks is a long row, shown in part between the marks of its cuts.
_CUT = r"(?:\.{3})?"
_BASE64_LINE_RE = re.compile(rf"\s*{_CUT}[A-Za-z0-9+/]+={{0,2}}{_CUT}\s*")
_KEY_LINE_RE = re.compile(rf"\s*{_CUT}(?:[A-Za-z0-9+/]{{16,}}={{0,2}}|[A-Za-z0-9+/]+=){_CUT}\s*")
_ARMOR_ROWS = 2_000


def _key_ranges(file_ops, path: str) -> list[tuple[int, float]] | None:
    """Line ranges of the private-key blocks in *path*; None when they could not be listed."""
    found = file_ops.search(pattern=_ARMOR_PATTERN, path=path, target="content", limit=_ARMOR_ROWS)
    if found.error or found.truncated:
        return None
    ranges: list[tuple[int, float]] = []
    start: int | None = None
    for row in sorted(found.matches, key=lambda m: m.line_number):
        for armor in _ARMOR_RE.finditer(row.content):  # a key written on one line opens and closes there
            if armor.group(3):
                ranges.append((row.line_number + 1, row.line_number + int(armor.group(3))))
            elif armor.group(1) == "BEGIN":
                start = row.line_number if start is None else start
            else:
                ranges.append((start or 1, row.line_number))  # a block whose start is missing is still a key
                start = None
    if start is not None:
        ranges.append((start, math.inf))
    return ranges


def mask_private_key_rows(result: SearchResult, file_ops) -> None:
    """Replace the content of *result*'s rows that are a line of a private-key block of their file."""
    rows = [m for m in getattr(result, "matches", None) or () if getattr(m, "content", None)]
    if not rows or not _redact_enabled():
        return
    ranges = {m.path: None for m in rows if _KEY_LINE_RE.fullmatch(m.content) or _ARMOR_RE.search(m.content)}
    for path in ranges:
        ranges[path] = _key_ranges(file_ops, path)
    for m in rows:
        # Only base64 is replaced: what else stands in a block (headers, a comment) is no key material.
        if m.path not in ranges or not _BASE64_LINE_RE.fullmatch(m.content):
            continue
        blocks = ranges[m.path]
        # Blocks unknown: a row that can be key material is not shown.
        if _KEY_LINE_RE.fullmatch(m.content) if blocks is None else any(lo <= m.line_number <= hi for lo, hi in blocks):
            m.content = MASK
