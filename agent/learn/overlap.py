"""Hermes' own overlap check for a staged ``/learn`` lesson (the model's ``reason`` is not trusted).

Each lesson's added lines (lines of ``after`` that ``before`` lacks) are compared, after light
normalization, with the lines of trusted sources: the project's instruction files and the
installed skills, read by the caller. A lesson whose every meaningful added line already exists in
one source is a duplicate and is held back (never written); a partial overlap is only reported, so
the user can revise it, for example into an update of the existing skill.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

MIN_WORDS = 3
_MARKUP = re.compile(r"^(?:[#>*+-]+|\d+[.)])\s*")


def _norm(line: str) -> str:
    return " ".join(_MARKUP.sub("", line.strip()).casefold().split())


def _meaningful(text: str) -> set[str]:
    return {n for n in map(_norm, text.splitlines()) if len(n.split()) >= MIN_WORDS}


@dataclass(frozen=True)
class Finding:
    note: str  # "" when nothing overlaps
    duplicate: bool  # every added line is already in one source: hold it back


def check(before: str, after: str, sources: Iterable[tuple[str, str]]) -> Finding:
    """Compare the lines *after* adds against each ``(label, text)`` source."""
    added = _meaningful(after) - _meaningful(before)
    if not added:
        return Finding("", False)
    hits = sorted(((len(added & _meaningful(text)), label) for label, text in sources), key=lambda h: (-h[0], h[1]))
    hits = [h for h in hits if h[0]]
    if not hits:
        return Finding("", False)
    count, label = hits[0]
    if count == len(added):
        return Finding(f"already in {label}; not saved", True)
    also = f" (also {', '.join(lbl for _, lbl in hits[1:3])})" if len(hits) > 1 else ""
    return Finding(f"{count} of {len(added)} new lines already in {label}{also}", False)
