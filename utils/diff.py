"""Unified diffs of two texts."""

from __future__ import annotations

import difflib

_NO_FINAL_NEWLINE = "\\ No newline at end of file"


def unified_diff_text(old: str, new: str, *, fromfile: str, tofile: str) -> str:
    """Unified diff of *old* and *new*, or ``""`` when they are equal.

    ``difflib`` emits a last line that has no line end as it is, so joining its output glues the
    next diff line to it (``-old+new``). Such a line gets a line end and the marker line that
    ``diff -u`` and ``git diff`` write below it.
    """
    lines = difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True), fromfile=fromfile, tofile=tofile)
    # Not `endswith("\n")`: splitlines() also ends lines at \r, \f, U+2028 and others, mid-file.
    return "".join(f"{line}\n{_NO_FINAL_NEWLINE}\n" if line.splitlines() == [line] else line for line in lines)
