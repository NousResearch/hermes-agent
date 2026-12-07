"""Find watch patterns in the output lines of a background process, one read at a time."""

from __future__ import annotations

from collections.abc import Sequence


class WatchLineMatcher:
    """Feed the reads in order. A read holds whatever the process had written by then, so a line,
    and a pattern in it, can begin in one read and end in a later one."""

    def __init__(self) -> None:
        self._begun: dict[str, str] = {}  # pattern -> end of the unfinished line, where it may have begun

    def feed(self, text: str, patterns: Sequence[str]) -> list[tuple[str, str | None]]:
        """(first matching pattern, the line as far as it is in ``text``) for each line in which ``text``
        completes a match. None replaces a line that only matches together with an earlier read: redaction
        knows many secrets only by what precedes them, so the rest of that line is not safe to show."""
        hits = []
        for piece in text.splitlines(keepends=True):
            [line] = piece.splitlines()
            joined = {p: self._begun.get(p, "") + line for p in patterns}
            if matching := [p for p in patterns if p in joined[p]]:
                hits.append((matching[0], line.rstrip() if any(p in line for p in matching) else None))
            self._begun = {}
            if line == piece:  # no line break yet: keep what follows the last match (rpartition rejects "")
                self._begun = {p: joined[p].rpartition(p)[2][-len(p):] for p in patterns if p}
        return hits
