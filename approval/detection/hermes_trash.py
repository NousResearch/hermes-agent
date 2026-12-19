"""`hermes trash put` matcher for the approval gate.

The row's regex matches anywhere, as every prompt rule does; this matcher only EXCUSES two closed
shapes where nothing is moved: the words are arguments of ``echo`` / ``printf`` (and the line has no
pipe, redirect, substitution or ``eval`` that could run them), or the ``hermes`` command itself only
prints help (``-h`` / ``--help`` before ``--``). Every other occurrence, including ones inside
``bash -c '...'``, ``xargs`` or ``find -exec``, still asks.
"""

from __future__ import annotations

import bisect
import os
import re
import shlex
from collections.abc import Callable, Iterable

_DATA_COMMANDS = frozenset({"echo", "printf"})
# Anything that could turn echoed text into a command or a file keeps the prompt.
_RUNS_OR_WRITES_RE = re.compile(r"[|>`]|\$\(|\beval\b|\bsource\b|(?:^|[;&\s])\.\s")
_HELP = frozenset({"-h", "--help"})


def _help_only(segment: str) -> bool:
    try:
        words = shlex.split(segment)
    except ValueError:
        return False
    if "--" in words:
        words = words[:words.index("--")]
    return bool(_HELP.intersection(words))


class HermesTrashPutMatcher:
    """Prompt for `hermes [global flags] trash put` unless every occurrence is excused (see module doc).

    The shell readers are passed in as callables because they live later in ``patterns`` than the
    matcher table that builds this object."""

    def __init__(self, pattern: re.Pattern, word_spans: Callable[[str], Iterable[tuple[int, int, str]]],
                 segment: Callable[[str, int], str], deobfuscate: Callable[[str], str]):
        self._pattern = pattern
        self._word_spans = word_spans
        self._segment = segment
        self._deobfuscate = deobfuscate

    def search(self, text: str):
        matches = list(self._pattern.finditer(text))
        if not matches:
            return None
        excused: list[tuple[int, int]] = []
        echo_allowed = _RUNS_OR_WRITES_RE.search(text) is None
        for start, _, word in self._word_spans(text):
            name = os.path.basename(self._deobfuscate(word)).strip("\"'").lower()
            segment = self._segment(text, start)
            help_only = name == "hermes" and self._pattern.search(segment) is not None and _help_only(segment)
            if help_only or (name in _DATA_COMMANDS and echo_allowed):
                excused.append((start, start + len(segment)))
        starts = [lo for lo, _ in excused]  # spans come in text order and never overlap
        for match in matches:
            k = bisect.bisect_right(starts, match.start()) - 1
            if k < 0 or match.start() >= excused[k][1]:
                return match
        return None
