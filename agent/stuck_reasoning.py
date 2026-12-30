"""Detect a reply that got stuck in its reasoning, repeating a few short announcements ("Let me run it." / "Go.").

Such a reply often still ends in a normal tool call, so no loop guard cuts it. When unsure the answer is
no: a missed loop costs what it costs today. The answer depends on this one text only, so a turn is sent
with the same bytes from its first replay on and the prompt cache holds.
"""

from __future__ import annotations

import re
from collections import Counter, deque

_WINDOW = 12  # lines
_MIN_REPEATED_SENTENCES = 7  # in a window, each already written twice
# A longer passage redrafted in full is a rewrite, not a stuck model.
_MAX_DISTINCT = 9
# Below this, step-by-step traces ("Move up." / "Move right.") and refrains look the same as a loop.
_MIN_COPIES = 50

_SENTENCE_END = (".", "!", "?", "…", "。", "！", "？", "।", "۔", "؟")
# Repeats mean something in code and in data worked through line by line ("Then [3,1,2] → valid.").
_CODE_OR_DATA_RE = re.compile(r"\w\(|[{}\[\]=<>;|\\→\d]")


def is_stuck_reasoning(text: str) -> bool:
    seen: Counter[str] = Counter()
    window: deque[tuple[int, str, bool]] = deque(maxlen=_WINDOW)
    copies: set[int] = set()
    for position, line in enumerate(line.rstrip() for line in text.splitlines() if line.strip()):
        window.append((position, line, seen[line] >= 2 and _is_sentence(line)))
        seen[line] += 1
        repeated = {at for at, _, is_repeat in window if is_repeat}
        if len(repeated) >= _MIN_REPEATED_SENTENCES and len({entry[1] for entry in window}) <= _MAX_DISTINCT:
            copies |= repeated
    return len(copies) >= _MIN_COPIES


def _is_sentence(line: str) -> bool:
    """An unindented prose line, not a bullet, table row or bare log word."""
    return line[0].isalpha() and line.endswith(_SENTENCE_END) and not _CODE_OR_DATA_RE.search(line)
