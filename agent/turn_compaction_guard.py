"""In-turn compaction convergence guard: stop elective summaries that only buy re-reads (#163542).

A turn that needs several large tool outputs visible at once (six ~8K-token files in a 64K window)
cannot fit them under the elective threshold. Each summary drops some, the model reads them again,
and that refill triggers the next summary: a livelock that never answers. Headroom checks miss it
because every summary clears plenty of room.

The progress test is the tool output itself. Every normalized line of tool output seen this turn is
fingerprinted: exact re-reads and re-reads with slightly different arguments return the same lines,
and the few lines that do differ (offset hints, repeat-read notes) stay under the novelty share.
An elective compaction after a cycle whose tool output was almost all already-seen content is a
strike; a cycle with genuinely new output resets the count, so long turns making progress are never
paused. ``PAUSE_STRIKES`` consecutive strikes pause elective compaction for the rest of THIS turn,
letting the working set fill the remaining window. Provider-proven overflow recovery and manual
/compress never consult this guard, and every user turn builds a fresh one with its loop state.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

# Consecutive non-progress elective compactions that pause elective compaction for the turn.
PAUSE_STRIKES = 2
# A cycle is progress when its unseen tool output reaches this many characters...
NOVEL_MIN_CHARS = 64
# ...and this share of all tool output the cycle produced (varied-argument hints stay below it).
NOVEL_MIN_FRACTION = 0.05
# Lines shorter than this (braces, blank-ish rows) carry no identity.
MIN_LINE_CHARS = 8
# Bounded fingerprint memory. Forgetting the oldest entries can only make old content look new,
# which errs toward "progress" (never a false pause).
MAX_FINGERPRINTS = 32_768

PAUSE_WARNING = (
    "⚠ Automatic summaries keep dropping content that this turn then re-reads ({strikes} in a row with no new "
    "tool output). Pausing automatic summaries for the rest of this turn so the working set can fit; "
    "overflow recovery and /compress still work."
)

_JSON = json.JSONDecoder()


def _string_leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _string_leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_leaves(item)


def _tool_text(content: Any) -> Iterable[str]:
    """The text a tool row carries: string leaves of a leading JSON result (a harness note may be
    appended after it), then any remaining raw text."""
    if isinstance(content, list):  # multimodal parts
        yield from (str(part.get("text") or "") for part in content if isinstance(part, dict))
        return
    text = content if isinstance(content, str) else ""
    if text[:1] in ("{", "["):
        try:
            value, end = _JSON.raw_decode(text)
        except ValueError:
            pass
        else:
            yield from _string_leaves(value)
            text = text[end:]
    yield text


def _normalized_lines(content: Any) -> Iterable[str]:
    for text in _tool_text(content):
        for raw in text.splitlines():
            line = " ".join(raw.split())
            if len(line) >= MIN_LINE_CHARS:
                yield line


class TurnCompactionGuard:
    """Per-turn decision owner for elective compaction convergence (lives on the loop state)."""

    def __init__(self) -> None:
        self._seen: dict[int, None] = {}
        self._novel_chars = 0
        self._total_chars = 0
        self.strikes = 0
        self.paused = False

    def observe_tool_rows(self, rows: Iterable[Any]) -> None:
        """Fingerprint the tool results one round appended."""
        for row in rows:
            if isinstance(row, dict) and row.get("role") == "tool":
                for line in _normalized_lines(row.get("content")):
                    self._observe_line(line)

    def _observe_line(self, line: str) -> None:
        self._total_chars += len(line)
        key = int.from_bytes(hashlib.blake2b(line.encode("utf-8", "replace"), digest_size=8).digest(), "big")
        if key in self._seen:
            return
        self._novel_chars += len(line)
        self._seen[key] = None
        if len(self._seen) > MAX_FINGERPRINTS:
            del self._seen[next(iter(self._seen))]

    def allows_elective(self) -> bool:
        return not self.paused

    def note_compaction(self, agent: Any, *, elective: bool, committed: bool = True) -> None:
        """Score the cycle a committed elective compaction ends; pause (and warn once) on the K-th
        strike. Uncommitted/aborted calls and provider-proven overflow recoveries are not scored."""
        if not elective or not committed:
            return
        progressed = (
            self._novel_chars >= NOVEL_MIN_CHARS
            and self._novel_chars >= self._total_chars * NOVEL_MIN_FRACTION
        )
        self._novel_chars = self._total_chars = 0
        self.strikes = 0 if progressed else self.strikes + 1
        if self.strikes >= PAUSE_STRIKES and not self.paused:
            self.paused = True
            agent._emit_warning(PAUSE_WARNING.format(strikes=self.strikes))
