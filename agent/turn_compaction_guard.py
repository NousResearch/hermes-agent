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
import re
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
_VOLATILE_JSON_KEYS = frozenset({"screenshot_path"})
_SCREENSHOT_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[^\s\"']*screenshot[^\s\"']*\.png", re.IGNORECASE)
_BYTE_IDENTICAL_NOTE_PREFIX = "[hermes note: this result is byte-identical"


def _string_leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in _VOLATILE_JSON_KEYS:
                continue
            if isinstance(item, str):
                cleaned = _SCREENSHOT_PATH_RE.sub("<screenshot>", item) if key == "summary" else item
                yield f"{key}: {cleaned}" if len(cleaned) < MIN_LINE_CHARS else cleaned
            elif isinstance(item, (int, float, bool)):
                yield f"{key}: {item}"
            else:
                yield from _string_leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _string_leaves(item)


def _strip_envelopes(text: str) -> str:
    if text.startswith('<untrusted_tool_result source="'):
        _, separator, payload = text.partition("\n\n")
        if separator:
            text = payload.removesuffix("\n</untrusted_tool_result>")
    if text.startswith("<persisted-output>\n"):
        # The archive path identifies the call, not the output.
        header, marker, rest = text.partition("\nFull output saved to: ")
        if marker:
            text = header + "\n" + rest.partition("\n")[2]
    return text


def _image_part_identity(part: dict[str, Any]) -> str:
    img = part.get("image_url")
    url = img.get("url") if isinstance(img, dict) else img
    if isinstance(url, str) and url:
        digest = hashlib.blake2b(url.encode("utf-8", "replace"), digest_size=12).hexdigest()
        return f"image_url:{digest}"
    return ""


def _tool_text(content: Any) -> Iterable[str]:
    """The text a tool row carries: unwrap transport envelopes, ignore repeat-read/guardrail
    refusal stubs, decode leading JSON, and preserve image part identities."""
    if isinstance(content, list):  # multimodal parts
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "image_url":
                ident = _image_part_identity(part)
                if ident:
                    yield ident
            else:
                yield from _tool_text(str(part.get("text") or ""))
        return
    text = _strip_envelopes(content if isinstance(content, str) else "")
    if text.lstrip().lower().startswith(_BYTE_IDENTICAL_NOTE_PREFIX):
        return
    if text[:1] in ("{", "["):
        try:
            value, end = _JSON.raw_decode(text)
        except ValueError:
            pass
        else:
            if isinstance(value, dict) and (
                value.get("guardrail_refusal") is True
                or (value.get("dedup") is True and value.get("content_returned") is False)
            ):
                return
            yield from _string_leaves(value)
            text = text[end:]
    if not text.lstrip().lower().startswith(_BYTE_IDENTICAL_NOTE_PREFIX):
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
        """Fingerprint the tool results one round appended (deduping within each row)."""
        for row in rows:
            if isinstance(row, dict) and row.get("role") == "tool":
                seen_in_row: set[int] = set()
                for line in _normalized_lines(row.get("content")):
                    self._observe_line(line, seen_in_row)

    def _observe_line(self, line: str, seen_in_row: set[int]) -> None:
        key = int.from_bytes(hashlib.blake2b(line.encode("utf-8", "replace"), digest_size=8).digest(), "big")
        if key in seen_in_row:
            return
        seen_in_row.add(key)
        self._total_chars += len(line)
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
        strike. Uncommitted/aborted calls, cycles with negligible tool output, and provider-proven
        overflow recoveries are not scored as re-read strikes."""
        if not elective or not committed:
            return
        if self._total_chars < NOVEL_MIN_CHARS:
            self._novel_chars = self._total_chars = 0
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
