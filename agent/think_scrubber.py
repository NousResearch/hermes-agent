"""Stateful scrubber for reasoning/thinking blocks in streamed assistant text.

The regex ``_strip_think_blocks`` is correct for a complete string but, run per-delta, erases an
opening ``<think>`` that arrives alone, so downstream state machines leak reasoning. This class
holds partial tags at delta boundaries until resolved; ``flush()`` releases held-back prose that
was not a tag; ``reset()`` at the top of each turn. An open tag only starts a block at a block
boundary (stream start / after a newline / whitespace-only line so far), so prose that *mentions*
``<think>`` is not suppressed; closed pairs are always suppressed (intentional).
"""

from __future__ import annotations

import re

__all__ = ["THINK_CLOSE_TAGS", "THINK_OPEN_TAGS", "THINK_TAG_NAMES", "TOOL_CALL_TAG_NAMES",
           "MarkdownMask", "StreamingThinkScrubber", "mask_code"]

# The one list of model reasoning tag names. Every surface that hides reasoning (this scrubber,
# the CLI stream filter, the gateway stream filter, the final-response regex stripper) binds to
# these; a tag added here is covered everywhere. Consumers match case-insensitively, so the
# literal tags are lowercase. The CJK names cover models (MiniMax-M3) that emit Chinese reasoning
# tags: 思考 (think), 反思 (reflect), 推理 (reason), 推敲 (deliberate). MiniMax-M3 also emits the
# namespaced ``<mm:think>``; streaming surfaces match literal tags, so a namespaced name is listed whole.
THINK_TAG_NAMES: tuple[str, ...] = (
    "think", "thinking", "reasoning", "thought", "REASONING_SCRATCHPAD",
    "思考", "反思", "推理", "推敲", "mm:think",
)
THINK_OPEN_TAGS: tuple[str, ...] = tuple(f"<{name.lower()}>" for name in THINK_TAG_NAMES)
THINK_CLOSE_TAGS: tuple[str, ...] = tuple(f"</{name.lower()}>" for name in THINK_TAG_NAMES)


TOOL_CALL_TAG_NAMES = ("tool_call", "tool_calls", "tool_result", "function_call", "function_calls", "toolcall")
_NS = r"(?:[\w.-]+:)?"
_FENCE = re.compile(r"[ \t]*(?:>[ \t]*)*(?:(?:[-+*]|\d+[.)])[ \t]+)?(`{3,}|~{3,})(.*)")
_TICKS = re.compile(r"`+")
_TOKEN = re.compile(
    rf"`+|<({'|'.join(THINK_TAG_NAMES)})>|<{_NS}({'|'.join(TOOL_CALL_TAG_NAMES)})\b"
    r"|<(function)\b(?=[^<>]*\bname\s*=)", re.IGNORECASE,
)
_CLOSE = {name.lower(): re.compile(rf"</{_NS if name in TOOL_CALL_TAG_NAMES else ''}{name}>", re.IGNORECASE)
          for name in (*THINK_TAG_NAMES, *TOOL_CALL_TAG_NAMES, "function")}


def _inline_ends(line: str) -> dict[int, int]:
    """Next equal-width run on this line. Never backtrack over unmatched runs."""
    ends, previous = {}, {}
    for tick in _TICKS.finditer(line):
        width = tick.end() - tick.start()
        if width in previous:
            ends[previous[width]] = tick.end()
        previous[width] = tick.start()
    return ends


class MarkdownMask:
    """Protect literal '<' in visible code before running the existing tag filters.

    Whichever opens first owns its contents: in particular a private listing cannot
    hide a real closing tag. Remember only the current line and the active delimiter.
    """

    def __init__(self) -> None:
        self._fence = ""
        self._close: re.Pattern[str] | None = None
        self._line: list[str] = []
        self._sent = 0
        self._held = False
        self._delimiter = False

    @property
    def in_hidden_block(self) -> bool:
        return self._close is not None

    def _mask_line(self, line: str, marker: str) -> str:
        fence = _FENCE.match(line) if self._close is None else None
        if self._fence:
            if fence and fence[1].startswith(self._fence) and not fence[2].strip():
                self._fence = ""
            return line.replace("<", marker)
        if fence and (fence[1][0] == "~" or "`" not in fence[2]):
            self._fence = fence[1]
            return line.replace("<", marker)
        if "<" not in line:
            return line
        ends = _inline_ends(line) if "`" in line else {}
        parts = []
        pos = start = 0
        while pos < len(line):
            if self._close is not None:
                close = self._close.search(line, pos)
                if close is None:
                    break
                self._close = None
                pos = close.end()
            elif match := _TOKEN.search(line, pos):
                pos = match.end()
                if match.lastindex:
                    self._close = _CLOSE.get(match[match.lastindex].lower())
                elif match.start() in ends:
                    pos = ends[match.start()]
                    parts.extend((line[start:match.start()], line[match.start():pos].replace("<", marker)))
                    start = pos
            else:
                break
        return "".join((*parts, line[start:])) if parts else line

    def feed(self, text: str, *, final: bool = False) -> tuple[str, str]:
        """Return ready text and its escape character. Ordinary prose streams immediately;
        a possible delimiter needs the rest of its line (info string or inline partner).
        Never re-scan the growing tail on each delta.
        """
        complete, nl, tail = (text, "", "") if final else text.rpartition("\n")
        self._delimiter = (not nl and self._delimiter) or "`" in tail or "~" in tail
        # Never split a delta containing a closed pair just to hold its last line:
        # that could turn a hidden mid-sentence pair into a visible unmatched tag.
        self._held = not final and ((not nl and self._held) or (self._delimiter and "<" in tail))
        if self._held:
            self._line.append(text)
            return "", "<"
        ready, sent = "", 0
        if nl or final:
            ready, sent = "".join(self._line) + complete + nl, self._sent
            self._line, self._sent = [], 0
        if tail:
            self._line.append(tail)
            self._sent += len(tail)
        if not ready and not self._fence:
            return tail, "<"
        marker = "\x00"
        if marker in ready or marker in tail:
            used = set(ready + tail)
            marker = next(chr(i) for i in range(1, 0x110000) if chr(i) not in used)
        if ready:
            ready = "\n".join(self._mask_line(line, marker) for line in ready.split("\n"))[sent:]
        return ready + (tail.replace("<", marker) if self._fence else tail), marker


def mask_code(text: str) -> tuple[str, str]:
    if "<" not in text or ("`" not in text and "~~~" not in text):
        return text, "<"
    return MarkdownMask().feed(text, final=True)


class StreamingThinkScrubber:
    """Stateful scrubber for streaming reasoning/thinking blocks.

    State: ``_in_block`` (inside an open block; text discarded), ``_buf`` (held-back partial-tag
    tail), ``_last_emitted_ended_newline`` (True iff the last emission ended with ``\\n`` or nothing
    was emitted yet — decides whether an open tag at buffer position 0 sits at a block boundary).
    """

    # Literal tags so the hot path does string ops, not regex per feed().
    _OPEN_TAGS: tuple[str, ...] = THINK_OPEN_TAGS
    _CLOSE_TAGS: tuple[str, ...] = THINK_CLOSE_TAGS
    _ALL_TAGS: tuple[str, ...] = _OPEN_TAGS + _CLOSE_TAGS
    _MAX_TAG_LEN: int = max(len(tag) for tag in _ALL_TAGS)
    # Orphan close tag plus trailing whitespace (matches _strip_think_blocks case 3).
    _ORPHAN_CLOSE_RE = re.compile(
        "(?:" + "|".join(re.escape(t) for t in _CLOSE_TAGS) + r")[ \t\n\r]*", re.IGNORECASE
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all state.  Call at the top of every new turn."""
        self._markdown = MarkdownMask()
        self._in_block = ""  # matching closing tag
        self._saw_marker = False
        self._buf: str = ""
        self._last_emitted_ended_newline: bool = True
        # Reasoning text the most recent feed() stripped from inside think blocks (tags excluded).
        self.last_hidden: str = ""

    def _emit(self, out: list[str], text: str) -> None:
        """Append visible prose to *out* (orphan close tags stripped) and track the newline flag."""
        text = self._strip_orphan_close_tags(text)
        if text:
            out.append(text)
            self._last_emitted_ended_newline = text.endswith("\n")

    def feed(self, text: str) -> str:
        """Feed one delta; return the scrubbed visible portion ("" when it is all reasoning or held back)."""
        self._saw_marker = self._saw_marker or "`" in text or "~" in text
        masked, marker = self._markdown.feed(text)
        return self._filter(masked).replace(marker, "<")

    def _filter(self, text: str) -> str:
        self.last_hidden = ""
        if not text:
            return ""
        buf = self._buf + text
        self._buf = ""
        out: list[str] = []
        hidden: list[str] = []

        while buf:
            if self._in_block:
                # A different closing tag in a private example cannot end this block.
                tags = (self._in_block,) if self._saw_marker else self._CLOSE_TAGS
                close_idx, close_len = self._find_first_tag(buf, tags)
                if close_idx == -1:
                    # No close yet: hold back a possible partial close-tag prefix; the rest is reasoning.
                    hidden.append(self._hold_partial(buf, tags))
                    break
                hidden.append(buf[:close_idx])
                buf = buf[close_idx + close_len:]
                self._in_block = ""
                continue

            # Priority 1: closed <tag>X</tag> pair anywhere (even inline pairs are almost
            # certainly leaked reasoning). Priority 2: unterminated open tag at a block
            # boundary (gated so prose mentioning '<think>' isn't over-stripped). Earliest wins.
            pair = self._find_earliest_closed_pair(buf)
            open_idx, open_len = self._find_open_at_boundary(buf, out)
            if pair is not None and (open_idx == -1 or pair[0] <= open_idx):
                self._emit(out, buf[:pair[0]])
                # Pair tags are exact ``<name>``/``</name>``: inner text sits between them.
                hidden.append(buf[buf.index(">", pair[0]) + 1:buf.rindex("<", pair[0], pair[1])])
                buf = buf[pair[1]:]
                continue
            if open_idx != -1:
                self._emit(out, buf[:open_idx])
                self._in_block = "</" + buf[open_idx + 1:open_idx + open_len].lower()
                buf = buf[open_idx + open_len:]
                continue

            # No resolvable tag: hold back any partial-tag prefix at the tail
            # so a tag split across deltas isn't missed, then emit the rest.
            self._emit(out, self._hold_partial(buf, self._ALL_TAGS))
            break

        self.last_hidden = "".join(hidden)
        return "".join(out)

    def _hold_partial(self, buf: str, tags: tuple[str, ...]) -> str:
        """Move a trailing partial-tag prefix of *buf* into ``_buf``; return the remainder."""
        held = self._max_partial_suffix(buf, tags)
        self._buf = buf[-held:] if held else ""
        return buf[:-held] if held else buf

    def flush(self) -> str:
        """End-of-stream flush: inside an unterminated block the held-back content is discarded (leaking
        partial reasoning is worse than a truncated answer), otherwise the tail is emitted verbatim.
        Always resets the boundary flag — intra-turn retries flush then stream again without ``reset()``,
        and a stale False flag made the new stream's opening ``<think>`` look mid-line."""
        masked, marker = self._markdown.feed("", final=True)
        visible = self._filter(masked).replace(marker, "<") if masked else ""
        tail = "" if self._in_block else self._buf
        self._markdown = MarkdownMask()
        self._saw_marker = False
        self._buf = self._in_block = ""
        self._last_emitted_ended_newline = True
        return visible + self._strip_orphan_close_tags(tail)

    # ── internal helpers ───────────────────────────────────────────────

    @staticmethod
    def _find_first_tag(buf: str, tags: tuple[str, ...]) -> tuple[int, int]:
        """Return (earliest_index, tag_length) over *tags* (case-insensitive), or (-1, 0)."""
        buf_lower = buf.lower()
        hits = [(idx, len(tag)) for tag in tags if (idx := buf_lower.find(tag)) != -1]
        return min(hits) if hits else (-1, 0)

    def _find_earliest_closed_pair(self, buf: str):
        """(start_idx, end_idx) of the earliest ``<tag>...</tag>`` pair (non-greedy, case-insensitive), else None."""
        buf_lower = buf.lower()
        pairs = []
        for open_tag, close_tag in zip(self._OPEN_TAGS, self._CLOSE_TAGS):
            open_idx = buf_lower.find(open_tag)
            close_idx = buf_lower.find(close_tag, open_idx + len(open_tag)) if open_idx != -1 else -1
            if close_idx != -1:
                pairs.append((open_idx, close_idx + len(close_tag)))
        return min(pairs) if pairs else None

    def _find_open_at_boundary(self, buf: str, already_emitted: list[str]) -> tuple[int, int]:
        """Return the earliest block-boundary open-tag (idx, len), or (-1, 0)."""
        buf_lower = buf.lower()
        hits = []
        for tag in self._OPEN_TAGS:
            idx = buf_lower.find(tag)
            while idx != -1 and not self._is_block_boundary(buf, idx, already_emitted):
                idx = buf_lower.find(tag, idx + 1)
            if idx != -1:
                hits.append((idx, len(tag)))
        return min(hits) if hits else (-1, 0)

    def _is_block_boundary(self, buf: str, idx: int, already_emitted: list[str]) -> bool:
        """True iff *idx* is a block boundary: position 0 after a newline-terminated (or no) prior emission,
        or any position whose preceding text on the current line is whitespace-only (when no newline
        precedes it in *buf*, the prior emission must also have ended with a newline)."""
        prior_newline = already_emitted[-1].endswith("\n") if already_emitted else self._last_emitted_ended_newline
        if idx == 0:
            return prior_newline
        preceding = buf[:idx]
        last_nl = preceding.rfind("\n")
        return (prior_newline if last_nl == -1 else True) and preceding[last_nl + 1:].strip() == ""

    @classmethod
    def _max_partial_suffix(cls, buf: str, tags: tuple[str, ...]) -> int:
        """Longest buf-suffix that is a strict prefix of any tag (full matches are real tags, handled elsewhere)."""
        buf_lower = buf.lower()
        for i in range(min(len(buf_lower), cls._MAX_TAG_LEN - 1), 0, -1):
            suffix = buf_lower[-i:]
            if any(len(tag) > i and tag.startswith(suffix) for tag in tags):
                return i
        return 0

    @classmethod
    def _strip_orphan_close_tags(cls, text: str) -> str:
        """Remove close tags with no matching open (always noise) plus trailing whitespace."""
        return cls._ORPHAN_CLOSE_RE.sub("", text) if "</" in text else text
