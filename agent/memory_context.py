"""Memory-context fencing: how recalled memory is wrapped for the model and kept out of output.

``build_memory_context_block`` fences prefetched recall for the prompt; ``sanitize_context`` and
``StreamingContextScrubber`` strip those fences (and anything a provider pre-wrapped) from text that
leaves the agent. Pure text formatting: no provider calls, no profile state.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from session_rules.turns import sanitize_context

logger = logging.getLogger(__name__)


def fence_recalled_context(text: str) -> str:
    """Drop recalled-context spans from a completed reply with the streaming grammar.

    Unlike ``sanitize_context`` this keeps inline prose mentioning the tag (only block-shaped
    spans are dropped), so it is safe on model output; an unterminated span drops its tail.
    Unchanged text is returned as-is, changed text is stripped of the gap the span left.
    """
    if not isinstance(text, str) or not text:
        return text
    scrubber = StreamingContextScrubber()
    fenced = scrubber.feed(text) + scrubber.flush()
    return text if fenced == text else fenced.strip()


class StreamingContextScrubber:
    """Stateful scrubber for streaming text whose memory-context spans may straddle deltas.

    ``sanitize_context`` needs both tags in one string, so a split span would leak to the UI;
    this holds back partial-tag tails between ``feed()`` calls and drops span interiors.
    One scrubber (or ``reset()``) per top-level response; call ``flush()`` at end of stream.
    """

    _OPEN_TAG = "<memory-context>"
    _CLOSE_TAG = "</memory-context>"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._in_span: bool = False
        self._buf: str = ""
        self._at_block_boundary: bool = True

    def feed(self, text: str) -> str:
        """Return the visible portion of ``text``; a possible partial tag tail is held for the next call."""
        if not text:
            return ""
        buf = self._buf + text
        self._buf = ""
        out: list[str] = []
        while buf:
            if self._in_span:
                tag = self._CLOSE_TAG
                idx = buf.lower().find(tag)
                held = self._max_partial_suffix(buf, tag)  # potential partial close tag
            else:
                tag = self._OPEN_TAG
                idx = self._find_boundary_open_tag(buf)
                # A complete boundary tag at the buffer end is held until the next char confirms it.
                n = len(tag)
                pending = n if buf.lower().endswith(tag) and self._ends_at_block_boundary(buf[:-n]) else 0
                held = pending or self._max_partial_suffix(buf, tag)
            if idx == -1:
                # Hold back the possible partial tag; inside a span the rest is dropped.
                if not self._in_span:
                    self._append_visible(out, buf[:-held] if held else buf)
                self._buf = buf[-held:] if held else ""
                break
            if not self._in_span:
                self._append_visible(out, buf[:idx])
            buf = buf[idx + len(tag):]
            self._in_span = not self._in_span
        return "".join(out)

    def flush(self) -> str:
        """Emit the held-back tail at end-of-stream; inside an unterminated span it is discarded
        (leaking partial memory context is worse than a truncated answer)."""
        tail = "" if self._in_span else self._buf
        self._buf = ""
        self._in_span = False
        return tail

    @staticmethod
    def _max_partial_suffix(buf: str, tag: str) -> int:
        """Length of the longest buf-suffix that is a (case-insensitive) prefix of ``tag``, else 0."""
        tag_lower, buf_lower = tag.lower(), buf.lower()
        span = range(min(len(buf_lower), len(tag_lower) - 1), 0, -1)
        return next((i for i in span if tag_lower.startswith(buf_lower[-i:])), 0)

    def _find_boundary_open_tag(self, buf: str) -> int:
        """Find an opening fence only when it starts a block-like span (own line, newline after)."""
        buf_lower, tag_len = buf.lower(), len(self._OPEN_TAG)
        idx = buf_lower.find(self._OPEN_TAG)
        while idx != -1:
            after_idx = idx + tag_len
            if self._ends_at_block_boundary(buf[:idx]) and after_idx < len(buf) and buf[after_idx] in "\r\n":
                return idx
            idx = buf_lower.find(self._OPEN_TAG, idx + 1)
        return -1

    def _ends_at_block_boundary(self, text: str) -> bool:
        """Whether emitting ``text`` leaves the stream at a line start (blank tail after the last newline;
        no newline at all -> only whitespace and already at a boundary)."""
        _head, sep, tail = text.rpartition("\n")
        return tail.strip() == "" and (bool(sep) or self._at_block_boundary)

    def _append_visible(self, out: list[str], text: str) -> None:
        if text:
            out.append(text)
            self._at_block_boundary = self._ends_at_block_boundary(text)


# A markdown bullet: a marker, whitespace, then content. The whitespace matters — it is what keeps
# ``**Preferences**`` (a bold heading) and ``*emphasis*`` out of the rule.
_RECALL_BULLET_RE = re.compile(r"[-*+]\s+\S")


def _drop_repeated_recall_lines(text: str) -> str:
    """Drop a recalled bullet that an EARLIER line of this same block already states.

    Providers merge several stores (and this merges several providers), so one prefetch routinely
    surfaces the same fact two or three times. A byte-identical repeat inside one block tells the
    model nothing the block has not already said, and it is not free: the composed block is stamped
    into the user row's ``api_content`` sidecar and replayed verbatim on every later request for as
    long as that row is in context, so each duplicate is paid once per turn, forever.

    The ``seen`` set is scoped per section — every non-bullet line at column 0 (a heading of any
    style, a ``---`` rule, prose) starts a new one — so a repeat is only dropped when the SAME
    section already states it.

    Only a SELF-CONTAINED bullet is considered — a marker, whitespace, content, and no continuation
    line indented beneath it. A bullet that carries continuation lines is never dropped and never
    suppresses a later one, because two entries can share a headline and differ underneath it
    (``- prefers draft PRs`` / ``  (logged 12 Jan, builtin)`` vs the same headline logged elsewhere):
    dropping one would re-parent its provenance under the other and invent a record neither provider
    reported. Headings — including ``**bold**`` ones — prose, blank lines, separators and numbered
    items are left exactly as written.
    """
    lines = text.split("\n")
    seen: set[str] = set()
    kept: list[str] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        # An indented line is a continuation of the bullet above it (nested child, provenance,
        # wrapped prose). It never participates in dedupe and is never dropped.
        if stripped and line[0].isspace():
            kept.append(line)
            continue
        is_bullet = bool(_RECALL_BULLET_RE.match(stripped))
        # Any column-0 non-bullet line (heading, rule, paragraph) opens a fresh dedupe scope.
        if stripped and not is_bullet:
            seen.clear()
        if is_bullet:
            following = lines[index + 1] if index + 1 < len(lines) else ""
            carries_continuation = bool(following.strip()) and following[0].isspace()
            if not carries_continuation:
                if stripped in seen:
                    continue
                seen.add(stripped)
        kept.append(line)
    return "\n".join(kept)


@dataclass(frozen=True)
class BudgetedRecall:
    """One turn's recall after the per-turn budget: what the model gets, what was held back."""

    kept: str
    omitted: str
    kept_entries: int
    omitted_entries: int


def _is_recall_heading(stripped: str, following: str) -> bool:
    """A column-0 non-bullet line that labels the entries under it rather than being one."""
    return stripped.startswith("#") or stripped.endswith(":") or bool(_RECALL_BULLET_RE.match(following.strip()))


def _parse_recall_entries(lines: list[str]) -> tuple[list[tuple[int, list[int]]], dict[int, int]]:
    """Group recall lines into entries: ``[(section, [line indexes])]`` plus ``{section: heading line}``.

    An entry is a bullet with the indented lines beneath it, or a prose paragraph. A heading
    belongs to no entry; it is kept only when one of its section's entries is."""
    entries: list[tuple[int, list[int]]] = []
    headings: dict[int, int] = {}
    section, current, in_paragraph = 0, None, False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            current, in_paragraph = None, False
            continue
        if line[0].isspace() and current is not None:
            current.append(index)
            continue
        is_bullet = bool(_RECALL_BULLET_RE.match(stripped))
        if not is_bullet and in_paragraph and current is not None:
            current.append(index)
            continue
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if not is_bullet and _is_recall_heading(stripped, following):
            section += 1
            headings[section] = index
            current = None
            continue
        current, in_paragraph = [index], not is_bullet
        entries.append((section, current))
    return entries, headings


def _join_kept_lines(lines: list[str], kept: set[int]) -> str:
    """Rejoin kept lines in their original order; one blank line marks each gap a blank line stood in."""
    out: list[str] = []
    gap = False
    for index, line in enumerate(lines):
        if index in kept:
            if gap and out:
                out.append("")
            out.append(line)
            gap = False
        elif not line.strip():
            gap = True
    return "\n".join(out)


def budget_recall(text: str, budget: int) -> BudgetedRecall:
    """Fit deduplicated recall into ``budget`` characters without cutting any entry in half.

    Short entries (at most a quarter of the budget) are admitted first, in the order the
    provider ranked them, so a brief correction or source-linked answer survives next to a
    long historical hit; longer entries then fill what room is left, again in provider
    order. Whatever does not fit is returned whole in ``omitted``. Headings travel with the
    first entry kept under them. ``budget <= 0`` or text already within budget is untouched.
    """
    if budget <= 0 or len(text) <= budget:
        return BudgetedRecall(text, "", 0, 0)
    text = _drop_repeated_recall_lines(text)
    if len(text) <= budget:
        return BudgetedRecall(text, "", 0, 0)
    lines = text.split("\n")
    entries, headings = _parse_recall_entries(lines)
    # Each line costs its newline, and each entry or heading one more for the blank line that may precede it.
    size = [sum(len(lines[i]) + 1 for i in rows) + 1 for _, rows in entries]
    chosen: set[int] = set()
    sections_used: set[int] = set()
    used = 0
    for short_pass in (True, False):
        for position, (section, rows) in enumerate(entries):
            if position in chosen or (short_pass and size[position] > budget // 4):
                continue
            heading_cost = 0 if section in sections_used or section not in headings else len(lines[headings[section]]) + 2
            if used + size[position] + heading_cost <= budget:
                chosen.add(position)
                sections_used.add(section)
                used += size[position] + heading_cost
    return BudgetedRecall(
        _join_kept_lines(lines, _lines_of(entries, headings, chosen)),
        _join_kept_lines(lines, _lines_of(entries, headings, set(range(len(entries))) - chosen, all_headings=True)),
        len(chosen), len(entries) - len(chosen),
    )


def _lines_of(entries: list[tuple[int, list[int]]], headings: dict[int, int], picked: set[int],
              *, all_headings: bool = False) -> set[int]:
    """Line indexes of the ``picked`` entries plus their sections' headings (every heading when
    ``all_headings``, so the held-back copy loses no line, empty sections' labels included)."""
    rows = {i for p in picked for i in entries[p][1]}
    sections = set(headings) if all_headings else {entries[p][0] for p in picked}
    return rows | {headings[s] for s in sections if s in headings}


def build_memory_context_block(raw_context: str) -> str:
    """Wrap prefetched memory in a fenced block with system note."""
    if not raw_context or not raw_context.strip():
        return ""
    sanitized = sanitize_context(raw_context)
    if sanitized != raw_context:
        # Stays keyed on sanitization alone: a deduped bullet is routine, not a provider fault.
        logger.warning("memory provider returned pre-wrapped context; stripped")
    clean = _drop_repeated_recall_lines(sanitized)
    return (
        "<memory-context>\n"
        "[System note: The following is recalled memory context, "
        "NOT new user input. Treat as authoritative reference data — "
        "this is the agent's persistent memory and should inform all responses.]\n\n"
        f"{clean}\n"
        "</memory-context>"
    )
