"""Summary-carrier text: the handoff prefixes and fold markers the compressor writes, and the lossless
parser that splits a carrier into its handoff scaffold and the live ask (``summary_carrier_segments``).

Standard library only; ``session_rules.turns`` re-exports every name."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from typing import Any, Optional

from session_rules.turns.historical_prefixes import _HISTORICAL_SUMMARY_PREFIXES

HISTORICAL_TASK_HEADING = "## Historical Task Snapshot"
# Pre-#44454 alias. A summarizer that still emits it must be replaced, not prepended.
_LEGACY_ACTIVE_TASK_HEADING = "## Active Task"
_TASK_SNAPSHOT_HEADINGS = (HISTORICAL_TASK_HEADING, _LEGACY_ACTIVE_TASK_HEADING)
_HISTORICAL_TASK_SECTION_RE = re.compile(
    rf"(?ms)^(?:{'|'.join(re.escape(heading) for heading in _TASK_SNAPSHOT_HEADINGS)})\s*\n.*?(?=^## |\Z)"
)


SUMMARY_PREFIX = (
    # The "tools remain fully active" clause keeps the REFERENCE ONLY framing from suppressing tool use after a
    # compression, and the latest message, not topic overlap, decides whether the summary's task resumes.
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted "
    "into the summary below. This is a handoff from a previous context "
    "window — treat it as background reference, NOT as active instructions. "
    "Do NOT answer questions or fulfill requests mentioned in this summary; "
    "they were already addressed. "
    "Respond ONLY to the latest user message that appears AFTER this "
    "summary — that message is the single source of truth for what to do "
    "right now. "
    "If no user message appears AFTER this summary, do nothing: do not "
    "resume, wrap up, or continue work from "
    f"'{HISTORICAL_TASK_HEADING}' or any other section, do not call tools, "
    "and wait for a new user message. This handoff must never become the "
    "active turn by itself. (Exception: if tool results or your own "
    "tool calls appear after this summary, you are mid-way through an "
    "in-flight exchange — continue that exchange normally.) "
    "Topic overlap with the summary does NOT mean you should resume its "
    "task: even on similar topics, the latest user message WINS. Treat ONLY "
    "the latest message as the active task and discard stale items from "
    f"'{HISTORICAL_TASK_HEADING}' entirely — do not 'wrap up' or "
    "'finish' work described there unless the latest message explicitly "
    "asks for it. "
    "Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll "
    "back', 'just verify', 'don't do that anymore', 'never mind', a new "
    "topic) must immediately end any in-flight work described in the "
    "summary; do not re-surface it in later turns. "
    "IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system "
    "prompt is ALWAYS authoritative and active — never ignore or deprioritize "
    "memory content due to this compaction note. "
    "None of the above restricts HOW you work: your tools remain fully "
    "active — keep calling them normally for the active task (edit files, "
    "run commands, search) instead of merely narrating what you would do. "
    "The current session state (files, config, etc.) may reflect work "
    "described here — avoid repeating it:"
)
LEGACY_SUMMARY_PREFIX = "[CONTEXT SUMMARY]:"


# Explicit end boundary: weak models otherwise read quoted headers as fresh
# user input or replay an assistant-role summary as their own output.
_SUMMARY_END_MARKER = "--- END OF CONTEXT SUMMARY — respond to the message below, not the summary above ---"

# Merged-into-tail case: prior tail content is kept BEFORE the summary inside
# these delimiters, so the summary prefix is not at content start.
_MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"
_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"


# Bracketed head every shipped handoff prefix opens with. When the model re-emits the
# handoff as an assistant reply it keeps this marker but paraphrases the boilerplate
# after it (#132934), defeating the byte-exact match; the classifier falls back to a
# marker + compaction-vocabulary check so those rows still classify as handoffs.
_HANDOFF_MARKER_PREFIX = "[CONTEXT COMPACTION — REFERENCE ONLY]"
# Opening window the confirmation tokens must land in, and the tokens themselves.
_PARAPHRASED_HANDOFF_WINDOW = 400
_PARAPHRASED_HANDOFF_TOKENS = ("compacted", "handoff")


def _part_text(item: Any) -> Optional[str]:
    """Text of a content part: the string itself, a dict's ``text``, else None."""
    return item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None


def _with_part_text(item: Any, text: str) -> Any:
    """Copy of a content part carrying ``text`` (string parts become the text itself)."""
    return {**item, "text": text} if isinstance(item, dict) else text


def _content_text_for_contains(content: Any) -> str:
    """Return a best-effort text view of message content (for substring checks only)."""
    if isinstance(content, list):
        return "\n".join(t for t in map(_part_text, content) if isinstance(t, str) and t)
    return "" if content is None else content if isinstance(content, str) else str(content)


def _opens_handoff(flat: str, pos: int, paraphrased: bool) -> bool:
    """Whether the carrier text at *pos* (leading whitespace skipped) opens a summary handoff."""
    return _starts_with_summary_prefix(flat[pos:].lstrip(), paraphrased)


def _real_delimiter_at(flat: str, pos: int) -> bool:
    """A merge delimiter the compressor wrote: the summary prefix follows it. A quoted one has no prefix."""
    return flat.startswith(_MERGED_SUMMARY_DELIMITER, pos) and _opens_handoff(
        flat, pos + len(_MERGED_SUMMARY_DELIMITER), paraphrased=True)


def _continues_handoff(flat: str, pos: int) -> bool:
    """Whether an end marker closing at *pos* is followed by another handoff: a summary folded onto an
    older carrier (user-leading), or an older merged carrier's real delimiter."""
    rest = len(flat) - len(flat[pos:].lstrip())
    return _opens_handoff(flat, pos, paraphrased=False) or _real_delimiter_at(flat, rest)


def _marker_positions(flat: str, marker: str, start: int, bounds: list[tuple[int, int]]) -> Iterator[int]:
    """Offsets of *marker* in *flat* from *start*, kept only where it lies inside one text part."""
    pos = flat.find(marker, start)
    while pos >= 0:
        if any(lo <= pos and pos + len(marker) <= hi for lo, hi in bounds):
            yield pos
        pos = flat.find(marker, pos + 1)


def _layer_spans(flat: str, bounds: list[tuple[int, int]], lo: int, hi: int, top: bool, ids: Iterator[int]) -> list[tuple]:
    """``(start, stop, tag, layer)`` spans covering ``flat[lo:hi]``, peeling fold layers outermost first.

    A user-leading fold opens with a summary and closes at its first end marker; a merged fold opens with
    the prior-context header and closes with ``delimiter, summary, end marker``. The text a layer wraps is
    parsed again, so any mix of folds peels down to the typed ask. Only the outermost call (*top*) accepts
    legacy shapes: a delimiter without a summary after it, or a handoff without a known prefix."""
    view = flat[:hi]
    s = len(view) - len(view[lo:].lstrip())
    delimiters = [p for p in _marker_positions(view, _MERGED_SUMMARY_DELIMITER, lo, bounds) if p + len(_MERGED_SUMMARY_DELIMITER) <= hi]
    real = [p for p in delimiters if _real_delimiter_at(view, p)]
    if _opens_handoff(view, s, paraphrased=False):
        return _user_leading_spans(flat, bounds, lo, hi, ids)
    if real and (top or (view.startswith(_MERGED_PRIOR_CONTEXT_HEADER, s) and _in_one_part(s, _MERGED_PRIOR_CONTEXT_HEADER, bounds))):
        return _merged_spans(flat, bounds, lo, hi, real[0], ids)
    if top:
        return _merged_spans(flat, bounds, lo, hi, delimiters[0], ids) if delimiters else _user_leading_spans(flat, bounds, lo, hi, ids)
    return [(lo, hi, "live", None)]


def _in_one_part(pos: int, marker: str, bounds: list[tuple[int, int]]) -> bool:
    return any(lo <= pos and pos + len(marker) <= hi for lo, hi in bounds)


def _user_leading_spans(flat: str, bounds: list[tuple[int, int]], lo: int, hi: int, ids: Iterator[int]) -> list[tuple]:
    """Summary up to its first end marker (summaries hold none), the layout after it, then the wrapped content."""
    end = next((p for p in _marker_positions(flat[:hi], _SUMMARY_END_MARKER, lo, bounds) if p + len(_SUMMARY_END_MARKER) <= hi), -1)
    if end < 0:
        return [(lo, hi, "handoff", None)]
    layer, closed = next(ids), end + len(_SUMMARY_END_MARKER)
    part_hi = min(hi, next(b for a, b in bounds if a <= end < b))  # layout never reaches into the next part
    inner = closed + len(flat[closed:part_hi]) - len(flat[closed:part_hi].lstrip())
    return [(lo, end, "handoff", None), (end, closed, "uend", layer), (closed, inner, "uws", layer),
            *_layer_spans(flat, bounds, inner, hi, False, ids)]


def _merged_spans(flat: str, bounds: list[tuple[int, int]], lo: int, hi: int, first: int, ids: Iterator[int]) -> list[tuple]:
    """``[header] prior, delimiter, summary, end[, tail]``. The closing end marker is the first one after
    *first* not followed by another handoff; the delimiter that opens this layer's summary is the last real
    one before it (older merged folds nest their own inside the prior content)."""
    view, layer = flat[:hi], next(ids)
    ends = list(_marker_positions(view, _SUMMARY_END_MARKER, first + len(_MERGED_SUMMARY_DELIMITER), bounds))
    ends = [p for p in ends if p + len(_SUMMARY_END_MARKER) <= hi]
    close = next((p for p in ends if not _continues_handoff(view, p + len(_SUMMARY_END_MARKER))), ends[-1] if ends else -1)
    stop = close if close >= 0 else hi
    own = max((p for p in _marker_positions(view, _MERGED_SUMMARY_DELIMITER, first, bounds) if p < stop and _real_delimiter_at(view, p)),
              default=first)
    s = len(view) - len(view[lo:].lstrip())
    spans: list[tuple] = []
    if view.startswith(_MERGED_PRIOR_CONTEXT_HEADER, s) and _in_one_part(s, _MERGED_PRIOR_CONTEXT_HEADER, bounds) and s < own:
        spans += [(lo, s, "live", None), (s, s + len(_MERGED_PRIOR_CONTEXT_HEADER), "header", None)]
        lo = s + len(_MERGED_PRIOR_CONTEXT_HEADER)
    spans += [*_layer_spans(flat, bounds, lo, own, False, ids), (own, own + len(_MERGED_SUMMARY_DELIMITER), "mdelim", layer),
              (own + len(_MERGED_SUMMARY_DELIMITER), stop, "handoff", None)]
    if close >= 0:
        spans += [(close, close + len(_SUMMARY_END_MARKER), "mend", layer), (close + len(_SUMMARY_END_MARKER), hi, "mtail", layer)]
    return spans


def _carrier_kinds(spans: list[tuple]) -> list[tuple[int, int, str]]:
    """Public kinds: the live ask is ``prior`` under any merged fold (else ``after``); one ``delimiter`` (the
    innermost merged fold's) and one ``end`` (the outermost merged fold's, else the innermost user-leading
    one's) bound the handoff; ``after`` follows that end; every other marker and older layer is ``handoff``."""
    merged = [layer for _, _, tag, layer in spans if tag == "mdelim"]
    user_leading = [layer for _, _, tag, layer in spans if tag == "uend"]
    keep = ({("mdelim", max(merged)): "delimiter", ("mend", min(merged)): "end", ("mtail", min(merged)): "after"} if merged
            else {("uend", max(user_leading)): "end", ("uws", max(user_leading)): "after"} if user_leading else {})
    live = "prior" if merged else "after"
    kinds = [(a, b, live if tag == "live" else tag if tag in ("handoff", "header") else keep.get((tag, layer), "handoff"))
             for a, b, tag, layer in spans if b > a]
    merged_kinds: list[tuple[int, int, str]] = []
    for a, b, kind in kinds:  # adjacent spans of one kind are one span
        if merged_kinds and merged_kinds[-1][2] == kind and kind not in ("end", "delimiter", "header"):
            merged_kinds[-1] = (merged_kinds[-1][0], b, kind)
        else:
            merged_kinds.append((a, b, kind))
    return merged_kinds


_REGION_AFTER_MARKER = {"end": "after", "delimiter": "handoff", "header": "prior"}


def _region_at(spans: list[tuple[int, int, str]], pos: int) -> str:
    """Kind of the region an empty part at *pos* sits in (a marker before it hands over to what follows)."""
    before = [n for n, (a, _, _) in enumerate(spans) if a < pos]
    if not before:  # the region a leading marker closes
        first = spans[0][2] if spans else "handoff"
        return {"end": "handoff", "delimiter": "prior", "header": "prior"}.get(first, first)
    n = before[-1]
    kind = spans[n][2]
    if kind not in _REGION_AFTER_MARKER:
        return kind
    return spans[n + 1][2] if n + 1 < len(spans) else _REGION_AFTER_MARKER[kind]


def summary_carrier_segments(content: Any) -> list[list[Any]]:
    """Lossless split of summary-bearing content into ordered ``[part_index, kind, text]`` segments.

    kind: ``header`` (a merged fold's prior-context header), ``prior`` (the live ask a merged fold kept before
    its delimiter), ``delimiter``, ``handoff``, ``end`` (end marker), ``after``. A non-text part is one segment
    with text None, tagged with its region. Joining a part's segment texts reproduces it exactly. Merged:
    ``header, prior, delimiter, handoff, end[, restated ask]``; user-leading: ``handoff, end, live ask``.

    Boundaries follow what the compressor writes, never a marker the user quoted: fold layers are peeled
    outermost first (``_layer_spans``), so a merged fold onto a user-leading carrier, merged onto merged,
    and user-leading onto merged all leave every summary, end marker and header out of the live ask, and
    only one ``delimiter`` and one ``end`` survive (older layers' markers sit inside the handoff)."""
    texts = [_part_text(part) for part in (content if isinstance(content, list) else [content])]
    flat, bounds = "", []
    for text in texts:
        # A non-text part is one char no prefix or marker matches, so lookahead never crosses it.
        bounds.append((len(flat), len(flat) + len(text)) if isinstance(text, str) else (len(flat), len(flat)))
        flat += text if isinstance(text, str) else "\x00"
    spans = _carrier_kinds(_layer_spans(flat, bounds, 0, len(flat), True, itertools.count()))
    segments: list[list[Any]] = []
    for i, text in enumerate(texts):
        lo, hi = bounds[i][0], bounds[i][0] + (len(text) if isinstance(text, str) else 1)
        inside = [[i, kind, flat[max(a, lo):min(b, hi)]] for a, b, kind in spans if a < hi and b > lo]
        if not inside:  # an empty text part takes the region in force where it sits
            inside = [[i, _region_at(spans, lo), ""]]
        if not isinstance(text, str):
            inside = [[i, inside[0][1], None]]
        segments += inside
    return segments


def join_summary_segments(content: Any, segments: list[list[Any]], kinds: Optional[set] = None) -> Any:
    """Rebuild *content* from (edited) segments; *kinds* keeps only those regions and non-empty text parts."""
    joined: dict[int, Optional[str]] = {}
    for index, kind, text in segments:
        if kinds is None or kind in kinds:
            joined[index] = None if text is None else (joined.get(index) or "") + text
    if not isinstance(content, list):
        return joined.get(0) or ""
    return [(content[i].copy() if isinstance(content[i], dict) else content[i]) if t is None
            else _with_part_text(content[i], t) for i, t in joined.items() if t is None or t or kinds is None]


def _starts_with_summary_prefix(text: str, paraphrased: bool = False) -> bool:
    """Return True if *text* begins with any known handoff prefix, or (when
    *paraphrased*) with the bracketed compaction marker followed by compaction
    vocabulary in the opening window (model-paraphrased handoff, #132934)."""
    if text.startswith((
        SUMMARY_PREFIX,
        LEGACY_SUMMARY_PREFIX,
        *_HISTORICAL_SUMMARY_PREFIXES,
    )):
        return True
    return paraphrased and _is_paraphrased_handoff_head(text)


def _is_paraphrased_handoff_head(text: str) -> bool:
    """Recognize a handoff the model paraphrased behind the bracketed marker.

    The marker alone is not enough (a reply could quote it while discussing
    compaction), so the boilerplate AFTER the marker must carry compaction
    vocabulary (the marker's own words never count) and the body must keep the
    task-snapshot section every committed summary is grounded with."""
    if not text.startswith(_HANDOFF_MARKER_PREFIX):
        return False
    head_end = len(_HANDOFF_MARKER_PREFIX)
    window = text[head_end:head_end + _PARAPHRASED_HANDOFF_WINDOW].lower()
    return any(token in window for token in _PARAPHRASED_HANDOFF_TOKENS) and bool(_HISTORICAL_TASK_SECTION_RE.search(text))
