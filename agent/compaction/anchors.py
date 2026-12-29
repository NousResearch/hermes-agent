"""Extract and rank exact identifiers for lean compaction summaries.

Also re-exports the transcript anchors (``agent.compaction.transcript_anchors``) and the context accounting
helpers (``agent.compaction.context_accounting``) under the compaction anchor surface.
"""

import heapq
import importlib
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

_FILE_EXT_PATTERN = (
    r"(?:py|ts|tsx|js|jsx|rs|go|java|c|cpp|h|sql|md|txt|rst|yaml|yml|json|jsonl|"
    r"toml|ini|cfg|sh|ps1|csv|tsv|xlsx|xls|pdf|docx|doc|pptx|eml|msg|ics|vcf|html|htm|xml|log)"
)
_FILE = re.compile(rf"\b(?:[\w./-]+/)?[\w.-]+\.{_FILE_EXT_PATTERN}(?:\.\w{{2,4}})?\b")
_PATH_RUN = re.compile(r"[\w./-]+")
_WORD_BOUNDARY = re.compile(r"\b")


def _file_matches(text: str) -> Iterator[re.Match[str]]:
    """Skip runs without a dot and avoid retrying every boundary on a miss."""
    pos = 0
    while (dot := text.find(".", pos)) >= 0:
        left = dot
        while left > pos and (text[left - 1].isalnum() or text[left - 1] in "_./-"):
            left -= 1
        run = _PATH_RUN.match(text, dot)
        assert run is not None  # starts with a dot
        pos = run.end()
        boundary = _WORD_BOUNDARY.search(text, left, pos)
        if boundary and (match := _FILE.match(text, boundary.start())):
            yield match


_BRANCH_KINDS = ("fix", "feat", "docs", "refactor", "chore", "salvage", "ent")
_BRANCH = re.compile(rf"\b(?:{'|'.join(_BRANCH_KINDS)})/[A-Za-z0-9._/-]{{3,60}}")
_ERROR_WORDS = ("Exception", "ENOSPC", "EACCES", "SIGKILL", "Traceback")
_ERROR = re.compile(rf"\b(?:[A-Z][a-zA-Z]*Error|{'|'.join(_ERROR_WORDS)})\b[^\n]{{0,90}}")


def _occurrences(text: str, literal: str) -> Iterator[int]:
    at = text.find(literal)
    while at >= 0:
        yield at
        at = text.find(literal, at + 1)


def _error_name_starts(text: str) -> Iterator[int]:
    """Where the ASCII-letter run holding each ``Error`` begins, once per run."""
    seen = 0
    for at in _occurrences(text, "Error"):
        start = at
        while start > seen and text[start - 1].isascii() and text[start - 1].isalpha():
            start -= 1
        if start > seen or not seen:
            yield start
        seen = at + 1


def _matches_at(text: str, pattern: re.Pattern[str], *starts: Iterator[int]) -> Iterator[re.Match[str]]:
    """``pattern.finditer(text)`` when every match begins at one of *starts* (each ascending). A leading
    ``\\b`` makes the regex engine stop at every character; ``str.find`` skips to the few candidates."""
    end = 0
    for start in heapq.merge(*starts):
        if start >= end and (match := pattern.match(text, start)):
            yield match
            end = match.end()


def _branch_matches(text: str) -> Iterator[re.Match[str]]:
    return _matches_at(text, _BRANCH, *(_occurrences(text, f"{kind}/") for kind in _BRANCH_KINDS))


def _error_matches(text: str) -> Iterator[re.Match[str]]:
    return _matches_at(text, _ERROR, _error_name_starts(text), *(_occurrences(text, word) for word in _ERROR_WORDS))


# Same matches as the pattern's own ``finditer``, without its scan of every position.
_SCANNERS: dict[re.Pattern[str], Callable[[str], Iterator[re.Match[str]]]] = {
    _FILE: _file_matches, _BRANCH: _branch_matches, _ERROR: _error_matches}


# Anchor ledger: mechanically harvested exact identifiers, no LLM, so needle facts
# (SHAs, ids, error strings) cannot be paraphrased away; also a session_search map.
_LEAN_ANCHOR_HEADING = "## Anchor Index (mechanically extracted, exact)"
_LEAN_ANCHOR_BUDGET_CHARS = 7_000
_ERRORS_LABEL = "errors"
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("branches", _BRANCH, 40),
    ("files", _FILE, 90),
    ("record_ids", re.compile(r"\b[A-Z]{2,10}-\d{2,10}(?:-[A-Z0-9]{1,10})?\b"), 80),
    ("amounts_dates", re.compile(r"(?:\$|€|£)\d[\d,]*(?:\.\d{2})?\b|\b20\d{2}-[01]\d-[0-3]\d(?:[T\s][0-2]\d:[0-5]\d)?\b"), 60),
    (_ERRORS_LABEL, _ERROR, 40),
    ("handles", re.compile(r"@[A-Za-z0-9-]{3,30}\b"), 40),
    ("urls", re.compile(r"https?://[^\s)\"']{10,110}"), 30),
]
_ANCHOR_NOISE = frozenset({"@teknium", "@teknium1"})  # session owner, in every transcript

# Render format, read back by anchor_index_entries. A category's values share one ``label: v1, v2(x3)`` line:
# none of them holds a space. An error value is free text (``ValueError: expected 3, got 4``), so each error has
# its own ``error: <value>`` line. ``(xN)`` is the count, written when N > 1 or when the value itself ends like
# a count (``retry failed (x2)`` seen once renders ``retry failed (x2)(x1)``), so stripping one suffix is exact.
_ANCHOR_JOINER = ", "
_ERROR_LINE_LABEL = "error"
_ANCHOR_LINE = re.compile(r"^(?P<label>[A-Za-z_/ ]{1,40}): (?P<body>.+)$")
_ANCHOR_COUNT = re.compile(r"\(x(?P<n>\d+)\)$")


class AnchorEntry(NamedTuple):
    """One listed identifier: its category label, exact value and occurrence count."""

    label: str
    value: str
    count: int = 1


def _render_entry(value: str, count: int) -> str:
    return f"{value}(x{count})" if count > 1 or _ANCHOR_COUNT.search(value) else value


def _ranked(label: str, pattern: re.Pattern[str], text: str, carried: list[AnchorEntry]) -> list[tuple[str, int]]:
    """*label*'s values by total count (carried + this text). At equal counts a value this text holds wins,
    the more recent first; carried-only values keep their earlier order."""
    counts: dict[str, int] = {}
    last_seen: dict[str, int] = {}
    for n, m in enumerate(_SCANNERS.get(pattern, pattern.finditer)(text) if text else ()):
        val = m.group(0).strip().rstrip(".,;:")
        if val.lower() in _ANCHOR_NOISE:
            continue
        counts[val] = counts.get(val, 0) + 1
        last_seen[val] = n
    carried_rank: dict[str, int] = {}
    for rank, entry in enumerate(carried):
        if entry.value.lower() not in _ANCHOR_NOISE and entry.value not in carried_rank:
            carried_rank[entry.value] = rank
            counts[entry.value] = counts.get(entry.value, 0) + entry.count

    def key(v: str) -> tuple[int, int, int]:
        return (-counts[v], 0, -last_seen[v]) if v in last_seen else (-counts[v], 1, carried_rank[v])

    return [(v, counts[v]) for v in sorted(counts, key=key)]


def build_anchor_index(text: str, *, searchable: bool = True, carried: Sequence[AnchorEntry] = ()) -> str:
    """Rank exact identifiers by frequency, breaking ties by recency. ``carried`` (an earlier index's entries, from
    :func:`anchor_index_entries`) seeds each category's counts without re-scanning those values as text. The
    budget is spent per entry: first each category's top entry, then the rest in category order, so a large
    category never removes itself or the categories after it. ``searchable`` (the session can call
    ``session_search``) lets the trailer name the tool."""
    by_label: dict[str, list[AnchorEntry]] = {}
    for entry in carried:
        by_label.setdefault(entry.label, []).append(entry)
    ranked = {label: [_render_entry(v, n) for v, n in _ranked(label, pattern, text, by_label.get(label, []))[:cap]]
              for label, pattern, cap in _ANCHOR_PATTERNS}
    admitted: dict[str, list[int]] = {label: [] for label in ranked}
    used = 0

    def admit(label: str, i: int) -> None:
        nonlocal used
        if label == _ERRORS_LABEL:
            cost = len(_ERROR_LINE_LABEL) + 2 + len(ranked[label][i])
        else:
            cost = (len(_ANCHOR_JOINER) if admitted[label] else len(label) + 2) + len(ranked[label][i])
        if used + cost <= _LEAN_ANCHOR_BUDGET_CHARS:
            admitted[label].append(i)
            used += cost

    for label, entries in ranked.items():
        if entries:
            admit(label, 0)
    for label, entries in ranked.items():
        for i in range(1, len(entries)):
            admit(label, i)
    lines: list[str] = []
    for label, kept in admitted.items():
        values = [ranked[label][i] for i in sorted(kept)]
        if label == _ERRORS_LABEL:
            lines += [f"{_ERROR_LINE_LABEL}: {value}" for value in values]
        elif values:
            lines.append(f"{label}: " + _ANCHOR_JOINER.join(values))
    if not lines:
        return ""
    return "\n\n" + _LEAN_ANCHOR_HEADING + "\n" + "\n".join(lines) + _anchor_trailer(searchable)


_ANCHOR_TRAILER_LEAD = "\n(Exact identifiers from the compacted region — use these verbatim"
_ANCHOR_TRAILER_SEARCH = ", and as session_search query anchors to recover their full context.)"
_LABELS = frozenset(label for label, _, _ in _ANCHOR_PATTERNS)


def _legacy_error_starts(body: str) -> list[int]:
    """Entry starts in an index written before errors had a line each (``errors: A, B``): a joiner begins a new
    entry only where the text after it starts another error match, so ``, got 4`` stays in its error."""
    starts, at = [0], body.find(_ANCHOR_JOINER)
    while at >= 0:
        nxt = at + len(_ANCHOR_JOINER)
        if _ERROR.match(body, nxt):
            starts.append(nxt)
        at = body.find(_ANCHOR_JOINER, nxt)
    return starts


def _parsed_entry(label: str, rendered: str) -> AnchorEntry | None:
    rendered = rendered.strip()
    match = _ANCHOR_COUNT.search(rendered)
    value = rendered[:match.start()] if match else rendered
    return AnchorEntry(label, value, int(match["n"]) if match else 1) if value else None


def anchor_index_entries(section: str) -> list[AnchorEntry]:
    """The entries a rendered Anchor Index (:func:`build_anchor_index` output) lists, in rank order, each value
    exact and its count read back. Lines split on ``\\n`` only, as rendered; heading and trailer are skipped."""
    entries: list[AnchorEntry] = []
    for line in section.split("\n"):
        if (match := _ANCHOR_LINE.match(line.rstrip("\r"))) is None:
            continue
        label, body = match["label"], match["body"]
        if label == _ERROR_LINE_LABEL:
            pieces = [body]
            label = _ERRORS_LABEL
        elif label not in _LABELS:
            continue
        else:
            starts = _legacy_error_starts(body) if label == _ERRORS_LABEL else None
            pieces = ([body[a:b - len(_ANCHOR_JOINER)] for a, b in zip(starts, [*starts[1:], len(body) + len(_ANCHOR_JOINER)])]
                      if starts is not None else body.split(_ANCHOR_JOINER))
        entries += [entry for piece in pieces if (entry := _parsed_entry(label, piece)) is not None]
    return entries


def _anchor_trailer(searchable: bool) -> str:
    return _ANCHOR_TRAILER_LEAD + (_ANCHOR_TRAILER_SEARCH if searchable else ".)")


def gate_anchor_trailer(text: str, searchable: bool) -> str:
    """*text* with every generated anchor-index trailer it carries (an earlier compaction's, echoed by the
    summarizer or kept in a prepared summary) rewritten for the tools the session has now."""
    return text.replace(_anchor_trailer(not searchable), _anchor_trailer(searchable))


# Re-exports, resolved on first use so importing the index stays light. In-repo callers import these names
# from their defining module: a process that outlived the update may hold a copy of this module from before
# the re-exports existed, and a name imported through it would fail there.
_REEXPORTS: dict[str, str] = {
    "CompressedUserTurnOutcome": "agent.compaction.transcript_anchors",
    "UsageAnchor": "agent.compaction.context_accounting",
    "agent_context_marker": "agent.compaction.context_accounting",
    "agent_context_suffix": "agent.compaction.context_accounting",
    "anchored_context_tokens": "agent.compaction.context_accounting",
    "anchored_reading": "agent.compaction.context_accounting",
    "capture_usage_anchor": "agent.compaction.context_accounting",
    "configured_context_length_for_runtime": "agent.compaction.context_accounting",
    "context_pin_suffix": "agent.compaction.context_accounting",
    "context_window_marker": "agent.compaction.context_accounting",
    "context_window_suffix": "agent.compaction.context_accounting",
    "conversation_history_after_compression": "agent.compaction.transcript_anchors",
    "is_context_pinned": "agent.compaction.context_accounting",
    "is_fallback_context_length": "agent.compaction.context_accounting",
    "message_fingerprint": "agent.compaction.context_accounting",
    "persist_usage_anchor": "agent.compaction.context_accounting",
    "persisted_anchor_tokens": "agent.compaction.context_accounting",
    "release_discarded_reply": "agent.compaction.context_accounting",
    "repriced_usage_anchor": "agent.compaction.context_accounting",
    "restore_usage_anchor": "agent.compaction.context_accounting",
    "set_usage_anchor": "agent.compaction.context_accounting",
    "unpriced_delta": "agent.compaction.context_accounting",
    "warn_once_on_pin_disagreement": "agent.compaction.context_accounting",
}


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
