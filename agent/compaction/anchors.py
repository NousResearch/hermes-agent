"""Extract and rank exact identifiers for lean compaction summaries.

Also re-exports the transcript anchors (``agent.compaction.transcript_anchors``) and the context accounting
helpers (``agent.compaction.context_accounting``) under the compaction anchor surface.
"""

import heapq
import importlib
import re
from collections.abc import Callable, Iterator
from typing import Any

_FILE = re.compile(r"\b[\w./-]+/[\w.-]+\.(?:py|ts|tsx|js|rs|md|yaml|yml|json|toml|sh)\b")
_PATH_RUN = re.compile(r"[\w./-]+")
_WORD_BOUNDARY = re.compile(r"\b")


def _file_matches(text: str) -> Iterator[re.Match[str]]:
    """Skip runs without a slash and avoid retrying every boundary on a miss."""
    pos = 0
    while (slash := text.find("/", pos)) >= 0:
        left = slash
        while left > pos and (text[left - 1].isalnum() or text[left - 1] in "_.-"):
            left -= 1
        run = _PATH_RUN.match(text, slash)
        assert run is not None  # starts with a slash
        pos = run.end()
        if text.find(".", slash, pos) < 0:
            continue
        # Any later valid path in this run can extend back to the first
        # boundary: the greedy directory prefix accepts every run character.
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
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("branches", _BRANCH, 40),
    ("files", _FILE, 80),
    ("errors", _ERROR, 40),
    ("handles", re.compile(r"@[A-Za-z0-9-]{3,30}\b"), 40),
    ("urls", re.compile(r"https?://[^\s)\"']{10,110}"), 30),
]
_ANCHOR_NOISE = frozenset({"@teknium", "@teknium1"})  # session owner, in every transcript
_ANCHOR_JOINER = ", "  # between the values of one category line; anchor_index_entries reads it back


def build_anchor_index(text: str, *, searchable: bool = True) -> str:
    """Rank exact identifiers by frequency, breaking ties by recency. ``searchable`` (the session can call
    ``session_search``) lets the trailer name the tool; otherwise the trailer only says to use them verbatim."""
    if not text:
        return ""
    sections: list[str] = []
    used = 0
    for label, pattern, cap in _ANCHOR_PATTERNS:
        counts: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        matches = _SCANNERS.get(pattern, pattern.finditer)(text)
        for n, m in enumerate(matches):
            val = m.group(0).strip().rstrip(".,;:")
            if val.lower() in _ANCHOR_NOISE:
                continue
            counts[val] = counts.get(val, 0) + 1
            last_seen[val] = n
        if not counts:
            continue
        ranked = sorted(counts, key=lambda v: (-counts[v], -last_seen[v]))[:cap]
        line = f"{label}: " + _ANCHOR_JOINER.join(f"{v}(x{counts[v]})" if counts[v] > 1 else v for v in ranked)
        if used + len(line) > _LEAN_ANCHOR_BUDGET_CHARS:
            break
        sections.append(line)
        used += len(line)
    if not sections:
        return ""
    return "\n\n" + _LEAN_ANCHOR_HEADING + "\n" + "\n".join(sections) + _anchor_trailer(searchable)


_ANCHOR_TRAILER_LEAD = "\n(Exact identifiers from the compacted region — use these verbatim"
_ANCHOR_TRAILER_SEARCH = ", and as session_search query anchors to recover their full context.)"
_ANCHOR_LINE = re.compile(r"^(?P<label>[A-Za-z/ ]{1,40}): (?P<body>.+)$")
_ANCHOR_COUNT = re.compile(r"\(x\d+\)$")
_ERRORS_LABEL = "errors"


def _entry_starts(label: str, body: str) -> list[int]:
    """Where each entry of a rendered ``label: v1, v2(x3)`` line begins. Only an error value is free text and may
    hold the joiner itself (``ValueError: expected 3 columns, got 4``), so an errors entry begins only where the
    text after a joiner starts another error match; every other category's values hold no space."""
    starts, at = [0], body.find(_ANCHOR_JOINER)
    while at >= 0:
        nxt = at + len(_ANCHOR_JOINER)
        if label != _ERRORS_LABEL or _ERROR.match(body, nxt):
            starts.append(nxt)
        at = body.find(_ANCHOR_JOINER, nxt)
    return starts


def anchor_index_entries(section: str) -> list[str]:
    """The identifiers a rendered Anchor Index (``build_anchor_index`` output) lists, in order, each whole and
    without its ``(xN)`` count; the heading and trailer lines are skipped. The read side of the render format."""
    entries: list[str] = []
    for line in section.splitlines():
        if (match := _ANCHOR_LINE.match(line)) is None:
            continue
        label, body = match["label"], match["body"]
        starts = _entry_starts(label, body)
        for start, end in zip(starts, [*starts[1:], len(body) + len(_ANCHOR_JOINER)]):
            if entry := _ANCHOR_COUNT.sub("", body[start:end - len(_ANCHOR_JOINER)].strip()):
                entries.append(entry)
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
