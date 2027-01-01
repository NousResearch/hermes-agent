"""Extract and rank exact identifiers for lean compaction summaries.

Also re-exports the transcript anchors (``agent.compaction.transcript_anchors``) and the context accounting
helpers (``agent.compaction.context_accounting``) under the compaction anchor surface.
"""

import heapq
import importlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

from agent.compaction.attempt import _extract_tool_call_name_and_args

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
_ERRORS_LABEL = "errors"
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("branches", _BRANCH, 40),
    ("files", _FILE, 80),
    (_ERRORS_LABEL, _ERROR, 40),
    ("handles", re.compile(r"@[A-Za-z0-9-]{3,30}\b"), 40),
    ("urls", re.compile(r"https?://[^\s)\"']{10,110}"), 30),
]
_ANCHOR_NOISE = frozenset({"@teknium", "@teknium1"})  # session owner, in every transcript

# The one category with no regex: exact paths from the tool calls' path arguments, most recent first.
_TOUCHED_LABEL = "touched"
_TOUCHED_CAP = 40
_EXPLICIT_PATH_KEYS = frozenset({"path", "file_path", "output_path", "filename", "file"})


def _explicit_path(value: Any) -> str | None:
    """The value when it is a usable path argument: a short single-line string that is not a URL."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value and len(value) <= 300 and not any(c in value for c in "\r\n") and "://" not in value:
        return value
    return None


def _call_path_arguments(tool_call: Any) -> Iterator[str]:
    _, arguments = _extract_tool_call_name_and_args(tool_call)
    try:
        parsed = json.loads(arguments) if arguments else {}
    except (TypeError, ValueError, RecursionError):
        return
    if isinstance(parsed, dict):
        for key, value in parsed.items():
            if key in _EXPLICIT_PATH_KEYS and (path := _explicit_path(value)):
                yield path


def tool_call_paths(messages: list[dict[str, Any]]) -> list[str]:
    """Exact paths the compacted tool calls name in their own path arguments, one per path, ordered by last touch.

    Read from the arguments, never from a text: a file that was only read or edited (never echoed in prose
    or a result) is invisible to every regex harvest, and so is any extension outside a regex's list."""
    paths: list[str] = []
    for msg in messages:
        calls = msg.get("tool_calls") or () if isinstance(msg, dict) and msg.get("role") == "assistant" else ()
        for path in (path for call in calls for path in _call_path_arguments(call)):
            if path in paths:  # a re-edit moves the path to the newest end
                paths.remove(path)
            paths.append(path)
    return paths

# Render format, read back by anchor_index_entries. A category's values share one ``label: v1, v2(x3)`` line:
# none of them holds a space. An error value is free text (``ValueError: expected 3, got 4``), so each error has
# its own ``error: <value>`` line. ``(xN)`` is the count, written when N > 1 or when the value itself ends like
# a count (``retry failed (x2)`` seen once renders ``retry failed (x2)(x1)``), so stripping one suffix is exact.
_ANCHOR_JOINER = ", "
_ERROR_LINE_LABEL = "error"
_ANCHOR_LINE = re.compile(r"^(?P<label>[A-Za-z/ ]{1,40}): (?P<body>.+)$")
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
    matches = _SCANNERS.get(pattern, pattern.finditer)(text) if text else ()
    found = [v for m in matches if (v := m.group(0).strip().rstrip(".,;:")).lower() not in _ANCHOR_NOISE]
    seeds: dict[str, int] = {}
    for entry in carried:
        if entry.value.lower() not in _ANCHOR_NOISE:
            seeds.setdefault(entry.value, entry.count)
    counts = Counter(found)
    counts.update(seeds)
    # Position in the tie order: this text's values from the last seen back, then the carried ones.
    order = {v: i for i, v in enumerate(seeds)} | {v: -i for i, v in enumerate(found, start=1)}
    return sorted(counts.items(), key=lambda item: (-item[1], order[item[0]]))


def build_anchor_index(
    text: str, *, searchable: bool = True, carried: Sequence[AnchorEntry] = (), touched: Sequence[str] = (),
) -> str:
    """Rank exact identifiers by frequency, breaking ties by recency. ``carried`` (an earlier index's entries, from
    :func:`anchor_index_entries`) seeds each category's counts without re-scanning those values as text. The
    budget is spent per entry: first each category's top entry, then the rest in category order, so a large
    category never removes itself or the categories after it. ``searchable`` (the session can call
    ``session_search``) lets the trailer name the tool. ``touched`` are the paths the compaction's tool calls
    named themselves (most recent first); the ``files`` regex only sees message text, so those go last."""
    ranked: dict[str, list[str]] = {
        label: [_render_entry(v, n) for v, n in _ranked(label, pattern, text, [e for e in carried if e.label == label])[:cap]]
        for label, pattern, cap in _ANCHOR_PATTERNS
    }
    fresh: list[str] = []
    for value in [*reversed(list(touched)), *(e.value for e in carried if e.label == _TOUCHED_LABEL)]:
        if value not in fresh:
            fresh.append(value)
    ranked[_TOUCHED_LABEL] = fresh[:_TOUCHED_CAP]
    admitted: dict[str, list[str]] = {label: [] for label in ranked}
    used = 0
    slots = [(i, label, value) for label, values in ranked.items() for i, value in enumerate(values)]
    for _, label, value in sorted(slots, key=lambda slot: slot[0] > 0):  # stable: top entries, then category order
        if label == _ERRORS_LABEL:
            lead = len(_ERROR_LINE_LABEL) + 2
        else:
            lead = len(_ANCHOR_JOINER) if admitted[label] else len(label) + 2
        if used + lead + len(value) <= _LEAN_ANCHOR_BUDGET_CHARS:
            admitted[label].append(value)
            used += lead + len(value)
    lines: list[str] = []
    for label, values in admitted.items():
        if label == _ERRORS_LABEL:
            lines += [f"{_ERROR_LINE_LABEL}: {value}" for value in values]
        elif values:
            lines.append(f"{label}: " + _ANCHOR_JOINER.join(values))
    return "\n\n" + _LEAN_ANCHOR_HEADING + "\n" + "\n".join(lines) + _anchor_trailer(searchable) if lines else ""


_ANCHOR_TRAILER_LEAD = "\n(Exact identifiers from the compacted region — use these verbatim"
_ANCHOR_TRAILER_SEARCH = ", and as session_search query anchors to recover their full context.)"
_LABELS = frozenset(label for label, _, _ in _ANCHOR_PATTERNS) | {_TOUCHED_LABEL}


def _listed_values(label: str, body: str) -> list[str]:
    """The rendered values of one ``label: ...`` line. In an index written before errors had a line each
    (``errors: A, B``) a joiner begins a new entry only where another error match starts, so ``, got 4`` stays
    in its error."""
    pieces = body.split(_ANCHOR_JOINER)
    if label != _ERRORS_LABEL:
        return pieces
    values = pieces[:1]
    for piece in pieces[1:]:
        if _ERROR.match(piece):
            values.append(piece)
        else:
            values[-1] += _ANCHOR_JOINER + piece
    return values


def _parsed_entry(label: str, rendered: str) -> AnchorEntry | None:
    rendered = rendered.strip()
    match = _ANCHOR_COUNT.search(rendered)
    value = rendered[:match.start()] if match else rendered
    return AnchorEntry(label, value, int(match["n"]) if match else 1) if value else None


def anchor_index_entries(section: str) -> list[AnchorEntry]:
    """The entries a rendered Anchor Index (:func:`build_anchor_index` output) lists, in rank order, each value
    exact and its count read back. Lines split on ``\\n`` only, as rendered; heading and trailer are skipped."""
    entries: list[AnchorEntry | None] = []
    for line in section.split("\n"):
        match = _ANCHOR_LINE.match(line.rstrip("\r"))
        if match is None:
            continue
        label, body = match["label"], match["body"]
        if label == _ERROR_LINE_LABEL:
            entries.append(_parsed_entry(_ERRORS_LABEL, body))
        elif label in _LABELS:
            entries += [_parsed_entry(label, value) for value in _listed_values(label, body)]
    return [entry for entry in entries if entry is not None]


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
    **dict.fromkeys(("CompressedUserTurnOutcome", "conversation_history_after_compression"),
                    "agent.compaction.transcript_anchors"),
    **dict.fromkeys((
        "UsageAnchor", "agent_context_marker", "agent_context_suffix", "anchored_context_tokens",
        "anchored_reading", "capture_usage_anchor", "configured_context_length_for_runtime", "context_pin_suffix",
        "context_window_marker", "context_window_suffix", "is_context_pinned", "is_fallback_context_length",
        "message_fingerprint", "persist_usage_anchor", "persisted_anchor_tokens", "release_discarded_reply",
        "repriced_usage_anchor", "restore_usage_anchor", "set_usage_anchor", "unpriced_delta",
        "warn_once_on_pin_disagreement",
    ), "agent.compaction.context_accounting"),
}


def __getattr__(name: str) -> Any:
    module = _REEXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
