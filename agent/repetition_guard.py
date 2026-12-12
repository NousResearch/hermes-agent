"""Cheap content-sanity checks for model output, completed or still streaming.

A model in a degenerate repetition loop can spend its ENTIRE output budget echoing one fragment;
the ``finish_reason=length`` continuation would then stitch it into the final response with a
"continue" nudge (one incident: a 60k-char turn delivered as 31 Discord messages). This detects
repetition-dominated fragments BEFORE the nudge so the turn aborts with a clear error. Deliberately
conservative: only LONG verbatim repeats (60+ chars) covering a majority of the fragment trip it.
"""

from __future__ import annotations

import math
from collections import Counter

try:
    from httpx import RemoteProtocolError as _StreamTransportError
except ImportError:  # minimal/bootstrap installs without httpx: no httpx stream exists to retry
    _StreamTransportError = ConnectionError

# Below this length the check doesn't run: short truncations trivially
# contain repeated tokens and are legitimately continued.
MIN_FRAGMENT_LENGTH = 400
# Exact-repeat window; far beyond ordinary phrasing reuse (citations, headings, similar code).
_REPEAT_WINDOW = 60
# A window repeating at least this often is a signal even for short fragments.
_MIN_REPEAT_COUNT = 5
# "Repetition-dominated" = repeated windows cover at least this fraction.
_DOMINANCE_RATIO = 0.5

# What an interrupt checkpoint says INSTEAD of a repetition-dominated partial. Replaying the
# looped bytes (as the redirect's api_content or as the interrupted assistant row) re-seeds the
# loop on the next request and the corruption survives restarts (#112764); the model only needs
# to know the reply degenerated and was cut off.
REPETITION_LOOP_INTERRUPTED = "[the reply degenerated into a repetition loop and was interrupted]"

# Server-side loop detectors end the request with their own finish_reason: vLLM's
# ``repetition_detection`` and tabbyAPI send ``repetition``, Kimi-family chat endpoints ``repeat``.
# The reply is the loop, so it gets the same verdict as a client-side stream cut.
PROVIDER_REPETITION_FINISH_REASONS = frozenset({"repetition", "repeat"})

# Sampling bounds keep the general path linear in output size with a small,
# fixed multiplier. A dominant contiguous run necessarily crosses many of
# these evenly spaced anchors.
_MAX_ANCHOR_SAMPLES = 32
_MAX_ANCHOR_MATCHES = 8


# ``is_runaway_repetition``: a multi-line partial must be mostly copies of a few lines. Batch-style
# output (distinct INSERT rows, similar table rows) shares long prefixes and trips the window
# scan, but every line is distinct; a loop re-emits the same line(s).
_RUNAWAY_DISTINCT_LINE_RATIO = 0.5

# The finish_reason="stop" path discards a COMPLETED answer, so it only aborts at runaway scale:
# real stop-path loops (#100716) run 80k-350k chars, while asked-for repeats ("say X 50 times",
# identical table rows, templated YAML) stay in the low KB and must be delivered.
STOP_PATH_MIN_CHARS = 16_000

# A live stream is judged on at most this much of its latest text, so one check stays bounded
# however long the reply grows.
_STREAM_TAIL_CHARS = 4 * STOP_PATH_MIN_CHARS


def is_repetition_dominated(text: str) -> bool:
    """True when a contiguous run of at least five exact repetitions covers at least half
    of ``text`` — the signature of a model repetition loop (issue #86581). Coverage is measured
    with the true period, so long multi-line loop units count fully. Fail-open for short input.
    """
    if not isinstance(text, str):
        return False
    n = len(text)
    if n < MIN_FRAGMENT_LENGTH:
        return False

    # Fast path: one normalized line duplicated enough to cover half the fragment (the common echo shape).
    if _line_repetition_dominated(text, n):
        return True

    # Window-count scan (#86581) catches loops whose repeats differ by a counter or noise token;
    # the periodic scan catches long exact units whose 60-char windows each recur too rarely.
    return _window_count_dominated(text, n) or _periodic_run_dominated(text, n)


def _window_count_dominated(text: str, n: int) -> bool:
    """True when one 60-char window recurs often enough to cover half of ``text``."""
    return _dominant_window(text, n) is not None


def _dominant_window(text: str, n: int) -> str | None:
    """Return the first 60-char window recurring often enough to cover half of ``text``, if any."""
    window = _REPEAT_WINDOW
    needed = max(_MIN_REPEAT_COUNT, math.ceil(n * _DOMINANCE_RATIO / window))
    counts: dict[str, int] = {}
    for i in range(n - window + 1):
        key = text[i : i + window]
        c = counts.get(key, 0) + 1
        if c >= needed:
            return key
        counts[key] = c
    return None


def _segments_between_window(text: str, window: str) -> list[str]:
    """Slice ``text`` between consecutive non-overlapping occurrences of ``window``."""
    step = len(window)
    starts: list[int] = []
    pos = text.find(window)
    while pos >= 0:
        starts.append(pos)
        pos = text.find(window, pos + step)
    return [text[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]


def _periodic_run_dominated(text: str, n: int) -> bool:
    """Detect a dominant exact periodic run from evenly spaced anchors.

    Matching a 60-character anchor at a later position supplies a candidate
    period. Expanding the equality ``text[i] == text[i + period]`` in both
    directions recovers the full run, so coverage is measured using the true
    repeating unit rather than crediting every occurrence with only 60 chars.
    """
    window = _REPEAT_WINDOW
    max_start = n - window
    if max_start < 1:
        return False

    sample_step = max(
        1,
        (max_start + _MAX_ANCHOR_SAMPLES - 2) // (_MAX_ANCHOR_SAMPLES - 1),
    )
    sample_starts = list(range(0, max_start + 1, sample_step))
    if sample_starts[-1] != max_start:
        sample_starts.append(max_start)

    # Runs already expanded and rejected, as (left, right, period). A later anchor inside one of
    # them whose period is a multiple of that run's period would re-walk the same run.
    rejected: list[tuple[int, int, int]] = []
    for start in sample_starts:
        anchor = text[start : start + window]
        search_from = start + 1
        for _ in range(_MAX_ANCHOR_MATCHES):
            match = text.find(anchor, search_from)
            if match < 0:
                break
            period = match - start
            search_from = match + 1
            if any(lo <= start < hi and period % p == 0 for lo, hi, p in rejected):
                continue
            left, right = _expand_run(text, n, start, period, window)
            if right - left >= _MIN_REPEAT_COUNT * period and right - left >= n * _DOMINANCE_RATIO:
                return True
            rejected.append((left, right, period))
    return False


def _expand_run(text: str, n: int, start: int, period: int, matched: int) -> tuple[int, int]:
    """Expand one known equal window to the ``[left, right)`` bounds of its exact periodic run."""
    left = start
    while left > 0 and text[left - 1] == text[left - 1 + period]:
        left -= 1

    right = start + matched
    while right + period < n and text[right] == text[right + period]:
        right += 1
    return left, right + period


def is_runaway_repetition(text: str) -> bool:
    """Stricter than :func:`is_repetition_dominated`: also require the runaway shape.

    An interrupt checkpoint DROPS the partial when this fires, so a legitimately repetitive but
    correct reply (distinct batch rows) must not qualify: repeated windows have to dominate AND,
    when the text has line structure, at most half of its non-empty lines may be distinct. For
    single-line or few-line outputs sharing a long prefix (such as compact JSON arrays), distinct
    slices between occurrences of the dominant window likewise clear the check.
    """
    if not isinstance(text, str):
        return False
    n = len(text)
    if n < MIN_FRAGMENT_LENGTH:
        return False

    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) >= _MIN_REPEAT_COUNT:
        return len(set(lines)) <= len(lines) * _RUNAWAY_DISTINCT_LINE_RATIO and is_repetition_dominated(text)

    if _line_repetition_dominated(text, n) or _periodic_run_dominated(text, n):
        return True

    window = _dominant_window(text, n)
    if window is None:
        return False
    segments = _segments_between_window(text, window)
    if len(segments) < _MIN_REPEAT_COUNT:
        return True
    return len(set(segments)) <= len(segments) * _RUNAWAY_DISTINCT_LINE_RATIO


def _line_repetition_dominated(text: str, n: int) -> bool:
    """True when a single normalized line covers half the fragment via repeats."""
    counts = Counter(norm for norm in (line.strip() for line in text.splitlines()) if norm)
    return any(c >= _MIN_REPEAT_COUNT and c * len(line) >= n * _DOMINANCE_RATIO for line, c in counts.items())


class RunawayStreamWatch:
    """The stop-path criterion applied WHILE one channel (visible text or reasoning) streams.

    A stream that keeps producing never reaches a completion check, and endpoints without an
    output cap (#127234) keep a looping model going for as long as the turn lives. The first
    check runs at ``STOP_PATH_MIN_CHARS`` (asked-for repeats stay below it, as on the stop path)
    and the gap doubles until it reaches one tail window, then stays there. A fixed stride keeps a
    loop that starts late in a long reply from streaming as long as the reply already was before
    a check sees it; each check reads only the tail, so the total work stays linear in the output.
    Each check also trims the held text to the tail, and checks are at most one tail window apart,
    so the watch never holds more than two tail windows plus the latest delta.
    """

    __slots__ = ("_chars", "_next_check", "_parts")

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._chars = 0
        self._next_check = STOP_PATH_MIN_CHARS

    def feed(self, text: str) -> bool:
        """Add one delta; True once the channel has become a runaway loop."""
        if not text:
            return False
        self._parts.append(text)
        self._chars += len(text)
        if self._chars < self._next_check:
            return False
        self._next_check = self._chars + min(self._chars, _STREAM_TAIL_CHARS)
        tail = "".join(self._parts)[-_STREAM_TAIL_CHARS:]
        self._parts = [tail]
        return is_runaway_repetition(tail)


# Tool-call argument JSON escapes newlines inside strings, so a legitimate call never streams a
# 4 KiB run of raw whitespace between tokens. A runaway one (seen on ~1% of OpenAI Responses requests)
# streams it at ~100 chars/s forever: every delta is non-empty, so stall watchdogs count it as progress.
TOOL_ARGS_WHITESPACE_LIMIT = 4096


class DegenerateToolArgumentsError(_StreamTransportError):
    """The stream is unusable: a tool call's arguments turned into an endless whitespace run.
    A transport error, so each wire's stream retry reopens the request; the partial call never runs."""


class ToolArgsWhitespaceWatch:
    """Length of the raw-whitespace run ending a tool call's streamed arguments, one per call.

    Spaces inside a JSON string are content (a ``write_file`` line of 5,000 spaces is valid), so
    there a run counts only once it holds a raw newline, which JSON forbids inside strings.
    ``feed`` raises :class:`DegenerateToolArgumentsError` at ``TOOL_ARGS_WHITESPACE_LIMIT``."""

    __slots__ = ("_escaped", "_in_string", "_raw_newline", "_run")

    def __init__(self) -> None:
        self._in_string = self._escaped = self._raw_newline = False
        self._run = 0

    def feed(self, delta: str) -> None:
        for ch in delta:
            if ch in " \t\r\n":
                self._escaped = False
                self._run += 1
                self._raw_newline = self._raw_newline or ch in "\r\n"
                if self._run >= TOOL_ARGS_WHITESPACE_LIMIT and (self._raw_newline or not self._in_string):
                    raise DegenerateToolArgumentsError(
                        f"tool-call arguments degenerated into {self._run} consecutive whitespace characters")
                continue
            self._run, self._raw_newline = 0, False
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            elif ch == '"':
                self._in_string = True
