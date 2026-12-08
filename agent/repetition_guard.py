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
from itertools import pairwise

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

# A third loop shape has no exact period at all: the model cycles a handful of SHORT lines in a
# varying order ("OK.", "Go.", "Emit.", "Write.", "Produce."). Each window's bytes differ, so the
# window and periodic scans never see it, and no single line covers half the chars, so the line
# fast path misses it — while the reply is pure filler (a real 32k-char delivery had 2,966 lines
# drawn from 187 distinct values, 6.3%). It is judged by vocabulary instead of periodicity: many
# short lines drawn from a few values, in changing order.
_SHORT_LINE_MAX_CHARS = 24
_SHORT_LINE_VOCAB = 8
_SHORT_LINE_MIN_LINES = 200
# Each value of the cycle has to recur: a table whose rows merely share a short shape does not.
_SHORT_LINE_MIN_REPEATS = 10
# A cycle alternates several values; one recurring short value is the line fast path's job (and
# structured data repeats a constant field without looping).
_SHORT_LINE_MIN_VALUES = 3
# Share of the fragment's word lines that may be distinct: a loop's vocabulary is closed, while
# the distinct rows of a table, a CSV or a code block keep producing new lines.
_SHORT_LINE_DISTINCT_RATIO = 0.1
# Consecutive covered lines that differ from each other, as a share of covered lines: identical
# short rows (asked-for repeats, deduplicated tables) never change and must be delivered.
_SHORT_LINE_MIN_CHANGES = 0.5

# A live stream is judged on at most this much of its latest text, so one check stays bounded
# however long the reply grows.
_STREAM_TAIL_CHARS = 4 * STOP_PATH_MIN_CHARS


def is_repetition_dominated(text: str) -> bool:
    """True when a contiguous run of at least five exact repetitions covers at least half
    of ``text`` — the signature of a model repetition loop (issue #86581). Coverage is measured
    with the true period, so long multi-line loop units count fully. A reply cycling a few short
    lines in a changing order (no exact period) is caught by vocabulary instead. Fail-open for
    short input.
    """
    if not isinstance(text, str):
        return False
    n = len(text)
    if n < MIN_FRAGMENT_LENGTH:
        return False

    # Fast path: one normalized line duplicated enough to cover half the fragment (the common echo shape).
    if _line_repetition_dominated(text, n):
        return True

    if _short_line_cycle_dominated(text):
        return True

    # Window-count scan (#86581) catches loops whose repeats differ by a counter or noise token;
    # the periodic scan catches long exact units whose 60-char windows each recur too rarely.
    return _window_count_dominated(text, n) or _periodic_run_dominated(text, n)


def _short_line_cycle_dominated(text: str) -> bool:
    """True when the fragment's lines are mostly a few short values cycling in a changing order.

    The periodicity scans below cannot see this shape: a cycle whose lines come back in a
    different order has no repeating window, and its lines are too short to cover half the
    fragment on their own. What it does have is a tiny vocabulary — at most
    ``_SHORT_LINE_VOCAB`` values under ``_SHORT_LINE_MAX_CHARS``, each recurring at least
    ``_SHORT_LINE_MIN_REPEATS`` times, holding half the fragment's lines. Requiring the
    order to keep changing separates it from delivered repetition the user asked for: identical
    rows and tables repeat one value without ever alternating.

    Only lines carrying words count, and the fragment's own vocabulary has to be tiny: a long
    reply with 300 short lines at the end still has thousands of distinct lines around them, so
    its distinct-line share stays far above the loop's. Share is measured in lines, not
    characters: a loop's lines are short by construction, so a long preamble outweighs them by
    character while the loop still holds nearly every line.
    """
    raw = [line.strip() for line in text.splitlines()]
    raw = [line for line in raw if line]
    if len(raw) < _SHORT_LINE_MIN_LINES:
        return False
    lines = [line for line in raw if sum(ch.isalpha() for ch in line) >= 2]
    if len(lines) < _SHORT_LINE_MIN_LINES:
        return False
    if len(set(lines)) > len(lines) * _SHORT_LINE_DISTINCT_RATIO:
        return False
    counts = Counter(lines)
    cycle = {
        line for line, count in counts.most_common(_SHORT_LINE_VOCAB)
        if count >= _SHORT_LINE_MIN_REPEATS
    }
    if len(cycle) < _SHORT_LINE_MIN_VALUES:
        return False
    if max(len(line) for line in cycle) > _SHORT_LINE_MAX_CHARS:
        return False
    covered = [line for line in lines if line in cycle]
    if len(covered) < len(lines) * _DOMINANCE_RATIO:
        return False
    changes = sum(1 for prev, cur in pairwise(covered) if prev != cur)
    return changes >= (len(covered) - 1) * _SHORT_LINE_MIN_CHANGES


def _window_count_dominated(text: str, n: int) -> bool:
    """True when one 60-char window recurs often enough to cover half of ``text``."""
    window = _REPEAT_WINDOW
    needed = max(_MIN_REPEAT_COUNT, math.ceil(n * _DOMINANCE_RATIO / window))
    counts: dict[str, int] = {}
    for i in range(n - window + 1):
        key = text[i : i + window]
        c = counts.get(key, 0) + 1
        if c >= needed:
            return True
        counts[key] = c
    return False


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
    when the text has line structure, at most half of its non-empty lines may be distinct.
    """
    if not is_repetition_dominated(text):
        return False
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < _MIN_REPEAT_COUNT:
        return True  # no line structure to judge by: a dominated single-line loop
    return len(set(lines)) <= len(lines) * _RUNAWAY_DISTINCT_LINE_RATIO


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
