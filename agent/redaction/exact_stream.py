"""Exact-value scrub of text that is about to be cut: a one-shot pass and a chunked stream.

The exact-value registries (``agent.redact_vault_values``, ``agent.redact_secret_sources``) match a
whole value. A consumer that keeps only a head and tail of some output (``truncate_head_tail``, the
terminal tool's ``tool_output.max_bytes`` capture window) would cut a value in two before the
result-time scrub runs, and a fragment no longer matches anything. So the cut sites scrub first:
``redact_exact_values`` for a string in hand, ``ExactValueStreamScrubber`` for a stream retained
chunk by chunk. The stream form sees a value split across two chunks whole, by holding back the
stream's end while it could still be the start of a value, until the next chunk (or ``flush``)
arrives. Only that partial prefix is held, so a live reader (a background process poll) lags by
nothing unless a value is mid-print.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from agent import redact_secret_sources as _sources
from agent import redact_vault_values as _vault


# Candidate ends of a stream checked by ``str.find`` on a value's first chars before a full compare.
_PREFIX_PROBE_CHARS = 16
# Failed full compares on one value before the scan switches to a single KMP pass.
_MAX_PROBE_MISSES = 32
# A process that booted before ``hermes update`` (a kanban worker mid-turn) keeps the registry
# modules it loaded then, and first reads this file from the pulled tree on its next tool call, via
# the lazily imported tool executor. Registries that predate the value readers yield no values here:
# that process cuts output unscrubbed, as its own release did, instead of failing the import.
_READERS = hasattr(_vault, "vault_values") and hasattr(_sources, "secret_source_values")


def _scope() -> tuple[str, str]:
    """The current profile's (vault scope, home key)."""
    from hermes_constants import hermes_home_key

    return (_vault.vault_scope() if _READERS else ""), hermes_home_key()


def _values(vault_home: str, home: str, project: tuple[str, ...] = ()) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The (vault, secret-source) values registered for the profile, each longest first."""
    if not _READERS:
        return (), ()
    sources = tuple(_sources.secret_source_values(home))
    return tuple(_vault.vault_values(vault_home)), _sources.merge_project_values(sources, project) if project else sources


def _project_values(home: str) -> tuple[str, ...]:
    reader = getattr(_sources, "active_project_values", None)
    return reader(home) if reader is not None else ()


def _registered(vault_home: str, home: str) -> list[tuple[str, str]]:
    """Every value registered for the profile with its placeholder, longest first across both
    registries, so a value never shadows a longer one it is a prefix or substring of."""
    return _pairs(*_values(vault_home, home, _project_values(home)))


def _pairs(vault: Sequence[str], sources: Sequence[str]) -> list[tuple[str, str]]:
    pairs = [(value, _vault.REDACTED_VAULT_VALUE) for value in vault]
    pairs += [(value, _sources.REDACTED_SECRET_SOURCE_VALUE) for value in sources]
    if not (vault and sources):  # each registry is already longest first
        return pairs
    return sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)


def _mask(text: str, pairs: list[tuple[str, str]], left: str = "", right: str = "") -> str:
    for value, placeholder in pairs:
        if value in text:
            text = _sources.replace_exact(text, value, placeholder, left, right)
    return text


def _scrub(text: str, vault_home: str, home: str) -> str:
    """*text* with every value registered for the profile masked."""
    return _mask(text, _registered(vault_home, home))


def _release_point(text: str, held_candidates: list[str], present: list[tuple[str, str]]) -> int:
    """Where raw *text* can be cut so no later text can complete or extend a value before the cut:
    before its longest end that is a proper prefix of one of *held_candidates* (held on the RAW text,
    so a value that is itself the start of a longer one is held whole), then back past any match of
    *present* (the values that can occur in *text*) straddling the cut."""
    held = 0
    short_ends: dict[str, int] = {}
    for value in held_candidates:
        held = max(held, _partial_prefix_len(text, value, held, short_ends))
    return _masked_span_start(text, present, len(text) - held)


def _masked_span_start(text: str, present: list[tuple[str, str]], cut: int) -> int:
    """Start of the span ``_mask`` would replace that straddles *cut*, else *cut*. ``str.replace``
    masks each value leftmost and non-overlapping, longest value first, a shorter one only outside
    the spans already masked, so those spans are disjoint and at most one straddles: the cut moves
    back once, by less than the longest value. Moving to every overlapping occurrence instead lets a
    self-overlapping value (``12341234`` in ``1234`` repeated) walk the cut to 0 and hold the whole
    stream. Spans are found from the text's start, which lies on a span boundary (the last cut)."""
    starts: list[int] = []  # masked spans of longer values, sorted and disjoint
    ends: list[int] = []
    for value, _placeholder in present:
        size, stop = len(value), cut + len(value) - 1  # a match starting at or past the cut cannot straddle it
        at = text.find(value, 0, stop)
        while at != -1:
            end = at + size
            index = bisect.bisect_left(starts, end)
            if index and ends[index - 1] > at:  # inside a longer value's span: not a match after its replace
                at = text.find(value, at + 1, stop)
                continue
            if at < cut < end:
                return at
            starts.insert(index, at)
            ends.insert(index, end)
            at = text.find(value, end, stop)
    return cut


def _partial_prefix_len(text: str, value: str, at_least: int, short_ends: dict[str, int]) -> int:
    """Length of the longest end of *text* that is a proper prefix of *value* (longer than
    *at_least*, else 0). Linear in ``len(value)``: candidates are found by ``str.find`` on the
    value's first chars, and a value whose start repeats in the text falls back to one KMP pass.
    *short_ends* memoizes the ends shorter than that probe, shared by values with the same start."""
    size = len(value)
    if min(size - 1, len(text)) <= at_least:
        return 0
    probe = value[:min(size - 1, _PREFIX_PROBE_CHARS)]
    misses = 0
    start = text.find(probe, max(0, len(text) - size + 1), len(text))
    while start != -1 and len(text) - start > at_least:
        if value.startswith(text[start:]):
            return len(text) - start
        misses += 1
        if misses > _MAX_PROBE_MISSES:
            found = _kmp_suffix_prefix(text[start + 1:], value)
            return found if found > at_least else 0
        start = text.find(probe, start + 1, len(text))
    if (short := short_ends.get(probe)) is None:
        short = short_ends[probe] = _kmp_suffix_prefix(text[max(0, len(text) - len(probe) + 1):], probe)
    return short if short > at_least else 0


def _kmp_suffix_prefix(tail: str, value: str) -> int:
    """Longest end of *tail* (shorter than *value*) that is a prefix of *value*."""
    failure = _failure_table(value)
    matched = 0
    for char in tail:
        while matched and value[matched] != char:
            matched = failure[matched - 1]
        if value[matched] == char:
            matched += 1
    return matched


def _failure_table(value: str) -> list[int]:
    failure = [0] * len(value)
    matched = 0
    for index in range(1, len(value)):
        while matched and value[index] != value[matched]:
            matched = failure[matched - 1]
        if value[index] == value[matched]:
            matched += 1
        failure[index] = matched
    return failure


def redact_exact_values(text: str) -> str:
    """Exact-substring scrub of every vault and secret-source value of the current profile."""
    if not isinstance(text, str) or not text:
        return text
    return _scrub(text, *_scope())


def _signature(value: str) -> tuple[str, str]:
    """Two chars a third and two thirds into *value*, alphanumeric when it has any: text missing
    either cannot contain *value*."""
    pool = [char for char in value if char.isalnum()] or list(value)
    return pool[len(pool) // 3], pool[2 * len(pool) // 3]


@dataclass(frozen=True)
class _Plan:
    """The per-value gates of one set of registered values."""
    registered: tuple[tuple[str, ...], tuple[str, ...]]
    signed: list[tuple[tuple[str, str], tuple[str, str]]]
    gate_chars: frozenset[str]
    by_first: dict[str, list[str]]  # longest first within each first char
    longest: int

    @classmethod
    def build(cls, registered: tuple[tuple[str, ...], tuple[str, ...]]) -> _Plan:
        pairs = _pairs(*registered)
        by_first: dict[str, list[str]] = {}
        for value, _placeholder in pairs:
            by_first.setdefault(value[0], []).append(value)
        signed = [(pair, _signature(pair[0])) for pair in pairs]
        return cls(registered, signed, frozenset(char for _pair, sig in signed for char in sig),
                   by_first, max((len(value) for value, _ in pairs), default=1))


class ExactValueStreamScrubber:
    """Feed chunks in order; every registered value of the profile it was built in leaves masked,
    even one that straddles two chunks. The scope is bound at construction because chunks are fed
    from a drain thread, where the ambient home is the launch profile's."""

    @property
    def has_project_values(self) -> bool:
        return bool(self._project)

    def __init__(self) -> None:
        self._vault_home, self._home = _scope()
        self._project = _project_values(self._home)
        self._carry = ""
        self._left = ""
        self._cached: _Plan | None = None

    def feed(self, text: str) -> str:
        """The scrubbed part of the stream so far that no later chunk can still complete a value in."""
        plan = self._plan()
        raw = self._carry + text
        # Two chars of each value, each looked up once by a memchr-speed scan, skip the substring
        # search (costly for a long value over repetitive output) for every value that cannot occur
        # in this text, and a value whose first char is not in the stream's end cannot be held.
        seen = {char for char in plan.gate_chars if char in raw}
        present = [pair for pair, (first, second) in plan.signed if first in seen and second in seen]
        tail = raw[-plan.longest:]
        held = [value for first, values in plan.by_first.items() if first in tail for value in values]
        cut = _release_point(raw, held, present)
        # A complete word at the end needs one more character to decide its right boundary.
        for value in held:
            if isinstance(value, _sources.FileWord) and raw.endswith(value) and cut > len(raw) - len(value):
                cut = _masked_span_start(raw, present, len(raw) - len(value))
        self._carry = raw[cut:]
        output = _mask(raw[:cut], present, self._left, self._carry[:1])
        if cut:
            self._left = raw[cut - 1]
        return output

    def _plan(self) -> _Plan:
        """The gates for the values registered now, rebuilt only when they change."""
        registered = _values(self._vault_home, self._home, self._project)
        if self._cached is None or self._cached.registered != registered:
            self._cached = _Plan.build(registered)
        return self._cached

    def flush(self) -> str:
        """Everything still held back, scrubbed: the stream has ended (or is rendered now)."""
        carry, self._carry = self._carry, ""
        left, self._left = self._left, ""
        return _mask(carry, _pairs(*_values(self._vault_home, self._home, self._project)), left) if carry else ""

    def held_back(self) -> str:
        """The partial value prefix still held back, without releasing it."""
        return self._carry
