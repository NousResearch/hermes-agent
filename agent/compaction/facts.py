"""Frozen, typed compaction facts for every downstream surface (CLI, TUI, Desktop, gateway).

A surface formats one of these values instead of reading keys off a raw dict or matching words in an error
string. ``CompactionOutcome`` is what one attempt left behind, ``CompactionEvent`` one lifecycle edge and
``ContextSnapshot`` the occupancy a meter shows. Each refuses a contradictory value at construction, and an
unmeasured count stays ``None``, never ``0``. Notice text is formatted from the live fields by
``agent.compaction.ui.display.compaction_outcome_notice``, never stored.

Standard library only, so a process that outlived ``hermes update`` can load it beside older modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, get_args

OutcomeKind = Literal["committed", "deferred", "skipped", "failed_transient", "failed_fatal"]
EventKind = Literal["compacting", "compacted", "deferred", "skipped", "failed"]
StatusKind = Literal["compacting", "compacted"]
ContextSource = Literal["provider_usage", "local_estimate", "provider_usage_plus_estimate"]

# The outcome kind -> the terminal event kind that reports it; only the ``failed`` ones are errors.
_OUTCOME_EVENT: dict[str, EventKind] = {
    "committed": "compacted", "deferred": "deferred", "skipped": "skipped",
    "failed_transient": "failed", "failed_fatal": "failed",
}
OUTCOME_KINDS: frozenset[str] = frozenset(get_args(OutcomeKind))
ERROR_OUTCOME_KINDS: frozenset[str] = frozenset({"failed_transient", "failed_fatal"})
EVENT_KINDS: frozenset[str] = frozenset(get_args(EventKind))
CONTEXT_SOURCES: frozenset[str] = frozenset(get_args(ContextSource))


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """What one compaction attempt left in the conversation: a deferral, a skip or a commit is never an error.

    ``fallback_used``: a static fallback replaced a failed summary, removing ``dropped_count`` rows.
    ``aborted``: the compressor chose not to commit its candidate. ``refused_would_grow``: the summary was
    larger than what it replaced. ``aux_fallback_*``: the configured summariser failed and the main model
    summarised instead. ``failure_text`` is the summary error as recorded; surfaces redact it."""

    kind: OutcomeKind
    reason: str
    before_tokens: int | None
    after_tokens: int | None
    compression_count: int | None
    is_error: bool
    fallback_used: bool = False
    dropped_count: int | None = None
    aborted: bool = False
    refused_would_grow: bool = False
    aux_fallback_model: str | None = None
    aux_fallback_error: str | None = None
    failure_text: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in OUTCOME_KINDS:
            raise ValueError(f"unknown compaction outcome kind: {self.kind!r}")
        if self.is_error is not (self.kind in ERROR_OUTCOME_KINDS):
            raise ValueError(f"is_error must be {self.kind in ERROR_OUTCOME_KINDS} for outcome {self.kind!r}")
        if self.kind == "committed" and (self.aborted or self.refused_would_grow):
            raise ValueError("a committed outcome cannot be aborted or refused")

    @classmethod
    def of(
        cls, kind: OutcomeKind, *, reason: str = "", before_tokens: int | None = None,
        after_tokens: int | None = None, compression_count: int | None = None, fallback_used: bool = False,
        dropped_count: int | None = None, aborted: bool = False, refused_would_grow: bool = False,
        aux_fallback_model: str | None = None, aux_fallback_error: str | None = None,
        failure_text: str | None = None,
    ) -> CompactionOutcome:
        """An outcome whose ``is_error`` follows from ``kind``."""
        return cls(kind, reason, before_tokens, after_tokens, compression_count, kind in ERROR_OUTCOME_KINDS,
                   fallback_used, dropped_count, aborted, refused_would_grow, aux_fallback_model or None,
                   aux_fallback_error or None, failure_text or None)

    @property
    def event_kind(self) -> EventKind:
        """The terminal ``CompactionEvent`` kind that reports this outcome."""
        return _OUTCOME_EVENT[self.kind]


@dataclass(frozen=True, slots=True)
class CompactionEvent:
    """One compaction lifecycle edge: ``compacting`` while it runs, then exactly one terminal kind."""

    kind: EventKind
    mode: str
    reason: str
    before_tokens: int | None
    after_tokens: int | None
    timestamp: float

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"unknown compaction event kind: {self.kind!r}")

    @property
    def status_kind(self) -> StatusKind:
        """Every terminal kind closes as ``compacted``, the edge the TUI and Desktop clear their compacting
        state on, whether or not anything was committed."""
        return "compacting" if self.kind == "compacting" else "compacted"

    def to_fact(self) -> dict[str, Any]:
        """The precise event as a JSON-safe dict for in-process consumers. Not a gateway message (the
        ``status.update`` contract forbids these keys): send ``status_update``."""
        fact = asdict(self)
        return {"event": fact.pop("kind"), **fact}

    @classmethod
    def from_fact(cls, fact: dict[str, Any]) -> CompactionEvent:
        """The inverse of ``to_fact``."""
        return cls(fact["event"], fact["mode"], fact["reason"], fact["before_tokens"], fact["after_tokens"],
                   fact["timestamp"])

    def status_update(self, text: str) -> dict[str, str]:
        """The gateway ``status.update`` payload: a closing edge also carries its ``outcome`` (this event's
        kind), so a viewer can style a failure as one. Viewers ignore an update without text."""
        if not text.strip():
            raise ValueError("a status.update needs nonempty text")
        update: dict[str, str] = {"kind": self.status_kind, "text": text}
        return update if self.kind == "compacting" else {**update, "outcome": self.kind}


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Context-window occupancy at one reading: the one value every meter formats.

    ``usage_ratio`` is ``prompt_tokens / context_window`` (``0.0`` without a window), not clamped.
    ``prompt_tokens`` is ``0`` while ``awaiting_real_usage``: the last provider reading priced the prompt from
    before a compaction. ``threshold_percent`` is the engine's effective trigger ratio and
    ``last_savings_pct`` the share the last compaction saved (``None`` before the first one)."""

    prompt_tokens: int
    context_window: int
    threshold_tokens: int
    usage_ratio: float
    compression_count: int
    strategy: str
    source: str = "provider_usage"
    awaiting_real_usage: bool = False
    threshold_percent: float = 0.0
    last_savings_pct: float | None = None

    def __post_init__(self) -> None:
        if self.source not in CONTEXT_SOURCES:
            raise ValueError(f"unknown context source: {self.source!r}")
        if self.awaiting_real_usage and self.prompt_tokens:
            raise ValueError("a snapshot awaiting real usage carries no prompt tokens")

    @property
    def has_reading(self) -> bool:
        """A current occupancy figure against a known window."""
        return self.prompt_tokens > 0 and self.context_window > 0

    @property
    def used_tokens(self) -> int:
        """The occupancy a meter draws: a single prompt never exceeds the window, so excess is drift."""
        used = max(0, self.prompt_tokens)
        return min(used, self.context_window) if self.context_window > 0 else used

    @property
    def percent(self) -> int:
        """Occupancy as a whole percent of the window, ``0..100`` (``0`` without a window)."""
        return round(self.used_tokens / self.context_window * 100) if self.context_window > 0 else 0

    @property
    def estimated(self) -> bool:
        return self.source != "provider_usage"

    @property
    def headroom_tokens(self) -> int:
        """Tokens left before the trigger fires (``0`` at or past it, or without a trigger)."""
        return max(0, self.threshold_tokens - self.used_tokens)

    def usage_fields(self) -> dict[str, Any]:
        """The ``context_*`` keys usage payloads carry; empty without a reading (never a stale figure)."""
        if not self.has_reading:
            return {}
        return {"context_used": self.used_tokens, "context_max": self.context_window,
                "context_percent": self.percent, "context_source": self.source,
                "context_estimated": self.estimated}


__all__ = (
    "CONTEXT_SOURCES", "ERROR_OUTCOME_KINDS", "EVENT_KINDS", "OUTCOME_KINDS", "CompactionEvent", "CompactionOutcome",
    "ContextSnapshot", "ContextSource", "EventKind", "OutcomeKind", "StatusKind",
)
