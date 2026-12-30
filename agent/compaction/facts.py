"""Frozen, typed compaction facts for every downstream surface (CLI, TUI, Desktop, gateway).

A surface formats one of these values instead of reading keys off a raw ``dict[str, Any]`` or matching
words in an error string. Each fact states its own invariant at construction:

* ``CompactionOutcome``: what one attempt left behind. ``is_error`` is true only for the two
  ``failed_*`` kinds: a deferral, a skip or a commit is never an error, so no surface can frame one as
  a failure or a dropped reply. A measurement the record does not carry stays ``None``, never ``0``.
  The notice text is not stored here: ``agent.compaction.ui.display.compaction_outcome_notice`` formats
  it from the live fields, so a ``dataclasses.replace`` copy can never carry a stale notice.
* ``CompactionEvent``: one lifecycle edge (``compacting`` while it runs, then exactly one terminal
  kind). ``status_kind`` is the ``status.update`` kind viewers already key on. ``to_fact``/``from_fact``
  are the internal precise-event dict; ``status_update`` is the gateway ``status.update`` wire payload.
* ``ContextSnapshot``: the context-window occupancy a meter shows. A snapshot awaiting the first real
  reading after a compaction carries no prompt tokens, so no meter can show the pre-compaction figure.

A brand-new module that imports only the standard library, so a process that outlived
``hermes update`` can load it next to older first-party modules without a version skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, get_args

OutcomeKind = Literal["committed", "deferred", "skipped", "failed_transient", "failed_fatal"]
EventKind = Literal["compacting", "compacted", "deferred", "skipped", "failed"]
StatusKind = Literal["compacting", "compacted"]

OUTCOME_KINDS: frozenset[str] = frozenset(get_args(OutcomeKind))
ERROR_OUTCOME_KINDS: frozenset[str] = frozenset({"failed_transient", "failed_fatal"})
EVENT_KINDS: frozenset[str] = frozenset(get_args(EventKind))
ContextSource = Literal["provider_usage", "local_estimate", "provider_usage_plus_estimate"]
CONTEXT_SOURCES: frozenset[str] = frozenset(get_args(ContextSource))
# The outcome kind -> the terminal event kind that reports it.
_OUTCOME_EVENT: dict[str, EventKind] = {
    "committed": "compacted", "deferred": "deferred", "skipped": "skipped",
    "failed_transient": "failed", "failed_fatal": "failed",
}


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """What one compaction attempt left in the conversation.

    Beyond the kind and token counts, the fields a ``/compress`` reply or a hygiene warning reports:
    ``fallback_used`` (a static fallback replaced a failed summary), ``dropped_count`` (rows that fallback
    removed; ``None`` when unmeasured), ``aborted`` (the compressor chose not to commit its candidate),
    ``refused_would_grow`` (the summary was larger than what it replaced), ``aux_fallback_model`` /
    ``aux_fallback_error`` (the configured summariser failed and the main model summarised instead) and
    ``failure_text`` (the summary error as recorded; surfaces redact it before showing it).
    """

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
        """An outcome whose ``is_error`` follows from ``kind``; an unmeasured count stays ``None``."""
        return cls(kind, reason, before_tokens, after_tokens, compression_count, kind in ERROR_OUTCOME_KINDS,
                   fallback_used, dropped_count, aborted, refused_would_grow, aux_fallback_model or None,
                   aux_fallback_error or None, failure_text or None)

    @property
    def event_kind(self) -> EventKind:
        """The terminal ``CompactionEvent`` kind that reports this outcome."""
        return _OUTCOME_EVENT[self.kind]


@dataclass(frozen=True, slots=True)
class CompactionEvent:
    """One compaction lifecycle edge, as a viewer receives it."""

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
        """``compacting`` while the attempt runs; every terminal kind closes it as ``compacted``, the edge
        the TUI and Desktop already clear their compacting state on, whether or not anything was committed."""
        return "compacting" if self.kind == "compacting" else "compacted"

    def to_fact(self) -> dict[str, Any]:
        """The precise event as a JSON-safe dict for in-process consumers and tests.

        Not a gateway message: ``status.update`` on the wire is ``{kind, text}`` plus, on a closing edge, its
        ``outcome`` (the contract forbids other keys and the TUI drops an update without text). Send
        ``status_update`` instead."""
        return {
            "event": self.kind, "mode": self.mode, "reason": self.reason, "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens, "timestamp": self.timestamp,
        }

    @classmethod
    def from_fact(cls, fact: dict[str, Any]) -> CompactionEvent:
        """The inverse of ``to_fact``."""
        return cls(fact["event"], fact["mode"], fact["reason"], fact["before_tokens"], fact["after_tokens"],
                   fact["timestamp"])

    def status_update(self, text: str) -> dict[str, str]:
        """The gateway ``status.update`` payload for this edge: the viewer's status kind plus the line it
        shows, and on a closing edge its ``outcome`` (this event's kind), so a viewer can style a failed attempt
        as a failure. ``text`` must be nonempty, since viewers ignore an update without text."""
        if not text.strip():
            raise ValueError("a status.update needs nonempty text")
        if self.kind == "compacting":
            return {"kind": self.status_kind, "text": text}
        return {"kind": self.status_kind, "text": text, "outcome": self.kind}


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Context-window occupancy at one reading: the one value every meter (``/status``, ``/usage``,
    ``/context``, the CLI status bar, TUI and gateway usage frames) formats.

    ``usage_ratio`` is ``prompt_tokens / context_window`` (``0.0`` without a window) and is not clamped:
    an estimate can overshoot the window. ``prompt_tokens`` is ``0`` while ``awaiting_real_usage``: the
    last provider reading priced the prompt from before a compaction, so no surface may show it as the
    current occupancy. ``source`` says where the figure came from (``provider_usage``, ``local_estimate``
    or ``provider_usage_plus_estimate``); ``threshold_percent`` is the engine's effective trigger ratio
    and ``last_savings_pct`` the share the last compaction saved (``None`` before the first one)."""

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
        """Occupancy as a whole percent of the window, clamped to ``0..100`` (``0`` without a window)."""
        if self.context_window <= 0:
            return 0
        return max(0, min(100, round(self.used_tokens / self.context_window * 100)))

    @property
    def estimated(self) -> bool:
        return self.source != "provider_usage"

    @property
    def headroom_tokens(self) -> int:
        """Tokens left before the trigger fires (``0`` at or past it, or without a trigger)."""
        return max(0, self.threshold_tokens - self.used_tokens) if self.threshold_tokens > 0 else 0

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
