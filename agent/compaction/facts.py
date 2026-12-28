"""Frozen, typed compaction facts for every downstream surface (CLI, TUI, Desktop, gateway).

A surface formats one of these values instead of reading keys off a raw ``dict[str, Any]`` or matching
words in an error string. Each fact states its own invariant at construction:

* ``CompactionOutcome``: what one attempt left behind. ``is_error`` is true only for the two
  ``failed_*`` kinds: a deferral, a skip or a commit is never an error, so no surface can frame one as
  a failure or a dropped reply.
* ``CompactionEvent``: one lifecycle edge (``compacting`` while it runs, then exactly one terminal
  kind). ``status_kind`` is the ``status.update`` kind viewers already key on.
* ``ContextSnapshot``: the context-window occupancy a meter shows.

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
# The outcome kind -> the terminal event kind that reports it.
_OUTCOME_EVENT: dict[str, EventKind] = {
    "committed": "compacted", "deferred": "deferred", "skipped": "skipped",
    "failed_transient": "failed", "failed_fatal": "failed",
}


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """What one compaction attempt left in the conversation."""

    kind: OutcomeKind
    reason: str
    before_tokens: int
    after_tokens: int
    compression_count: int
    is_error: bool
    display_notice: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in OUTCOME_KINDS:
            raise ValueError(f"unknown compaction outcome kind: {self.kind!r}")
        if self.is_error is not (self.kind in ERROR_OUTCOME_KINDS):
            raise ValueError(f"is_error must be {self.kind in ERROR_OUTCOME_KINDS} for outcome {self.kind!r}")

    @classmethod
    def of(
        cls, kind: OutcomeKind, *, reason: str = "", before_tokens: int = 0, after_tokens: int = 0,
        compression_count: int = 0, display_notice: str | None = None,
    ) -> CompactionOutcome:
        """An outcome whose ``is_error`` follows from ``kind``."""
        return cls(kind, reason, before_tokens, after_tokens, compression_count, kind in ERROR_OUTCOME_KINDS,
                   display_notice)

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

    def to_display_payload(self) -> dict[str, Any]:
        """The ``status.update`` payload fields: ``kind`` is the viewer's status kind and ``compaction``
        carries the precise event, so no viewer reads the outcome from the status text."""
        return {
            "kind": self.status_kind,
            "compaction": {
                "event": self.kind, "mode": self.mode, "reason": self.reason, "before_tokens": self.before_tokens,
                "after_tokens": self.after_tokens, "timestamp": self.timestamp,
            },
        }

    @classmethod
    def from_display_payload(cls, payload: dict[str, Any]) -> CompactionEvent:
        """The inverse of ``to_display_payload``; raises ``ValueError`` when the status kind and the event
        disagree."""
        fact = payload["compaction"]
        event = cls(fact["event"], fact["mode"], fact["reason"], fact["before_tokens"], fact["after_tokens"],
                    fact["timestamp"])
        if payload.get("kind") != event.status_kind:
            raise ValueError(f"status kind {payload.get('kind')!r} does not match compaction event {event.kind!r}")
        return event


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """Context-window occupancy at one reading. ``usage_ratio`` is ``prompt_tokens / context_window``
    (``0.0`` without a window) and is not clamped: an estimate can overshoot the window."""

    prompt_tokens: int
    context_window: int
    threshold_tokens: int
    usage_ratio: float
    compression_count: int
    strategy: str


__all__ = (
    "ERROR_OUTCOME_KINDS", "EVENT_KINDS", "OUTCOME_KINDS", "CompactionEvent", "CompactionOutcome", "ContextSnapshot",
    "EventKind", "OutcomeKind", "StatusKind",
)
