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
    before_tokens: int | None
    after_tokens: int | None
    compression_count: int | None
    is_error: bool

    def __post_init__(self) -> None:
        if self.kind not in OUTCOME_KINDS:
            raise ValueError(f"unknown compaction outcome kind: {self.kind!r}")
        if self.is_error is not (self.kind in ERROR_OUTCOME_KINDS):
            raise ValueError(f"is_error must be {self.kind in ERROR_OUTCOME_KINDS} for outcome {self.kind!r}")

    @classmethod
    def of(
        cls, kind: OutcomeKind, *, reason: str = "", before_tokens: int | None = None,
        after_tokens: int | None = None, compression_count: int | None = None,
    ) -> CompactionOutcome:
        """An outcome whose ``is_error`` follows from ``kind``; an unmeasured count stays ``None``."""
        return cls(kind, reason, before_tokens, after_tokens, compression_count, kind in ERROR_OUTCOME_KINDS)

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

        Not a gateway message: ``status.update`` on the wire is exactly ``{kind, text}`` (the contract
        forbids extra keys and the TUI drops an update without text). Send ``status_update`` instead."""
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
        shows. ``text`` must be nonempty, since viewers ignore an update without text."""
        if not text.strip():
            raise ValueError("a status.update needs nonempty text")
        return {"kind": self.status_kind, "text": text}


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
