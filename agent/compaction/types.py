"""Closed result types for one compaction pass: each union lists every answer its question can have.

A variant carries the evidence its answer needs, so a caller cannot read a holder from a lock that was free or
treat an unreadable store as a free lock. Consumers ``match`` on the variant and end with ``assert_never``: ty
then reports every consumer that misses a variant, including one added later. Each value also has a ``kind``
tag for logs and wire payloads.

Nothing here parses transcripts or config, reads a clock or does I/O. The older vocabularies keep their owners
until their consumers move over: ``guard.Trigger`` names triggers in telemetry, and ``facts.CompactionOutcome``
and ``session.CompactionOutcome`` (same name, other types) report outcomes to surfaces and session callers.

Standard library only, so a process that outlived ``hermes update`` can load it beside older modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypeAlias, assert_never

CompactionTrigger: TypeAlias = Literal["preflight", "post_tool", "overflow_413", "manual", "idle"]


def _require_count(name: str, value: int, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


@dataclass(frozen=True, slots=True)
class LocalSummaryMode:
    """Hermes calls a summary model and splices the result in."""

    kind: Literal["local_summary"] = field(default="local_summary", init=False)


@dataclass(frozen=True, slots=True)
class NativeServerMode:
    """The provider compacts on its side."""

    kind: Literal["native_server"] = field(default="native_server", init=False)


@dataclass(frozen=True, slots=True)
class PreparedAheadMode:
    """A summary prepared in the background is adopted; it covers the first ``covered_rows`` rows."""

    covered_rows: int
    kind: Literal["prepared_ahead"] = field(default="prepared_ahead", init=False)

    def __post_init__(self) -> None:
        _require_count("covered_rows", self.covered_rows, minimum=1)


CompactionMode: TypeAlias = LocalSummaryMode | NativeServerMode | PreparedAheadMode


@dataclass(frozen=True, slots=True)
class Proceed:
    """Send the request as it is."""

    kind: Literal["proceed"] = field(default="proceed", init=False)


@dataclass(frozen=True, slots=True)
class CompactNow:
    """Compact first, then ask again."""

    trigger: CompactionTrigger
    mode: CompactionMode
    kind: Literal["compact_now"] = field(default="compact_now", init=False)


@dataclass(frozen=True, slots=True)
class WaitInFlight:
    """``holder`` is already compacting this session: wait for it. Never evidence that the history cannot shrink."""

    holder: str
    kind: Literal["wait_in_flight"] = field(default="wait_in_flight", init=False)


@dataclass(frozen=True, slots=True)
class Refuse:
    """Do not send. ``exhausted`` is True only when the request is proven unable to shrink; False is a temporary hold."""

    reason: str
    exhausted: bool
    kind: Literal["refuse"] = field(default="refuse", init=False)


AdmissionVerdict: TypeAlias = Proceed | CompactNow | WaitInFlight | Refuse


@dataclass(frozen=True, slots=True)
class Committed:
    """The compacted history is stored. A size nobody measured is None, never 0."""

    before_tokens: int | None
    after_tokens: int | None
    kind: Literal["committed"] = field(default="committed", init=False)


@dataclass(frozen=True, slots=True)
class Deferred:
    """Nothing changed and the pass is still owed."""

    reason: str
    kind: Literal["deferred"] = field(default="deferred", init=False)


@dataclass(frozen=True, slots=True)
class SkippedNoOp:
    """Nothing changed because there was nothing worth compacting."""

    reason: str
    kind: Literal["skipped_no_op"] = field(default="skipped_no_op", init=False)


@dataclass(frozen=True, slots=True)
class Failed:
    """The pass failed. ``transient`` says whether a later attempt may succeed."""

    reason: str
    transient: bool
    kind: Literal["failed"] = field(default="failed", init=False)


CompactionOutcome: TypeAlias = Committed | Deferred | SkippedNoOp | Failed


@dataclass(frozen=True, slots=True)
class Acquired:
    """This caller holds the lock as ``holder`` until ``expires_at`` (wall clock, the one lock rows expire by)."""

    holder: str
    expires_at: float
    kind: Literal["acquired"] = field(default="acquired", init=False)


@dataclass(frozen=True, slots=True)
class HeldByOther:
    """Another attempt holds the lock; ``holder`` is None when its name could not be read."""

    holder: str | None
    kind: Literal["held_by_other"] = field(default="held_by_other", init=False)


@dataclass(frozen=True, slots=True)
class StoreUnavailable:
    """The lock could not be read or claimed. Says nothing about whether another holder exists."""

    error: str
    kind: Literal["store_unavailable"] = field(default="store_unavailable", init=False)


LockResult: TypeAlias = Acquired | HeldByOther | StoreUnavailable


@dataclass(frozen=True, slots=True)
class CommitApplied:
    """The store holds the compacted history, now ``active_rows`` rows long."""

    active_rows: int
    kind: Literal["commit_applied"] = field(default="commit_applied", init=False)


@dataclass(frozen=True, slots=True)
class CommitStaleLease:
    """The lease was lost before the write, so nothing was written. ``current_holder`` is None when nobody holds it."""

    current_holder: str | None
    kind: Literal["commit_stale_lease"] = field(default="commit_stale_lease", init=False)


@dataclass(frozen=True, slots=True)
class CommitStoreError:
    """The write raised. Unless ``rolled_back`` is True it may have landed: re-read the store before retrying."""

    error: str
    rolled_back: bool
    kind: Literal["commit_store_error"] = field(default="commit_store_error", init=False)


CommitResult: TypeAlias = CommitApplied | CommitStaleLease | CommitStoreError


@dataclass(frozen=True, slots=True)
class UserRow:
    """A user-role row. ``scaffolding`` marks one the runtime wrote, which is never the person's request."""

    text: str
    scaffolding: bool
    kind: Literal["user"] = field(default="user", init=False)


@dataclass(frozen=True, slots=True)
class AssistantRow:
    """An assistant row that calls no tool."""

    text: str
    kind: Literal["assistant"] = field(default="assistant", init=False)


@dataclass(frozen=True, slots=True)
class ToolCallRow:
    """An assistant row that calls one or more tools, with any text it carried."""

    call_ids: tuple[str, ...]
    text: str
    kind: Literal["tool_call"] = field(default="tool_call", init=False)

    def __post_init__(self) -> None:
        _require_count("len(call_ids)", len(self.call_ids), minimum=1)


@dataclass(frozen=True, slots=True)
class ToolResultRow:
    """The answer to one call."""

    call_id: str
    text: str
    kind: Literal["tool_result"] = field(default="tool_result", init=False)


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """A compaction summary, whichever role carries it."""

    text: str
    kind: Literal["summary"] = field(default="summary", init=False)


TranscriptRow: TypeAlias = UserRow | AssistantRow | ToolCallRow | ToolResultRow | SummaryRow


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """A known context window, the output reserved from it, and the input size that triggers compaction.

    An unknown window is no budget at all (None at the caller), never a zero one."""

    context_window: int
    output_reserve: int
    threshold_tokens: int

    def __post_init__(self) -> None:
        _require_count("context_window", self.context_window, minimum=1)
        _require_count("output_reserve", self.output_reserve)
        _require_count("threshold_tokens", self.threshold_tokens, minimum=1)
        if self.threshold_tokens > self.input_window:
            raise ValueError(f"threshold_tokens {self.threshold_tokens} exceeds the input window {self.input_window}")

    @property
    def input_window(self) -> int:
        return self.context_window - self.output_reserve

    def fits(self, input_tokens: int) -> bool:
        return input_tokens <= self.input_window

    def over_threshold(self, input_tokens: int) -> bool:
        return input_tokens >= self.threshold_tokens


def may_send(verdict: AdmissionVerdict) -> bool:
    """Whether the request goes out now, as it is."""
    match verdict:
        case Proceed():
            return True
        case CompactNow() | WaitInFlight() | Refuse():
            return False
        case _:
            assert_never(verdict)


def held_lease(result: LockResult) -> Acquired | None:
    """The lease to write under, or None when this caller must not write."""
    match result:
        case Acquired():
            return result
        case HeldByOther() | StoreUnavailable():
            return None
        case _:
            assert_never(result)


def store_may_have_changed(result: CommitResult) -> bool:
    """Whether the caller's in-memory history may no longer match the store."""
    match result:
        case CommitApplied():
            return True
        case CommitStaleLease():
            return False
        case CommitStoreError():
            return not result.rolled_back
        case _:
            assert_never(result)
