"""How a Responses stream ended, parsed once at the boundary into one frozen fact.

``status`` and ``incomplete_details.reason`` of a Responses object (streamed, relayed or
non-streamed) used to be re-read and re-lowered at every decision site: the turn's
finish-reason derivation, the Codex incomplete continuation, the normalizer's content-filter
/ Persistent-deadline / failed checks and the stream's terminal-status warning.
:func:`classify_stream_ending` is now the only parser; consumers read :class:`StreamEnding`.

``CUT_ANSWER`` is the #178604 / #177437 ending: no terminal frame arrived while an announced
answer was still being written, and ``codex_runtime._settle_unended_answer`` marked the reply
as a partial-stream stub for the turn loop to continue. The caller passes that verdict in as
``partial_stub`` (the wire id stays the carrier), so this module needs nothing but the stdlib
and is safe to import from any side of a rolling update.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Optional

# ``incomplete_details.reason`` of a Persistent request whose cutoff passed before the model's next step.
REASONING_DEADLINE_EXCEEDED = "reasoning_deadline_exceeded"
# ``incomplete_details.reason`` values meaning the output budget ran out.
OUTPUT_CAP_REASONS = frozenset({"max_output_tokens", "length"})
CONTENT_FILTER_REASON = "content_filter"


class StreamEndKind(enum.Enum):
    """The canonical ways a Responses reply ends."""

    COMPLETE = "complete"  # ``completed``, missing or unrecognised status: no ending fault reported
    IN_PROGRESS = "in_progress"  # ``queued`` / ``in_progress``: the response had not settled
    LENGTH_CUT = "length_cut"  # ``incomplete``: ``max_output_tokens`` / ``length``
    CONTENT_FILTER = "content_filter"  # ``incomplete``: provider safety block
    DEADLINE_EXCEEDED = "deadline_exceeded"  # ``incomplete``: Persistent reasoning cutoff passed
    INCOMPLETE = "incomplete"  # ``incomplete`` for any other (or no) reason
    FAILED = "failed"
    CANCELLED = "cancelled"
    CUT_ANSWER = "cut_answer"  # no terminal frame, answer stopped mid-sentence (partial-stream stub)


# Kinds whose terminal status was ``incomplete``.
INCOMPLETE_KINDS = frozenset({
    StreamEndKind.LENGTH_CUT, StreamEndKind.CONTENT_FILTER, StreamEndKind.DEADLINE_EXCEEDED,
    StreamEndKind.INCOMPLETE,
})
_STATUS_KINDS = {
    "failed": StreamEndKind.FAILED, "cancelled": StreamEndKind.CANCELLED,
    "queued": StreamEndKind.IN_PROGRESS, "in_progress": StreamEndKind.IN_PROGRESS,
}
_REASON_KINDS = {
    **dict.fromkeys(OUTPUT_CAP_REASONS, StreamEndKind.LENGTH_CUT),
    CONTENT_FILTER_REASON: StreamEndKind.CONTENT_FILTER,
    REASONING_DEADLINE_EXCEEDED: StreamEndKind.DEADLINE_EXCEEDED,
}


def _normalized(value: Any) -> Optional[str]:
    """Stripped, lower-cased text, or ``None`` when there is none."""
    return (value.strip().lower() or None) if isinstance(value, str) else None


def _check_token(name: str, value: Any) -> None:
    if value is None:
        return
    if type(value) is not str:
        raise TypeError(f"StreamEnding.{name} must be str or None, got {type(value).__name__}")
    if not value or value != value.strip().lower():
        raise ValueError(f"StreamEnding.{name} must be non-empty, stripped and lower-case: {value!r}")


@dataclass(frozen=True, slots=True)
class StreamEnding:
    """``status``: the normalized terminal status. ``incomplete_reason``: the normalized
    ``incomplete_details.reason``, kept only when ``status == "incomplete"``.
    ``streamed_chars``: answer characters the stream delivered (diagnostics)."""

    kind: StreamEndKind
    status: Optional[str] = None
    incomplete_reason: Optional[str] = None
    streamed_chars: int = 0

    def __post_init__(self) -> None:
        if type(self.kind) is not StreamEndKind:
            raise TypeError(f"StreamEnding.kind must be StreamEndKind, got {type(self.kind).__name__}")
        _check_token("status", self.status)
        _check_token("incomplete_reason", self.incomplete_reason)
        if type(self.streamed_chars) is not int:
            raise TypeError(f"StreamEnding.streamed_chars must be int, got {type(self.streamed_chars).__name__}")
        if self.streamed_chars < 0:
            raise ValueError(f"StreamEnding.streamed_chars must be >= 0, got {self.streamed_chars}")
        if self.incomplete_reason is not None and self.status != "incomplete":
            raise ValueError("StreamEnding.incomplete_reason requires status 'incomplete'")
        if self.kind is StreamEndKind.CUT_ANSWER:
            return  # the stub verdict outranks whatever status the reply carried
        if self.kind is not _kind_of(self.status, self.incomplete_reason):
            raise ValueError(
                f"StreamEnding.kind {self.kind.name} contradicts status={self.status!r} "
                f"incomplete_reason={self.incomplete_reason!r}"
            )

    @property
    def hit_output_cap(self) -> bool:
        """The terminal frame said the output budget ran out (whatever the stub verdict)."""
        return self.status == "incomplete" and self.incomplete_reason in OUTPUT_CAP_REASONS


def _kind_of(status: Optional[str], incomplete_reason: Optional[str]) -> StreamEndKind:
    if status == "incomplete":
        return _REASON_KINDS.get(incomplete_reason or "", StreamEndKind.INCOMPLETE)
    return _STATUS_KINDS.get(status or "", StreamEndKind.COMPLETE)


def _incomplete_reason(incomplete_details: Any) -> Optional[str]:
    if isinstance(incomplete_details, dict):
        reason = incomplete_details.get("reason")
    else:
        reason = getattr(incomplete_details, "reason", None)
    return None if reason is None else (str(reason).strip().lower() or None)


def classify_stream_ending(
    *, status: Any = None, incomplete_details: Any = None, partial_stub: bool = False, streamed_chars: int = 0,
) -> StreamEnding:
    """The one parser of raw Responses ending facts. Total over any ``status`` /
    ``incomplete_details`` (dict, SDK object or junk); ``partial_stub`` is the
    ``_settle_unended_answer`` verdict, which outranks the status."""
    if type(partial_stub) is not bool:
        raise TypeError(f"partial_stub must be bool, got {type(partial_stub).__name__}")
    norm_status = _normalized(status)
    reason = _incomplete_reason(incomplete_details) if norm_status == "incomplete" else None
    kind = StreamEndKind.CUT_ANSWER if partial_stub else _kind_of(norm_status, reason)
    return StreamEnding(kind=kind, status=norm_status, incomplete_reason=reason, streamed_chars=streamed_chars)


def responses_stream_ending(response: Any, *, partial_stub: bool = False, streamed_chars: int = 0) -> StreamEnding:
    """:func:`classify_stream_ending` over a Responses-shaped object (``None`` reads as complete)."""
    return classify_stream_ending(
        status=getattr(response, "status", None),
        incomplete_details=getattr(response, "incomplete_details", None),
        partial_stub=partial_stub, streamed_chars=streamed_chars,
    )


__all__ = [
    "CONTENT_FILTER_REASON",
    "INCOMPLETE_KINDS",
    "OUTPUT_CAP_REASONS",
    "REASONING_DEADLINE_EXCEEDED",
    "StreamEndKind",
    "StreamEnding",
    "classify_stream_ending",
    "responses_stream_ending",
]
