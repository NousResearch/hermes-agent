"""Inbound messages, approvals, prompts, speech and platform events."""

from dataclasses import dataclass
from typing import Literal

from .ids import (
    MemberId,
    RequestId,
    RoomId,
    SessionId,
    SessionKey,
    TaskId,
    ThreadId,
    ToolCallId,
    TurnId,
)
from .projection import (
    Arguments,
    Event,
    Json,
)

@dataclass(frozen=True, slots=True, kw_only=True)
class Inbound(Event):
    """Inbound gateway message snapshot passed to ``gateway.before_dispatch``."""

    ingress_variant: Literal["messaging", "producer", "unknown"]
    source_view: Arguments
    message_id: str | int | None = None
    text: str
    kind: str | None = None
    media_descriptors: tuple[str, ...] | None = None
    reply_ref: str | int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Admitted(Event):
    """Snapshot of a gateway message admitted to a profile."""

    session_key: SessionKey
    platform: str
    source_view: Arguments
    message_id: str | int | None = None
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class LoopStopped(Event):
    """Snapshot emitted when the gateway interrupts a running agent loop."""

    session_key: SessionKey
    platform: str
    reason: str
    invalidation_reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Approval(Event):
    """Common fields for approval request and resolution snapshots."""

    session_key: SessionKey | None = None
    surface: str
    command: str
    description: str | None = None
    pattern_key: str | None = None
    pattern_keys: tuple[str, ...] | None = None
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    tool_call_id: ToolCallId | None = None
    coalesced: bool | None = None
    request_id: RequestId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalRequested(Approval):
    """Snapshot emitted when an approval check is being evaluated."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalReported(Approval):
    """Snapshot emitted when an approval outcome is reported."""

    choice: str
    decided_by: str | None = None
    cancelled: Json = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Wait(Event):
    """Common fields for human-input wait lifecycle snapshots."""

    request_id: RequestId
    kind: str
    session_id: SessionId | None = None
    session_key: SessionKey | None = None
    platform: str | None = None
    prompt: str


@dataclass(frozen=True, slots=True, kw_only=True)
class HumanWaitStarted(Wait):
    """Snapshot emitted when Hermes begins waiting for human input."""


@dataclass(frozen=True, slots=True, kw_only=True)
class HumanWaitEnded(Wait):
    """Snapshot emitted when a human-input wait ends with an outcome."""

    outcome: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Prompt(Event):
    """Common fields for gateway viewer prompt lifecycle snapshots."""

    session_id: SessionId
    kind: str
    prompt_id: str | int
    execution_generation: str | int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptOpened(Prompt):
    """Snapshot emitted when a session owner opens a viewer prompt with redacted parameters."""

    redacted_params: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptSettled(Prompt):
    """Snapshot emitted when a session owner settles or removes a viewer prompt."""

    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RoomActivity(Event):
    """Live runtime activity snapshot from a hosted room member."""

    room_id: RoomId
    thread_id: ThreadId
    member_id: MemberId
    turn_id: TurnId | None = None
    task_id: TaskId | None = None
    execution_generation: str | int | None = None
    kind: str
    seq: int | None = None
    payload_view: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class Transcribing(Event):
    """Speech transcription configuration snapshot passed before the provider runs."""

    provider: str
    model: str | None = None
    language: str | None = None
    prompt: str | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PlatformEvent(Event):
    """Normalized, authorized event envelope emitted by a gateway platform."""

    platform: str
    event_type: str
    payload_view: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandSeen(Event):
    """Observed slash command snapshot emitted before canonical dispatch."""
    surface: str
    command: str
    alias_used: str
    args_raw: str
    session_key: SessionKey | None = None
    platform: str | None = None
