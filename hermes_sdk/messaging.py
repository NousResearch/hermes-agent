"""Inbound messages, approvals, prompts, speech and platform events."""

from dataclasses import dataclass
from typing import Literal, TypedDict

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
    ingress_variant: Literal["messaging", "producer", "unknown"]
    source_view: Arguments
    message_id: str | int | None = None
    text: str
    kind: str | None = None
    media_descriptors: list[str] | None = None
    reply_ref: str | int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Admitted(Event):
    session_key: SessionKey
    platform: str
    source_view: Arguments
    message_id: str | int | None = None
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class LoopStopped(Event):
    session_key: SessionKey
    platform: str
    reason: str
    invalidation_reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Approval(Event):
    session_key: SessionKey | None = None
    surface: str
    command: str
    description: str | None = None
    pattern_key: str | None = None
    pattern_keys: list[str] | None = None
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    tool_call_id: ToolCallId | None = None
    tool_name: str | None = None
    coalesced: bool | None = None
    request_id: RequestId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalRequested(Approval):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalReported(Approval):
    choice: str
    decided_by: str | None = None
    cancelled: Json = None


class ClarifyQuestion(TypedDict):
    """One question of a clarify prompt as the person sees it, secrets redacted."""

    id: str
    question: str
    choices: list[str]
    multi_select: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Wait(Event):
    request_id: RequestId
    kind: str
    session_id: SessionId | None = None
    session_key: SessionKey | None = None
    platform: str | None = None
    prompt: str
    questions: list[ClarifyQuestion] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class HumanWaitStarted(Wait):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class HumanWaitEnded(Wait):
    outcome: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Prompt(Event):
    session_id: SessionId
    kind: str
    prompt_id: str | int
    execution_generation: str | int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptOpened(Prompt):
    redacted_params: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptSettled(Prompt):
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RoomActivity(Event):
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
    provider: str
    model: str | None = None
    language: str | None = None
    prompt: str | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PlatformEvent(Event):
    platform: str
    event_type: str
    payload_view: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandSeen(Event):
    surface: str
    command: str
    alias_used: str
    args_raw: str
    session_key: SessionKey | None = None
    platform: str | None = None
