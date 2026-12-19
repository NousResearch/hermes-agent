"""Model calls, turns, tools and session lifecycle."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

from .ids import (
    ApiRequestId,
    ConversationId,
    PluginId,
    SenderId,
    SessionId,
    SubagentId,
    TaskId,
    ToolCallId,
    TurnId,
)
from .models import UsageCost
from .projection import (
    Arguments,
    Event,
    Json,
)

@dataclass(frozen=True, slots=True)
class ModelOutput:
    """The assistant reply before Hermes stores it for the turn."""

    response_text: str
    session_id: str
    model: str
    platform: str
    turn_id: str | None

@dataclass(frozen=True, slots=True, kw_only=True)
class Call(Event):
    tool_name: str
    args: Arguments
    task_id: TaskId | None = None
    session_id: SessionId | None = None
    tool_call_id: ToolCallId | None = None
    turn_id: TurnId | None = None
    api_request_id: ApiRequestId | None = None
    conversation_id: ConversationId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TracedCall(Call):
    middleware_trace: list[Arguments] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolProposed(TracedCall):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolStarted(TracedCall):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFinished(TracedCall):
    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultReady(Call):
    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TerminalOutput(Event):
    command: str
    output: str
    returncode: int | None = None
    env_type: str | None = None
    task_id: TaskId | None = None
    tool_call_id: ToolCallId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Turn(Event):
    session_id: SessionId | None = None
    task_id: TaskId | None = None
    turn_id: TurnId | None = None
    model: str | None = None
    platform: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnInput(Turn):
    user_message: Json
    conversation_history: list[Json]
    is_first_turn: bool
    parent_session_id: SessionId | None = None
    sender_id: SenderId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnReply(Turn):
    user_message: Json
    assistant_response: str
    conversation_history: list[Json]
    review_signals: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Stream(Event):
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    iteration: int
    model: str | None = None
    provider: str | None = None
    surface: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamStarted(Stream):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamDelta(Stream):
    kind: Literal["text", "reasoning"]
    delta: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamEnded(Stream):
    final_text: str
    finished: bool
    error: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InterimMessage(Stream):
    text: str
    already_streamed: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class SteerDrained(Event):
    """Steer text the running turn just took in as a user row, before its next model request
    (``before_request``) or right after a tool batch (``after_tools``)."""

    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    platform: str | None = None
    text: str
    stage: Literal["before_request", "after_tools"]


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyStop(Event):
    session_id: SessionId | None = None
    platform: str | None = None
    model: str | None = None
    coding: bool
    attempt: int
    final_response: str
    changed_paths: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class Attempt(Turn):
    """A model attempt. Only local model routes expose a base URL, without query or fragment."""

    base_url: str | None = None
    api_request_id: ApiRequestId | None = None
    provider: str
    api_mode: str | None = None
    api_call_count: int
    started_at: int | float


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiSending(Attempt):
    user_message: Json
    conversation_history: list[Json]
    retry_count: int
    request_messages: list[Json]
    system_prompt: Json = None
    message_count: int
    tool_count: int
    approx_input_tokens: int
    request_char_count: int
    max_tokens: int | None = None
    middleware_trace: list[Arguments] | None = None
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiReceived(Attempt):
    ended_at: int | float
    first_chunk_at: int | float | None = None
    api_duration: int | float
    finish_reason: str | None = None
    message_count: int
    response_model: str | None = None
    response_preview: Arguments | None = None
    usage: Arguments | None = None
    cost: UsageCost | None = None
    """Hermes' price for this request's usage; None without usage."""
    context_length: int | None = None
    assistant_message: Arguments
    assistant_content_chars: int
    assistant_tool_call_count: int
    moa_references: Json = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiFailed(Attempt):
    ended_at: int | float
    api_duration: int | float
    status_code: int | None = None
    retry_count: int | None = None
    max_retries: int | None = None
    retryable: bool | None = None
    reason: str | None = None
    error: Arguments
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Aux(Attempt):
    aux_task: str
    retry_count: int
    streaming: bool
    message_count: int
    plugin_id: PluginId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxSending(Aux):
    request_messages: list[Json]
    system_prompt: Json = None
    tool_count: int
    approx_input_tokens: int
    request_char_count: int
    max_tokens: int | None = None
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxFinished(Aux):
    ended_at: int | float
    api_duration: int | float
    error: str | None = None
    error_type: str | None = None
    finish_reason: str | None = None
    response_model: str | None = None
    usage: Arguments | None = None
    cost: UsageCost | None = None
    """Hermes' price for this call's usage; None without usage."""
    response_preview: Arguments | None = None
    assistant_content_chars: int
    assistant_tool_call_count: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassifyFailure(Event):
    provider: str
    model: str
    status_code: int | None = None
    error_type: str
    error_code: str
    message: str
    body_preview: Arguments
    approx_tokens: int
    context_length: int
    num_messages: int


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionStarted(Event):
    session_id: SessionId | None = None
    model: str
    platform: str


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnEnded(Turn):
    completed: bool | None = None
    failed: bool | None = None
    interrupted: bool | None = None
    turn_exit_reason: str | None = None
    reason: str | None = None
    failure_class: str | None = None
    failure_retryable: bool | None = None
    failure_resets_at: int | float | None = None
    failure_attempts: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InterruptedCleanup(TurnEnded):
    pass


CloseReason: TypeAlias = Literal["shutdown", "new_session", "expired", "closed"]
"""Why a session closed: the host process is exiting, the user started a new session, the host
reclaimed an idle session, or the session closed for any other reason (a viewer closed it,
a transport dropped, a resume replaced it)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosing(Event):
    session_id: SessionId | None = None
    platform: str = ""
    reason: CloseReason | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReset(SessionClosing):
    old_session_id: SessionId | None = None
    new_session_id: SessionId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionsDeleted(Event):
    session_id: SessionId
    reason: str
    profile: str | None = None
    deleted_ids: list[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionOpened(Event):
    session_id: SessionId
    platform: str
    reason: Literal["create", "resume"]


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillChanged(Event):
    action: str
    skill_name: str
    provenance: Json
    task_id: TaskId | None = None
    session_id: SessionId | None = None
    use_count: int | None = None
    reused: bool | None = None
    reuse_after_patch: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Child(Event):
    parent_session_id: SessionId | None = None
    parent_turn_id: TurnId | None = None
    child_session_id: SessionId | None = None
    child_role: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRequested(Child):
    parent_subagent_id: SubagentId | None = None
    child_subagent_id: SubagentId
    child_goal: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildFinished(Child):
    child_summary: Json = None
    child_status: str | None = None
    tool_call_history: list[Arguments]
    duration_ms: int | float

@dataclass(frozen=True, slots=True, kw_only=True)
class Compacted(Event):
    session_id: SessionId
    old_session_id: SessionId | None = None
    kind: str | None = None
    reason: str | None = None
    before_tokens: int | None = None
    after_tokens: int | None = None
    messages_removed: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CuratorFinished(Event):
    dry_run: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class BackgroundReview(Event):
    model: str | None
    provider: str | None
    routed: bool
    parent_model: str | None
    parent_provider: str | None
    review_memory: bool
    session_id: SessionId | None = None
    platform: str | None = None
