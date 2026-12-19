"""Model calls, turns, tools and session lifecycle."""

from dataclasses import dataclass
from typing import Literal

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
    """Common fields for tool-call lifecycle snapshots."""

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
    """Tool-call snapshot carrying the optional middleware rewrite trace."""

    middleware_trace: tuple[Arguments, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolProposed(TracedCall):
    """Proposed tool call passed to ``tool.edit_args`` and ``tool.before_call``."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolStarted(TracedCall):
    """Authorized tool call snapshot emitted right before execution."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFinished(TracedCall):
    """Completed, failed, or blocked tool call outcome snapshot."""

    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultReady(Call):
    """Tool result snapshot headed for model context in ``tool.transform_result``."""

    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TerminalOutput(Event):
    """Annotated terminal command output snapshot before truncation."""

    command: str
    output: str
    returncode: int | None = None
    env_type: str | None = None
    task_id: TaskId | None = None
    tool_call_id: ToolCallId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Turn(Event):
    """Common session, turn, model, and platform coordinates for turn snapshots."""

    session_id: SessionId | None = None
    task_id: TaskId | None = None
    turn_id: TurnId | None = None
    model: str | None = None
    platform: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnInput(Turn):
    """Assembled user message and history snapshot passed to ``turn.before_start``."""

    user_message: Json
    conversation_history: tuple[Json, ...]
    is_first_turn: bool
    parent_session_id: SessionId | None = None
    sender_id: SenderId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnReply(Turn):
    """Finalized, uninterrupted assistant reply snapshot emitted to ``turn.reply_ready``."""

    user_message: Json
    assistant_response: str
    conversation_history: tuple[Json, ...]
    review_signals: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Stream(Event):
    """Common coordinates for streaming attempt and interim-message snapshots."""

    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    iteration: int
    model: str | None = None
    provider: str | None = None
    surface: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamStarted(Stream):
    """Snapshot emitted when a deprecated streaming attempt begins."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamDelta(Stream):
    """Incremental text or reasoning chunk emitted on ``stream.delta`` (deprecated)."""

    kind: Literal["text", "reasoning"]
    delta: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamEnded(Stream):
    """Snapshot emitted when a deprecated streaming attempt completes or fails."""

    final_text: str
    finished: bool
    error: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InterimMessage(Stream):
    """Interim assistant message selected for delivery mid-turn."""

    text: str
    already_streamed: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyStop(Event):
    """Snapshot emitted before finishing a coding turn with changed paths."""
    session_id: SessionId | None = None
    platform: str | None = None
    model: str | None = None
    coding: bool
    attempt: int
    final_response: str
    changed_paths: tuple[str, ...]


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
    """Main model request snapshot emitted after request middleware."""

    user_message: Json
    conversation_history: tuple[Json, ...]
    retry_count: int
    request_messages: tuple[Json, ...]
    system_prompt: Json = None
    message_count: int
    tool_count: int
    approx_input_tokens: int
    request_char_count: int
    max_tokens: int | None = None
    middleware_trace: tuple[Arguments, ...] | None = None
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiReceived(Attempt):
    """Normalized main model response snapshot emitted after a provider call."""

    ended_at: int | float
    first_chunk_at: int | float | None = None
    api_duration: int | float
    finish_reason: str | None = None
    message_count: int
    response_model: str | None = None
    response_preview: Arguments | None = None
    usage: Arguments | None = None
    context_length: int | None = None
    assistant_message: Arguments
    assistant_content_chars: int
    assistant_tool_call_count: int
    moa_references: Json = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiFailed(Attempt):
    """Model attempt error or refusal snapshot emitted before recovery."""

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
    """Common fields for auxiliary model task attempt snapshots."""

    aux_task: str
    retry_count: int
    streaming: bool
    message_count: int
    plugin_id: PluginId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxSending(Aux):
    """Auxiliary model request snapshot emitted when an attempt starts."""

    request_messages: tuple[Json, ...]
    system_prompt: Json = None
    tool_count: int
    approx_input_tokens: int
    request_char_count: int
    max_tokens: int | None = None
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxFinished(Aux):
    """Auxiliary model outcome snapshot emitted on return, error, or cancellation."""

    ended_at: int | float
    api_duration: int | float
    error: str | None = None
    error_type: str | None = None
    finish_reason: str | None = None
    response_model: str | None = None
    usage: Arguments | None = None
    response_preview: Arguments | None = None
    assistant_content_chars: int
    assistant_tool_call_count: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassifyFailure(Event):
    """Failed model call details passed to ``model.classify_error`` for recovery classification."""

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
    """Snapshot emitted when Hermes builds a fresh prompt for a persistent session."""

    session_id: SessionId | None = None
    model: str
    platform: str


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnEnded(Turn):
    """Snapshot emitted when a turn ends or an interrupted session is cleaned up."""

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
    """``TurnEnded`` variant emitted when cleaning up an interrupted session without a turn ID."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosing(Event):
    """Snapshot emitted when a session reaches finalization or a boundary."""

    session_id: SessionId | None = None
    platform: str = ""
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReset(SessionClosing):
    """Snapshot emitted when a new session replaces the previous one."""

    old_session_id: SessionId | None = None
    new_session_id: SessionId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionsDeleted(Event):
    """Snapshot emitted after one or more sessions are deleted."""

    session_id: SessionId
    reason: str
    profile: str | None = None
    deleted_ids: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionOpened(Event):
    """Snapshot emitted when a local session is created or resumed."""

    session_id: SessionId
    platform: str
    reason: Literal["create", "resume"]


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillChanged(Event):
    """Snapshot emitted when a skill lifecycle operation succeeds."""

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
    """Common parent and child coordinates for delegated subagent snapshots."""

    parent_session_id: SessionId | None = None
    parent_turn_id: TurnId | None = None
    child_session_id: SessionId | None = None
    child_role: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRequested(Child):
    """Snapshot emitted when a parent session requests and attaches a child subagent."""

    parent_subagent_id: SubagentId | None = None
    child_subagent_id: SubagentId
    child_goal: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildFinished(Child):
    """Snapshot emitted when a parent session finalizes a child subagent result."""

    child_summary: Json = None
    child_status: str | None = None
    tool_call_history: tuple[Arguments, ...]
    duration_ms: int | float

@dataclass(frozen=True, slots=True, kw_only=True)
class Compacted(Event):
    """Snapshot emitted after conversation history compaction commits."""

    session_id: SessionId
    old_session_id: SessionId | None = None
    kind: str | None = None
    reason: str | None = None
    before_tokens: int | None = None
    after_tokens: int | None = None
    messages_removed: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CuratorFinished(Event):
    """Snapshot emitted after a curator pass writes both reports."""

    dry_run: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class BackgroundReview(Event):
    """Routing snapshot passed to ``review.before_start`` before an automatic review fork runs."""
    model: str | None
    provider: str | None
    routed: bool
    parent_model: str | None
    parent_provider: str | None
    review_memory: bool
    session_id: SessionId | None = None
    platform: str | None = None
