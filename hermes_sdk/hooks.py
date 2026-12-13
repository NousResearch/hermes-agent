"""Typed native hooks for registration with the existing plugin context.

Bind a callback with ``ctx.register_hook(token.name, token.bind(fn))``. It gets
one detached event, not the manager or raw kwargs. Return None to observe or
decline, otherwise return one of the token's actions. Reduction, ordering,
timeouts and exception policy stay with the native dispatcher. Snapshots are
not redacted by this module; handle message, argument and error data with care.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field as _field, fields
from enum import StrEnum
from inspect import isasyncgenfunction, isawaitable, iscoroutine, iscoroutinefunction
from typing import Any, Generic, Literal, NewType, TypeAlias, TypeVar

from ._hook_codec import (
    Arguments,
    Json,
    freeze_event,
    project,
    thaw,
)

ApiRequestId = NewType("ApiRequestId", str)
ConversationId = NewType("ConversationId", str)
MemberId = NewType("MemberId", str)
PluginId = NewType("PluginId", str)
RequestId = NewType("RequestId", str)
RoomId = NewType("RoomId", str)
SenderId = NewType("SenderId", str)
SessionId = NewType("SessionId", str)
SessionKey = NewType("SessionKey", str)
SubagentId = NewType("SubagentId", str)
TaskId = NewType("TaskId", str)
ThreadId = NewType("ThreadId", str)
ToolCallId = NewType("ToolCallId", str)
TurnId = NewType("TurnId", str)

InputJson: TypeAlias = (
    bool
    | int
    | float
    | str
    | None
    | list["InputJson"]
    | tuple["InputJson", ...]
    | Mapping[str, "InputJson"]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    # Distinguish an omitted field from an explicitly null/empty field.
    present: frozenset[str] = frozenset()
    empty_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        freeze_event(self)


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
    middleware_trace: tuple[Arguments, ...] | None = None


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
class ReplyReady(Event):
    response_text: str
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    model: str | None = None
    platform: str | None = None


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
    conversation_history: tuple[Json, ...]
    is_first_turn: bool
    parent_session_id: SessionId | None = None
    sender_id: SenderId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnReply(Turn):
    user_message: Json
    assistant_response: str
    conversation_history: tuple[Json, ...]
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
class VerifyStop(Event):
    session_id: SessionId | None = None
    platform: str | None = None
    model: str | None = None
    coding: bool
    attempt: int
    final_response: str
    changed_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Attempt(Turn):
    api_request_id: ApiRequestId | None = None
    provider: str
    api_mode: str | None = None
    api_call_count: int
    started_at: int | float


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiSending(Attempt):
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
    request_messages: tuple[Json, ...]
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


@dataclass(frozen=True, slots=True, kw_only=True)
class InterruptedCleanup(TurnEnded):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosing(Event):
    session_id: SessionId | None = None
    platform: str
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReset(SessionClosing):
    old_session_id: SessionId | None = None
    new_session_id: SessionId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionsDeleted(Event):
    session_id: SessionId
    reason: str
    profile: str | None = None
    deleted_ids: tuple[str, ...] | None = None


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
    tool_call_history: tuple[Arguments, ...]
    duration_ms: int | float


@dataclass(frozen=True, slots=True, kw_only=True)
class Inbound(Event):
    ingress_variant: Literal["messaging", "producer", "unknown"]
    source_view: Arguments
    message_id: str | int | None = None
    text: str
    kind: str | None = None
    media_descriptors: tuple[str, ...] | None = None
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
    pattern_keys: tuple[str, ...] | None = None
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    tool_call_id: ToolCallId | None = None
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


@dataclass(frozen=True, slots=True, kw_only=True)
class Wait(Event):
    request_id: RequestId
    kind: str
    session_id: SessionId | None = None
    session_key: SessionKey | None = None
    platform: str | None = None
    prompt: str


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
class Job(Event):
    profile_name: str
    board: str | None = None
    task_id: TaskId
    assignee: str | None = None
    run_id: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskClaimed(Job):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskCompleted(Job):
    summary: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskBlocked(Job):
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerSpawned(Job):
    worker_pid: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerExited(Job):
    worker_pid: int | None = None
    exit_kind: str
    exit_code: int | None = None
    outcome: str
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StaleClaim(Job):
    worker_pid: int | None = None
    heartbeat_stale: bool
    retry_status: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskUpdated(Job):
    changed_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchTick(Event):
    profile_name: str
    board: str | None = None
    dry_run: bool
    outcome: str
    result: Arguments


@dataclass(frozen=True, slots=True, kw_only=True)
class GatewayStarted(Event):
    platforms: tuple[str, ...] = ()
    extra: Mapping[str, Json] = _field(default_factory=dict)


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


class FailoverReason(StrEnum):
    auth = "auth"
    auth_permanent = "auth_permanent"
    billing = "billing"
    rate_limit = "rate_limit"
    upstream_rate_limit = "upstream_rate_limit"
    upstream_blocked = "upstream_blocked"
    region_blocked = "region_blocked"
    overloaded = "overloaded"
    server_error = "server_error"
    timeout = "timeout"
    ssl_cert_verification = "ssl_cert_verification"
    context_overflow = "context_overflow"
    payload_too_large = "payload_too_large"
    image_too_large = "image_too_large"
    image_corrupt = "image_corrupt"
    model_not_found = "model_not_found"
    provider_policy_blocked = "provider_policy_blocked"
    data_policy_denied = "data_policy_denied"
    content_policy_blocked = "content_policy_blocked"
    guardrail_blocked = "guardrail_blocked"
    model_entitlement = "model_entitlement"
    incomplete_response = "incomplete_response"
    format_error = "format_error"
    role_alternation = "role_alternation"
    invalid_encrypted_content = "invalid_encrypted_content"
    multimodal_tool_content_unsupported = "multimodal_tool_content_unsupported"
    reasoning_mandatory = "reasoning_mandatory"
    reasoning_configuration = "reasoning_configuration"
    thinking_signature = "thinking_signature"
    long_context_tier = "long_context_tier"
    oauth_long_context_beta_forbidden = "oauth_long_context_beta_forbidden"
    llama_cpp_grammar_pattern = "llama_cpp_grammar_pattern"
    unknown = "unknown"


@dataclass(frozen=True, slots=True)
class ToolBlock:
    message: str


@dataclass(frozen=True, slots=True)
class RequestApproval:
    message: str | None = None
    rule_key: str | None = None


@dataclass(frozen=True, slots=True)
class ModifyArgs:
    patch: Mapping[str, InputJson]


@dataclass(frozen=True, slots=True)
class ReplaceOutput:
    text: str


@dataclass(frozen=True, slots=True)
class ReplaceResult:
    text: str


@dataclass(frozen=True, slots=True)
class ReplaceReply:
    text: str


@dataclass(frozen=True, slots=True)
class BlockTurn:
    message: str


@dataclass(frozen=True, slots=True)
class AddContext:
    text: str


@dataclass(frozen=True, slots=True)
class ContinueTurn:
    message: str


@dataclass(frozen=True, slots=True)
class Classification:
    reason: FailoverReason
    retryable: bool | None = None
    should_compress: bool | None = None
    should_rotate_credential: bool | None = None
    should_fallback: bool | None = None
    message: str | None = None
    error_context: Mapping[str, InputJson] | None = None


@dataclass(frozen=True, slots=True)
class Notice:
    text: str


@dataclass(frozen=True, slots=True)
class Skip:
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RewriteText:
    text: str


@dataclass(frozen=True, slots=True)
class Allow:
    pass


@dataclass(frozen=True, slots=True)
class Block:
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CommandHandled:
    response: str = ""


@dataclass(frozen=True, slots=True)
class CommandRewrite:
    args_raw: str | None = None
    command: str | None = None


@dataclass(frozen=True, slots=True)
class Handled:
    reply: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionOverrides:
    model: str | None = None
    language: str | None = None
    prompt: str | None = None


ToolAction: TypeAlias = ToolBlock | RequestApproval | ModifyArgs
TurnAction: TypeAlias = BlockTurn | AddContext
GatewayAction: TypeAlias = Skip | RewriteText | Allow
# Keep CommandSeen as the same event for existing observers.
CommandProposed: TypeAlias = CommandSeen
CommandDecision: TypeAlias = Allow | Block | CommandHandled | CommandRewrite | None


E = TypeVar("E", bound=Event)
R = TypeVar("R")
Role: TypeAlias = Literal[
    "observer", "decision", "transform", "contribution", "decision+transform"
]
DispatchMode: TypeAlias = Literal["I", "B", "V", "A", "AB", "Q", "F", "J"]
Locality: TypeAlias = Literal["d", "p", "l"]
Active: TypeAlias = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class Hook(Generic[E, R]):
    """A revisioned descriptor, not a registration or a placement guarantee.

    Dispatch: inline (I), bounded (B), bounded veto (V), async (A), bounded
    async (AB), queued synchronous (Q), prompt queue (F), job transition (J).
    Locality: detached (d), projected (p), or needs a local live input (l).
    """

    name: str
    contract_id: str
    event: type[E]
    actions: tuple[type, ...]
    role: Role
    dispatch_mode: DispatchMode
    locality: Locality
    revision: int = 1
    deprecated: bool = False

    def bind(
        self, fn: Callable[[E], R | Awaitable[R]], *, active: Active | None = None
    ) -> Callable[..., object]:
        """Bind a fresh native callback, optionally fenced by an owner lease."""
        return adapt(self.name, fn, active=active)


HookSpec: TypeAlias = Hook
Observer: TypeAlias = Hook[E, None]
Decision: TypeAlias = Hook[E, R]


class QueuedObserver(Hook[E, None]):
    """The queue calls these observers directly and never awaits their result."""

    __slots__ = ()


pre_tool_call: Hook[ToolProposed, ToolAction | None] = Hook(
    "pre_tool_call",
    "plugins.hooks.pre_tool_call",
    ToolProposed,
    (ToolBlock, RequestApproval, ModifyArgs),
    "decision+transform",
    "V",
    "p",
)
on_tool_start: Hook[ToolStarted, None] = Hook(
    "on_tool_start",
    "plugins.hooks.on_tool_start",
    ToolStarted,
    (),
    "observer",
    "B",
    "p",
)
post_tool_call: Hook[ToolFinished, None] = Hook(
    "post_tool_call",
    "plugins.hooks.post_tool_call",
    ToolFinished,
    (),
    "observer",
    "B",
    "p",
)
transform_terminal_output: Hook[TerminalOutput, ReplaceOutput | None] = Hook(
    "transform_terminal_output",
    "plugins.hooks.transform_terminal_output",
    TerminalOutput,
    (ReplaceOutput,),
    "transform",
    "B",
    "p",
)
transform_tool_result: Hook[ToolResultReady, ReplaceResult | None] = Hook(
    "transform_tool_result",
    "plugins.hooks.transform_tool_result",
    ToolResultReady,
    (ReplaceResult,),
    "transform",
    "B",
    "p",
)
transform_llm_output: Hook[ReplyReady, ReplaceReply | None] = Hook(
    "transform_llm_output",
    "plugins.hooks.transform_llm_output",
    ReplyReady,
    (ReplaceReply,),
    "transform",
    "B",
    "p",
)
pre_llm_call: Hook[TurnInput, TurnAction | None] = Hook(
    "pre_llm_call",
    "plugins.hooks.pre_llm_call",
    TurnInput,
    (BlockTurn, AddContext),
    "decision+transform",
    "B",
    "p",
)
post_llm_call: Hook[TurnReply, None] = Hook(
    "post_llm_call", "plugins.hooks.post_llm_call", TurnReply, (), "observer", "B", "l"
)
on_stream_start: QueuedObserver[StreamStarted] = QueuedObserver(
    "on_stream_start",
    "plugins.hooks.on_stream_start",
    StreamStarted,
    (),
    "observer",
    "Q",
    "d",
    deprecated=True,
)
on_stream_delta: QueuedObserver[StreamDelta] = QueuedObserver(
    "on_stream_delta",
    "plugins.hooks.on_stream_delta",
    StreamDelta,
    (),
    "observer",
    "Q",
    "p",
    deprecated=True,
)
on_stream_end: QueuedObserver[StreamEnded] = QueuedObserver(
    "on_stream_end",
    "plugins.hooks.on_stream_end",
    StreamEnded,
    (),
    "observer",
    "Q",
    "p",
    deprecated=True,
)
on_interim_message: QueuedObserver[InterimMessage] = QueuedObserver(
    "on_interim_message",
    "plugins.hooks.on_interim_message",
    InterimMessage,
    (),
    "observer",
    "Q",
    "p",
)
pre_verify: Hook[VerifyStop, ContinueTurn | None] = Hook(
    "pre_verify",
    "plugins.hooks.pre_verify",
    VerifyStop,
    (ContinueTurn,),
    "decision",
    "B",
    "p",
)
pre_api_request: Hook[ApiSending, None] = Hook(
    "pre_api_request",
    "plugins.hooks.pre_api_request",
    ApiSending,
    (),
    "observer",
    "B",
    "p",
)
post_api_request: Hook[ApiReceived, None] = Hook(
    "post_api_request",
    "plugins.hooks.post_api_request",
    ApiReceived,
    (),
    "observer",
    "B",
    "l",
)
api_request_error: Hook[ApiFailed, None] = Hook(
    "api_request_error",
    "plugins.hooks.api_request_error",
    ApiFailed,
    (),
    "observer",
    "B",
    "p",
)
pre_auxiliary_call: Hook[AuxSending, None] = Hook(
    "pre_auxiliary_call",
    "plugins.hooks.pre_auxiliary_call",
    AuxSending,
    (),
    "observer",
    "B",
    "p",
)
post_auxiliary_call: Hook[AuxFinished, None] = Hook(
    "post_auxiliary_call",
    "plugins.hooks.post_auxiliary_call",
    AuxFinished,
    (),
    "observer",
    "B",
    "p",
)
transform_api_error_classification: Hook[ClassifyFailure, Classification | None] = Hook(
    "transform_api_error_classification",
    "plugins.hooks.transform_api_error_classification",
    ClassifyFailure,
    (Classification,),
    "decision+transform",
    "I",
    "l",
)
on_session_start: Hook[SessionStarted, None] = Hook(
    "on_session_start",
    "plugins.hooks.on_session_start",
    SessionStarted,
    (),
    "observer",
    "B",
    "d",
)
on_session_end: Hook[TurnEnded, None] = Hook(
    "on_session_end",
    "plugins.hooks.on_session_end",
    TurnEnded,
    (),
    "observer",
    "B",
    "d",
)
on_session_finalize: Hook[SessionClosing, Notice | None] = Hook(
    "on_session_finalize",
    "plugins.hooks.on_session_finalize",
    SessionClosing,
    (Notice,),
    "contribution",
    "I",
    "d",
)
on_session_reset: Hook[SessionReset, None] = Hook(
    "on_session_reset",
    "plugins.hooks.on_session_reset",
    SessionReset,
    (),
    "observer",
    "I",
    "d",
)
on_session_delete: Hook[SessionsDeleted, None] = Hook(
    "on_session_delete",
    "plugins.hooks.on_session_delete",
    SessionsDeleted,
    (),
    "observer",
    "I",
    "p",
)
on_session_open: Hook[SessionOpened, None] = Hook(
    "on_session_open",
    "plugins.hooks.on_session_open",
    SessionOpened,
    (),
    "observer",
    "B",
    "d",
)
on_skill_lifecycle: Hook[SkillChanged, None] = Hook(
    "on_skill_lifecycle",
    "plugins.hooks.on_skill_lifecycle",
    SkillChanged,
    (),
    "observer",
    "I",
    "d",
)
subagent_start: Hook[ChildRequested, None] = Hook(
    "subagent_start",
    "plugins.hooks.subagent_start",
    ChildRequested,
    (),
    "observer",
    "I",
    "p",
)
subagent_stop: Hook[ChildFinished, None] = Hook(
    "subagent_stop",
    "plugins.hooks.subagent_stop",
    ChildFinished,
    (),
    "observer",
    "I",
    "p",
)
pre_gateway_dispatch: Hook[Inbound, GatewayAction | None] = Hook(
    "pre_gateway_dispatch",
    "plugins.hooks.pre_gateway_dispatch",
    Inbound,
    (Skip, RewriteText, Allow),
    "decision+transform",
    "A",
    "l",
)
post_gateway_admission: Hook[Admitted, Handled | None] = Hook(
    "post_gateway_admission",
    "plugins.hooks.post_gateway_admission",
    Admitted,
    (Handled,),
    "decision",
    "AB",
    "p",
)
agent_loop_stopped: Hook[LoopStopped, None] = Hook(
    "agent_loop_stopped",
    "plugins.hooks.agent_loop_stopped",
    LoopStopped,
    (),
    "observer",
    "I",
    "d",
)
pre_approval_request: Hook[ApprovalRequested, None] = Hook(
    "pre_approval_request",
    "plugins.hooks.pre_approval_request",
    ApprovalRequested,
    (),
    "observer",
    "I",
    "p",
)
post_approval_response: Hook[ApprovalReported, None] = Hook(
    "post_approval_response",
    "plugins.hooks.post_approval_response",
    ApprovalReported,
    (),
    "observer",
    "I",
    "p",
)
on_human_input_request: Hook[HumanWaitStarted, None] = Hook(
    "on_human_input_request",
    "plugins.hooks.on_human_input_request",
    HumanWaitStarted,
    (),
    "observer",
    "I",
    "p",
)
on_human_input_resolved: Hook[HumanWaitEnded, None] = Hook(
    "on_human_input_resolved",
    "plugins.hooks.on_human_input_resolved",
    HumanWaitEnded,
    (),
    "observer",
    "I",
    "p",
)
on_session_prompt: Hook[PromptOpened, None] = Hook(
    "on_session_prompt",
    "plugins.hooks.on_session_prompt",
    PromptOpened,
    (),
    "observer",
    "F",
    "p",
)
on_session_prompt_settled: Hook[PromptSettled, None] = Hook(
    "on_session_prompt_settled",
    "plugins.hooks.on_session_prompt_settled",
    PromptSettled,
    (),
    "observer",
    "F",
    "d",
)
on_room_member_activity: QueuedObserver[RoomActivity] = QueuedObserver(
    "on_room_member_activity",
    "plugins.hooks.on_room_member_activity",
    RoomActivity,
    (),
    "observer",
    "Q",
    "p",
)
pre_transcription: Hook[Transcribing, TranscriptionOverrides | None] = Hook(
    "pre_transcription",
    "plugins.hooks.pre_transcription",
    Transcribing,
    (TranscriptionOverrides,),
    "transform",
    "I",
    "p",
)
kanban_task_claimed: Hook[TaskClaimed, None] = Hook(
    "kanban_task_claimed",
    "plugins.hooks.kanban_task_claimed",
    TaskClaimed,
    (),
    "observer",
    "J",
    "d",
    deprecated=True,
)
kanban_task_completed: Hook[TaskCompleted, None] = Hook(
    "kanban_task_completed",
    "plugins.hooks.kanban_task_completed",
    TaskCompleted,
    (),
    "observer",
    "J",
    "p",
    deprecated=True,
)
kanban_task_blocked: Hook[TaskBlocked, None] = Hook(
    "kanban_task_blocked",
    "plugins.hooks.kanban_task_blocked",
    TaskBlocked,
    (),
    "observer",
    "J",
    "p",
    deprecated=True,
)
on_kanban_worker_spawned: Hook[WorkerSpawned, None] = Hook(
    "on_kanban_worker_spawned",
    "plugins.hooks.on_kanban_worker_spawned",
    WorkerSpawned,
    (),
    "observer",
    "J",
    "p",
    deprecated=True,
)
on_kanban_worker_exited: Hook[WorkerExited, None] = Hook(
    "on_kanban_worker_exited",
    "plugins.hooks.on_kanban_worker_exited",
    WorkerExited,
    (),
    "observer",
    "J",
    "d",
    deprecated=True,
)
on_kanban_worker_stale_claim: Hook[StaleClaim, None] = Hook(
    "on_kanban_worker_stale_claim",
    "plugins.hooks.on_kanban_worker_stale_claim",
    StaleClaim,
    (),
    "observer",
    "J",
    "d",
    deprecated=True,
)
on_kanban_task_updated: Hook[TaskUpdated, None] = Hook(
    "on_kanban_task_updated",
    "plugins.hooks.on_kanban_task_updated",
    TaskUpdated,
    (),
    "observer",
    "J",
    "d",
    deprecated=True,
)
on_kanban_dispatch_tick: Hook[DispatchTick, None] = Hook(
    "on_kanban_dispatch_tick",
    "plugins.hooks.on_kanban_dispatch_tick",
    DispatchTick,
    (),
    "observer",
    "J",
    "l",
    deprecated=True,
)
gateway_platform_event: Hook[PlatformEvent, None] = Hook(
    "gateway_platform_event",
    "plugins.hooks.gateway_platform_event",
    PlatformEvent,
    (),
    "observer",
    "I",
    "p",
)
on_gateway_startup: Observer[GatewayStarted] = Hook(
    "on_gateway_startup", "plugins.hooks.on_gateway_startup", GatewayStarted, (), "observer", "I", "d"
)
# Messaging gateway dispatch honors decisions; local surfaces still only observe.
pre_command: Decision[CommandProposed, CommandDecision] = Hook(
    "pre_command",
    "plugins.hooks.pre_command",
    CommandProposed,
    (Allow, Block, CommandHandled, CommandRewrite),
    "decision",
    "B",
    "p",
)
post_compaction: Hook[Compacted, None] = Hook(
    "post_compaction",
    "plugins.hooks.post_compaction",
    Compacted,
    (),
    "observer",
    "B",
    "d",
)
post_curator_run: Hook[CuratorFinished, None] = Hook(
    "post_curator_run",
    "plugins.hooks.post_curator_run",
    CuratorFinished,
    (),
    "observer",
    "I",
    "p",
)

HOOKS: dict[str, Hook[Any, Any]] = {
    token.name: token
    for token in (
        pre_tool_call,
        on_tool_start,
        post_tool_call,
        transform_terminal_output,
        transform_tool_result,
        transform_llm_output,
        pre_llm_call,
        post_llm_call,
        on_stream_start,
        on_stream_delta,
        on_stream_end,
        on_interim_message,
        pre_verify,
        pre_api_request,
        post_api_request,
        api_request_error,
        pre_auxiliary_call,
        post_auxiliary_call,
        transform_api_error_classification,
        on_session_start,
        on_session_end,
        on_session_finalize,
        on_session_reset,
        on_session_delete,
        on_session_open,
        on_skill_lifecycle,
        subagent_start,
        subagent_stop,
        pre_gateway_dispatch,
        post_gateway_admission,
        agent_loop_stopped,
        pre_approval_request,
        post_approval_response,
        on_human_input_request,
        on_human_input_resolved,
        on_session_prompt,
        on_session_prompt_settled,
        on_room_member_activity,
        pre_transcription,
        kanban_task_claimed,
        kanban_task_completed,
        kanban_task_blocked,
        on_kanban_worker_spawned,
        on_kanban_worker_exited,
        on_kanban_worker_stale_claim,
        on_kanban_task_updated,
        on_kanban_dispatch_tick,
        gateway_platform_event,
        on_gateway_startup,
        pre_command,
        post_compaction,
        post_curator_run,
    )
}


ALL_HOOKS: frozenset[str] = frozenset(HOOKS)
DEPRECATED_HOOKS: frozenset[str] = frozenset(
    name for name, token in HOOKS.items() if token.deprecated
)
ACTIVE_HOOKS: frozenset[str] = ALL_HOOKS - DEPRECATED_HOOKS


class InvalidResult(TypeError):
    """Invalid SDK result; never include the supplied value in diagnostics."""


def _action_fields(token, result):
    args = {}
    for field in fields(result):
        key = field.name
        value = getattr(result, key)
        if value is None and field.default is None:
            continue
        if key in ("patch", "error_context"):
            if not isinstance(value, Mapping) or (key == "patch" and not value):
                raise InvalidResult("expected a mapping (nonempty for patch)")
            try:
                value = thaw(value)
            except (ValueError, TypeError) as exc:
                raise InvalidResult("invalid JSON mapping") from exc
        elif isinstance(result, Classification) and key == "reason":
            if type(value) is not FailoverReason:
                raise InvalidResult("expected SDK FailoverReason")
            value = value.value
        elif type(value) is not (bool if key in _HINTS else str):
            raise InvalidResult(f"{token.name}: invalid field type")
        args[key] = value
    return args


def _lower(token, result):
    if result is None:
        return None
    if type(result) not in token.actions:
        raise InvalidResult(f"{token.name}: wrong action")
    args = _action_fields(token, result)
    match result:
        case ToolBlock(message):
            if not message:
                raise InvalidResult("block requires a nonempty message")
            return {"action": "block", **args}
        case ModifyArgs():
            return {"action": "modify", "args": args["patch"]}
        case RequestApproval():
            return {"action": "approve", **args}
        case BlockTurn():
            return {"action": "block", **args}
        case AddContext(text):
            return {"context": text}
        case ContinueTurn():
            return {"action": "continue", **args}
        case ReplaceOutput(text) | ReplaceResult(text) | ReplaceReply(text):
            if isinstance(result, ReplaceReply) and not text:
                raise InvalidResult(
                    "empty reply replacement; decline with None instead"
                )
            return text
        case Skip():
            return {"action": "skip", **args}
        case RewriteText() | CommandRewrite():
            return {"action": "rewrite", **args}
        case Allow():
            return None if token is pre_command else {"action": "allow"}
        case Block(reason):
            return {"action": "block", "message": reason}
        case Handled() | CommandHandled():
            return {"action": "handled", **args}
        case Notice(text):
            return {"message": text}
        case Classification() | TranscriptionOverrides():
            return args
    raise InvalidResult("missing action lowerer")


_HINTS = {"retryable", "should_compress", "should_rotate_credential", "should_fallback"}


class ExpiredHook(RuntimeError):
    """The owner revoked this binding before the callback settled."""


def adapt(
    name: str, fn: Callable, *, active: Active | None = None
) -> Callable[..., object]:
    """Adapt a handler to native kwargs without making a second dispatch bus.

    An expired lease is a callback failure, not a clean decline. In particular,
    never bypass a tool gate or publish a held reply by dropping a stale result.
    """
    token = HOOKS[name]
    queued = isinstance(token, QueuedObserver)
    if not callable(fn):
        raise TypeError("expected callback")
    if active is not None and not callable(active):
        raise TypeError("expected lease predicate")
    if isasyncgenfunction(fn) or isasyncgenfunction(type(fn).__call__):
        raise TypeError("hook handlers cannot be async generators")

    def check() -> None:
        if active is not None and not active():
            raise ExpiredHook(f"{name}: hook lease expired")

    def snapshot(kwargs):
        check()
        event = token.event
        if event is GatewayStarted:
            # Keep absence distinct from an explicitly empty extension mapping.
            return GatewayStarted(
                present=frozenset(kwargs.keys() & {"platforms", "extra"}),
                platforms=kwargs.get("platforms", ()),
                extra=kwargs.get("extra", {}),
            )
        if (
            event is TurnEnded
            and kwargs.get("interrupted") is True
            and not kwargs.get("turn_id")
            and "turn_exit_reason" not in kwargs
        ):
            event = InterruptedCleanup
        return project(event, kwargs)

    def settle(result):
        check()
        return _lower(token, result)

    if iscoroutinefunction(fn) or iscoroutinefunction(type(fn).__call__):
        if queued:
            raise TypeError("queued observers are synchronous")

        async def async_callback(**kwargs):
            return settle(await fn(snapshot(kwargs)))

        return async_callback

    def callback(**kwargs):
        value = fn(snapshot(kwargs))
        if not isawaitable(value):
            return settle(value)
        if queued:
            if iscoroutine(value):
                value.close()
            raise InvalidResult("queued observer returned an awaitable")

        async def finish():
            try:
                check()
            except ExpiredHook:
                if iscoroutine(value):
                    value.close()
                raise
            return settle(await value)

        return finish()

    return callback


# Preserve the module's existing wildcard exports, including every legacy token.
__all__ = [name for name in globals() if not name.startswith("_")]
