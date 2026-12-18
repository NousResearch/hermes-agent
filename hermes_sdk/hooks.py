"""Immutable event snapshots and the answers each producer understands."""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, Generic, Literal, NewType, TypeAlias, TypeVar

from ._projection import Arguments, Json, freeze_event, project, thaw
from .events import ModelOutput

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
    failure_class: str | None = None
    failure_retryable: bool | None = None
    failure_resets_at: int | float | None = None
    failure_attempts: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InterruptedCleanup(TurnEnded):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosing(Event):
    session_id: SessionId | None = None
    platform: str = ""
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
class Handled:
    reply: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionOverrides:
    model: str | None = None
    language: str | None = None
    prompt: str | None = None


ToolDecision: TypeAlias = ToolBlock | RequestApproval
TurnAction: TypeAlias = BlockTurn | AddContext
GatewayAction: TypeAlias = Skip | RewriteText | Allow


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


@dataclass(frozen=True, slots=True)
class SkipSkills:
    """Skip automatic skill review without suppressing memory review."""


E = TypeVar("E")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class Hook(Generic[E, R]):
    """A typed subscription target. The native hook name belongs in the published manifest."""

    name: str
    event: type[E]
    actions: tuple[type, ...] = ()
    phase: Literal["observe", "transform", "edit", "decide"] = "observe"

    def snapshot(self, payload: dict) -> E:
        if self.event is ModelOutput:
            return self.event(
                payload["response_text"],
                payload.get("session_id") or "",
                payload.get("model") or "",
                payload.get("platform") or "",
                payload.get("turn_id"),
            )
        return project(self._event_type(payload), payload)

    def _event_type(self, payload: dict[str, Any]) -> type:
        if (
            self.event is TurnEnded
            and payload.get("interrupted") is True
            and not payload.get("turn_id")
            and "turn_exit_reason" not in payload.get("present", payload)
        ):
            return InterruptedCleanup
        return self.event

    def restore(self, data: dict[str, Any]) -> E:
        """Rebuild a detached event after transport, preserving absence and empty IDs."""
        return self._event_type(data)(**data)


class OutputHook(Hook[ModelOutput, str | None]):
    """A nonempty reply replaces the text seen by the next subscriber."""


class approval:
    requested: Hook[ApprovalRequested, None] = Hook(
        "pre_approval_request", ApprovalRequested
    )
    resolved: Hook[ApprovalReported, None] = Hook(
        "post_approval_response", ApprovalReported
    )


class command:
    before_dispatch: Hook[CommandSeen, None] = Hook("pre_command", CommandSeen)


class curator:
    finished: Hook[CuratorFinished, None] = Hook("post_curator_run", CuratorFinished)


class gateway:
    admitted: Hook[Admitted, Handled | None] = Hook(
        "post_gateway_admission", Admitted, (Handled,)
    )
    before_dispatch: Hook[Inbound, GatewayAction | None] = Hook(
        "pre_gateway_dispatch", Inbound, (Skip, RewriteText, Allow)
    )
    platform_event: Hook[PlatformEvent, None] = Hook(
        "gateway_platform_event", PlatformEvent
    )

    class room:
        member_activity: Hook[RoomActivity, None] = Hook(
            "on_room_member_activity", RoomActivity
        )


class input:
    requested: Hook[HumanWaitStarted, None] = Hook(
        "on_human_input_request", HumanWaitStarted
    )
    resolved: Hook[HumanWaitEnded, None] = Hook(
        "on_human_input_resolved", HumanWaitEnded
    )


class kanban:
    class dispatch:
        tick: Hook[DispatchTick, None] = Hook("on_kanban_dispatch_tick", DispatchTick)

    class task:
        blocked: Hook[TaskBlocked, None] = Hook("kanban_task_blocked", TaskBlocked)
        claimed: Hook[TaskClaimed, None] = Hook("kanban_task_claimed", TaskClaimed)
        completed: Hook[TaskCompleted, None] = Hook(
            "kanban_task_completed", TaskCompleted
        )
        updated: Hook[TaskUpdated, None] = Hook("on_kanban_task_updated", TaskUpdated)

    class worker:
        claim_reclaimed: Hook[StaleClaim, None] = Hook(
            "on_kanban_worker_stale_claim", StaleClaim
        )
        exited: Hook[WorkerExited, None] = Hook("on_kanban_worker_exited", WorkerExited)
        spawned: Hook[WorkerSpawned, None] = Hook(
            "on_kanban_worker_spawned", WorkerSpawned
        )


class model:
    classify_error: Hook[ClassifyFailure, Classification | None] = Hook(
        "transform_api_error_classification", ClassifyFailure, (Classification,)
    )
    output = OutputHook("transform_llm_output", ModelOutput, (str,), "transform")

    class auxiliary:
        finished: Hook[AuxFinished, None] = Hook("post_auxiliary_call", AuxFinished)
        started: Hook[AuxSending, None] = Hook("pre_auxiliary_call", AuxSending)

    class request:
        failed: Hook[ApiFailed, None] = Hook("api_request_error", ApiFailed)
        finished: Hook[ApiReceived, None] = Hook("post_api_request", ApiReceived)
        started: Hook[ApiSending, None] = Hook("pre_api_request", ApiSending)


class review:
    before_start: Hook[BackgroundReview, SkipSkills | None] = Hook(
        "pre_background_review", BackgroundReview, (SkipSkills,)
    )


class session:
    close: Hook[SessionClosing, Notice | None] = Hook(
        "on_session_finalize", SessionClosing, (Notice,)
    )
    compacted: Hook[Compacted, None] = Hook("post_compaction", Compacted)
    deleted: Hook[SessionsDeleted, None] = Hook("on_session_delete", SessionsDeleted)
    opened: Hook[SessionOpened, None] = Hook("on_session_open", SessionOpened)
    reset: Hook[SessionReset, None] = Hook("on_session_reset", SessionReset)
    started: Hook[SessionStarted, None] = Hook("on_session_start", SessionStarted)

    class prompt:
        opened: Hook[PromptOpened, None] = Hook("on_session_prompt", PromptOpened)
        settled: Hook[PromptSettled, None] = Hook(
            "on_session_prompt_settled", PromptSettled
        )


class skill:
    lifecycle: Hook[SkillChanged, None] = Hook("on_skill_lifecycle", SkillChanged)


class stream:
    delta: Hook[StreamDelta, None] = Hook("on_stream_delta", StreamDelta)
    ended: Hook[StreamEnded, None] = Hook("on_stream_end", StreamEnded)
    started: Hook[StreamStarted, None] = Hook("on_stream_start", StreamStarted)


class subagent:
    started: Hook[ChildRequested, None] = Hook("subagent_start", ChildRequested)
    stopped: Hook[ChildFinished, None] = Hook("subagent_stop", ChildFinished)


class terminal:
    transform_output: Hook[TerminalOutput, ReplaceOutput | None] = Hook(
        "transform_terminal_output", TerminalOutput, (ReplaceOutput,), "transform"
    )


class tool:
    before_call: Hook[ToolProposed, ToolDecision | None] = Hook(
        "pre_tool_call", ToolProposed, (ToolBlock, RequestApproval), "decide"
    )
    edit_args: Hook[ToolProposed, ModifyArgs | None] = Hook(
        "pre_tool_call", ToolProposed, (ModifyArgs,), "edit"
    )
    finished: Hook[ToolFinished, None] = Hook("post_tool_call", ToolFinished)
    started: Hook[ToolStarted, None] = Hook("on_tool_start", ToolStarted)
    transform_result: Hook[ToolResultReady, ReplaceResult | None] = Hook(
        "transform_tool_result", ToolResultReady, (ReplaceResult,), "transform"
    )


class transcription:
    before_start: Hook[Transcribing, TranscriptionOverrides | None] = Hook(
        "pre_transcription", Transcribing, (TranscriptionOverrides,)
    )


class turn:
    before_start: Hook[TurnInput, TurnAction | None] = Hook(
        "pre_llm_call", TurnInput, (BlockTurn, AddContext)
    )
    before_verify: Hook[VerifyStop, ContinueTurn | None] = Hook(
        "pre_verify", VerifyStop, (ContinueTurn,)
    )
    end: Hook[TurnEnded, None] = Hook("on_session_end", TurnEnded)
    interim_message: Hook[InterimMessage, None] = Hook(
        "on_interim_message", InterimMessage
    )
    interrupted: Hook[LoopStopped, None] = Hook("agent_loop_stopped", LoopStopped)
    reply_ready: Hook[TurnReply, None] = Hook("post_llm_call", TurnReply)


_BY_PHASE: dict[tuple[str, str], Hook[Any, Any]] = {
    (hook.name, hook.phase): hook
    for hook in (
        approval.requested,
        approval.resolved,
        command.before_dispatch,
        curator.finished,
        gateway.admitted,
        gateway.before_dispatch,
        gateway.platform_event,
        gateway.room.member_activity,
        input.requested,
        input.resolved,
        kanban.dispatch.tick,
        kanban.task.blocked,
        kanban.task.claimed,
        kanban.task.completed,
        kanban.task.updated,
        kanban.worker.claim_reclaimed,
        kanban.worker.exited,
        kanban.worker.spawned,
        model.auxiliary.finished,
        model.auxiliary.started,
        model.classify_error,
        model.output,
        model.request.failed,
        model.request.finished,
        model.request.started,
        review.before_start,
        session.close,
        session.compacted,
        session.deleted,
        session.opened,
        session.prompt.opened,
        session.prompt.settled,
        session.reset,
        session.started,
        skill.lifecycle,
        stream.delta,
        stream.ended,
        stream.started,
        subagent.started,
        subagent.stopped,
        terminal.transform_output,
        tool.before_call,
        tool.edit_args,
        tool.finished,
        tool.started,
        tool.transform_result,
        transcription.before_start,
        turn.before_start,
        turn.before_verify,
        turn.end,
        turn.interim_message,
        turn.interrupted,
        turn.reply_ready,
    )
}


def descriptor(name: str, phase: str) -> Hook:
    """Resolve a registered subscription against the host's own event definitions."""
    return _BY_PHASE[name, phase]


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


def lower(token, result):
    if result is None:
        return None
    if type(result) not in token.actions:
        raise InvalidResult(f"{token.name}: wrong action")
    if token is model.output:
        if not result:
            raise InvalidResult("return None to leave a reply unchanged")
        return result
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
        case ReplaceOutput(text) | ReplaceResult(text):
            return text
        case SkipSkills():
            return {"action": "skip_skills"}
        case Skip():
            return {"action": "skip", **args}
        case RewriteText():
            return {"action": "rewrite", **args}
        case Allow():
            return {"action": "allow"}
        case Handled():
            return {"action": "handled", **args}
        case Notice(text):
            return {"message": text}
        case Classification() | TranscriptionOverrides():
            return args
    raise InvalidResult("missing action lowerer")


_HINTS = {"retryable", "should_compress", "should_rotate_credential", "should_fallback"}
