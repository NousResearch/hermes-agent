"""Typed subscription targets and their public snapshots and answers."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import Generic, Literal, TypeGuard, TypeVar

from .projection import project, thaw
from .ids import (
    ApiRequestId,
    ConversationId,
    MemberId,
    PluginId,
    RequestId,
    RoomId,
    SenderId,
    SessionId,
    SessionKey,
    SubagentId,
    TaskId,
    ThreadId,
    ToolCallId,
    TurnId,
)
from .projection import (
    Arguments,
    Event,
    InputJson,
    Json,
)
from .snapshots import (
    ApiFailed,
    ApiReceived,
    ApiSending,
    Attempt,
    Aux,
    AuxFinished,
    AuxSending,
    BackgroundReview,
    Call,
    Child,
    ChildFinished,
    ChildRequested,
    ClassifyFailure,
    Compacted,
    CuratorFinished,
    InterimMessage,
    InterruptedCleanup,
    ModelOutput,
    CloseReason,
    SessionClosing,
    SessionOpened,
    SessionReset,
    SessionStarted,
    SessionsDeleted,
    SkillChanged,
    Stream,
    StreamDelta,
    StreamEnded,
    StreamStarted,
    SteerDrained,
    TerminalOutput,
    ToolFinished,
    ToolProposed,
    ToolResultReady,
    ToolStarted,
    TracedCall,
    Turn,
    TurnEnded,
    TurnInput,
    TurnReply,
    VerifyStop,
)
from .messaging import (
    Admitted,
    Approval,
    ApprovalReported,
    ApprovalRequested,
    ClarifyQuestion,
    CommandSeen,
    HumanWaitEnded,
    HumanWaitStarted,
    Inbound,
    LoopStopped,
    OutboundText,
    PlatformEvent,
    Prompt,
    PromptOpened,
    PromptSettled,
    RoomActivity,
    Transcribing,
    Wait,
)
from .jobs import (
    DispatchTick,
    Job,
    StaleClaim,
    TaskBlocked,
    TaskClaimed,
    TaskCompleted,
    TaskUpdated,
    WorkerExited,
    WorkerSpawned,
)
from .actions import (
    AddContext,
    Allow,
    BlockText,
    BlockTurn,
    Classification,
    ContinueTurn,
    FailoverReason,
    GatewayAction,
    Handled,
    ModifyArgs,
    Notice,
    OutboundTextAction,
    ReplaceOutput,
    ReplaceResult,
    RequestApproval,
    RewriteText,
    Skip,
    SkipSkills,
    ToolBlock,
    ToolDecision,
    TranscriptionOverrides,
    TurnAction,
)

__all__ = [
    "AddContext",
    "Admitted",
    "Allow",
    "ApiFailed",
    "ApiReceived",
    "ApiRequestId",
    "ApiSending",
    "Approval",
    "ApprovalReported",
    "ApprovalRequested",
    "Arguments",
    "Attempt",
    "Aux",
    "AuxFinished",
    "AuxSending",
    "BackgroundReview",
    "BlockText",
    "BlockTurn",
    "Call",
    "Child",
    "ChildFinished",
    "ChildRequested",
    "ClarifyQuestion",
    "Classification",
    "ClassifyFailure",
    "CloseReason",
    "CommandSeen",
    "Compacted",
    "ContinueTurn",
    "ConversationId",
    "CuratorFinished",
    "DispatchTick",
    "Event",
    "FailoverReason",
    "GatewayAction",
    "Handled",
    "Hook",
    "HumanWaitEnded",
    "HumanWaitStarted",
    "Inbound",
    "InputJson",
    "InterimMessage",
    "InterruptedCleanup",
    "InvalidResult",
    "Job",
    "Json",
    "LoopStopped",
    "MemberId",
    "ModelOutput",
    "ModifyArgs",
    "Notice",
    "OutboundText",
    "OutboundTextAction",
    "OutputHook",
    "PlatformEvent",
    "PluginId",
    "Prompt",
    "PromptOpened",
    "PromptSettled",
    "ReplaceOutput",
    "ReplaceResult",
    "RequestApproval",
    "RequestId",
    "RewriteText",
    "RoomActivity",
    "RoomId",
    "SenderId",
    "SessionClosing",
    "SessionId",
    "SessionKey",
    "SessionOpened",
    "SessionReset",
    "SessionStarted",
    "SessionsDeleted",
    "SkillChanged",
    "Skip",
    "SkipSkills",
    "StaleClaim",
    "SteerDrained",
    "Stream",
    "StreamDelta",
    "StreamEnded",
    "StreamStarted",
    "SubagentId",
    "TaskBlocked",
    "TaskClaimed",
    "TaskCompleted",
    "TaskId",
    "TaskUpdated",
    "TerminalOutput",
    "ThreadId",
    "ToolBlock",
    "ToolCallId",
    "ToolDecision",
    "ToolFinished",
    "ToolProposed",
    "ToolResultReady",
    "ToolStarted",
    "TracedCall",
    "Transcribing",
    "TranscriptionOverrides",
    "Turn",
    "TurnAction",
    "TurnEnded",
    "TurnId",
    "TurnInput",
    "TurnReply",
    "VerifyStop",
    "Wait",
    "WorkerExited",
    "WorkerSpawned",
    "approval",
    "command",
    "curator",
    "gateway",
    "input",
    "kanban",
    "model",
    "review",
    "session",
    "skill",
    "stream",
    "subagent",
    "terminal",
    "tool",
    "transcription",
    "turn",
]

_E_co = TypeVar("_E_co", covariant=True)
_R_co = TypeVar("_R_co", covariant=True)


@dataclass(frozen=True, slots=True)
class Hook(Generic[_E_co, _R_co]):
    """A typed subscription target. The native hook name belongs in the published manifest."""

    name: str
    event: type[_E_co]
    actions: tuple[type, ...] = ()
    phase: Literal["observe", "transform", "edit", "decide"] = "observe"

    def snapshot(self, payload: dict[str, object]) -> _E_co:
        """Build the typed event from the host's native hook payload."""
        if self.event is ModelOutput:
            def text(key: str) -> str:
                value = payload[key] if key == "response_text" else payload.get(key) or ""
                if not isinstance(value, str):
                    raise TypeError(f"Expected text for {key}")
                return str.__str__(value)

            turn = payload.get("turn_id")
            if turn is not None and not isinstance(turn, str):
                raise TypeError("Expected a string turn ID")
            return self.event(
                text("response_text"), text("session_id"), text("model"), text("platform"),
                str.__str__(turn) if turn is not None else None,
            )
        event = self._event_type(payload)
        if not issubclass(event, Event):
            raise TypeError("Expected an event snapshot")
        value = project(event, payload)
        if not self._accepts(value):
            raise TypeError("Unexpected snapshot type")
        return value

    def _accepts(self, value: object) -> TypeGuard[_E_co]:
        return isinstance(value, self.event)

    def _event_type(self, payload: dict[str, object]) -> type:
        present = payload.get("present", payload)
        if (
            self.event is TurnEnded
            and payload.get("interrupted") is True
            and not payload.get("turn_id")
            and isinstance(present, (Mapping, set, frozenset, tuple, list))
            and "turn_exit_reason" not in present
        ):
            return InterruptedCleanup
        return self.event

    def restore(self, data: dict[str, object]) -> _E_co:
        """Rebuild a detached event after transport, preserving absence and empty IDs."""
        return self._event_type(data)(**data)


class OutputHook(Hook[ModelOutput, str | None]):
    """A nonempty reply replaces the text seen by the next subscriber."""


class approval:
    """Approval prompts and their outcomes."""

    requested: Hook[ApprovalRequested, None] = Hook(
        "pre_approval_request", ApprovalRequested
    )
    """Fires before Hermes asks for an approval decision, including smart decisions made without a person."""
    resolved: Hook[ApprovalReported, None] = Hook(
        "post_approval_response", ApprovalReported
    )
    """Fires after an approval is decided, times out, is withdrawn or cannot be delivered."""


class command:
    """Slash commands."""

    before_dispatch: Hook[CommandSeen, None] = Hook("pre_command", CommandSeen)
    """Fires before the handler of a recognized slash command runs. Commands that act on a running gateway
    turn, such as `/stop`, are not reported.
    """


class curator:
    """Skill curator runs."""

    finished: Hook[CuratorFinished, None] = Hook("post_curator_run", CuratorFinished)
    """Fires after a curator pass writes its report."""


class gateway:
    """Messages and events from messaging platforms."""

    admitted: Hook[Admitted, Handled | None] = Hook(
        "post_gateway_admission", Admitted, (Handled,)
    )
    """Fires once per authorized message before its agent turn. Return `Handled` to skip the turn."""
    before_dispatch: Hook[Inbound, GatewayAction | None] = Hook(
        "pre_gateway_dispatch", Inbound, (Skip, RewriteText, Allow)
    )
    """Fires once per incoming message before it is admitted. Return `Skip`, `RewriteText` or `Allow`."""
    before_text_send: Hook[OutboundText, OutboundTextAction | None] = Hook(
        "pre_gateway_text_send", OutboundText, (BlockText, RewriteText, Allow)
    )
    """Fires immediately before final outbound text delivery. Return `BlockText`, `RewriteText` or `Allow`."""
    platform_event: Hook[PlatformEvent, None] = Hook(
        "gateway_platform_event", PlatformEvent
    )
    """Fires for an authorized platform event other than a message, such as a reaction or an edit."""

    class room:
        member_activity: Hook[RoomActivity, None] = Hook(
            "on_room_member_activity", RoomActivity
        )
        """Fires for tool, approval, text and error activity while a Group Chat member's turn runs."""


class input:
    """Waits for a person to type or choose something."""

    requested: Hook[HumanWaitStarted, None] = Hook(
        "on_human_input_request", HumanWaitStarted
    )
    """Fires before Hermes blocks on a person: a sudo password, a clarify question or an approval."""
    resolved: Hook[HumanWaitEnded, None] = Hook(
        "on_human_input_resolved", HumanWaitEnded
    )
    """Fires once when that wait ends, with the same `request_id` and its `outcome`."""


class kanban:
    """Kanban dispatch, tasks and workers."""

    class dispatch:
        tick: Hook[DispatchTick, None] = Hook("on_kanban_dispatch_tick", DispatchTick)
        """Fires once per dispatcher tick after the dispatch lock is released, including idle ticks."""

    class task:
        blocked: Hook[TaskBlocked, None] = Hook("kanban_task_blocked", TaskBlocked)
        """Fires after a task is committed as blocked."""
        claimed: Hook[TaskClaimed, None] = Hook("kanban_task_claimed", TaskClaimed)
        """Fires in the dispatcher after a claim commits and before the worker starts."""
        completed: Hook[TaskCompleted, None] = Hook(
            "kanban_task_completed", TaskCompleted
        )
        """Fires after a task completes, usually in the worker process."""
        updated: Hook[TaskUpdated, None] = Hook("on_kanban_task_updated", TaskUpdated)
        """Fires after a task field changes outside claim, complete and block. Carries field names, not values."""

    class worker:
        claim_reclaimed: Hook[StaleClaim, None] = Hook(
            "on_kanban_worker_stale_claim", StaleClaim
        )
        """Fires after the dispatcher reclaims a task whose claim expired."""
        exited: Hook[WorkerExited, None] = Hook("on_kanban_worker_exited", WorkerExited)
        """Fires after the dispatcher reclaims a task whose worker process is gone."""
        spawned: Hook[WorkerSpawned, None] = Hook(
            "on_kanban_worker_spawned", WorkerSpawned
        )
        """Fires after a worker starts and its process ID is saved. Keep the handler fast: it runs under the
        dispatch lock.
        """


class model:
    """Model requests, errors and replies."""

    classify_error: Hook[ClassifyFailure, Classification | None] = Hook(
        "transform_api_error_classification", ClassifyFailure, (Classification,)
    )
    """Fires once per failed model call before Hermes classifies it. The first valid `Classification` wins."""
    output = OutputHook("transform_llm_output", ModelOutput, (str,), "transform")
    """Fires once per turn with the final reply, before Hermes stores it. Return text to replace it; pass
    `hold_stream=True` to rewrite before delivery.
    """

    class auxiliary:
        finished: Hook[AuxFinished, None] = Hook("post_auxiliary_call", AuxFinished)
        """Fires when an auxiliary model attempt returns or raises."""
        started: Hook[AuxSending, None] = Hook("pre_auxiliary_call", AuxSending)
        """Fires before each attempt of a side-task model call, such as titling, compression or vision."""

    class request:
        failed: Hook[ApiFailed, None] = Hook("api_request_error", ApiFailed)
        """Fires when a provider attempt in the main turn fails."""
        finished: Hook[ApiReceived, None] = Hook("post_api_request", ApiReceived)
        """Fires after a provider response in the main turn is received and normalized."""
        started: Hook[ApiSending, None] = Hook("pre_api_request", ApiSending)
        """Fires before each provider attempt in the main turn. A turn that calls tools makes several."""


class review:
    """Automatic memory and skill reviews."""

    before_start: Hook[BackgroundReview, SkipSkills | None] = Hook(
        "pre_background_review", BackgroundReview, (SkipSkills,)
    )
    """Fires before an automatic background review sends its first request. Return `SkipSkills` to drop its
    skill work.
    """


class session:
    """Conversation lifecycle."""

    close: Hook[SessionClosing, Notice | None] = Hook(
        "on_session_finalize", SessionClosing, (Notice,)
    )
    """Fires when Hermes tears down a whole conversation. Return `Notice` to show the user a message."""
    compacted: Hook[Compacted, None] = Hook("post_compaction", Compacted)
    """Fires once after each committed compaction."""
    deleted: Hook[SessionsDeleted, None] = Hook("on_session_delete", SessionsDeleted)
    """Fires after a session is deleted or deliberately archived."""
    opened: Hook[SessionOpened, None] = Hook("on_session_open", SessionOpened)
    """Fires when a client creates a local session or reopens a stored one, before any turn."""
    reset: Hook[SessionReset, None] = Hook("on_session_reset", SessionReset)
    """Fires when a chat switches to a new session, such as after `/new`."""
    started: Hook[SessionStarted, None] = Hook("on_session_start", SessionStarted)
    """Fires during the first turn of a new session, never when one is reopened."""

    class prompt:
        opened: Hook[PromptOpened, None] = Hook("on_session_prompt", PromptOpened)
        """Fires when a session opens a prompt for its viewers, with the ID that answers it."""
        settled: Hook[PromptSettled, None] = Hook(
            "on_session_prompt_settled", PromptSettled
        )
        """Fires once when that prompt is answered, times out or is withdrawn. Never carries the answer."""


class skill:
    """Skill usage."""

    lifecycle: Hook[SkillChanged, None] = Hook("on_skill_lifecycle", SkillChanged)
    """Fires after Hermes records a change in a skill's usage state."""


class stream:
    """Streaming model output. Slow handlers lose their oldest events instead of delaying the stream."""

    delta: Hook[StreamDelta, None] = Hook("on_stream_delta", StreamDelta)
    """Fires for each streamed piece of text. Reasoning pieces need `plugins.stream_reasoning_deltas`."""
    ended: Hook[StreamEnded, None] = Hook("on_stream_end", StreamEnded)
    """Fires when a streamed response finishes or fails, with its full text."""
    started: Hook[StreamStarted, None] = Hook("on_stream_start", StreamStarted)
    """Fires when a streamed response begins."""


class subagent:
    """Delegated child agents."""

    started: Hook[ChildRequested, None] = Hook("subagent_start", ChildRequested)
    """Fires once per child after it is built and before it runs."""
    stopped: Hook[ChildFinished, None] = Hook("subagent_stop", ChildFinished)
    """Fires once per child after it finishes, with its summary and status."""


class terminal:
    """Terminal output."""

    transform_output: Hook[TerminalOutput, ReplaceOutput | None] = Hook(
        "transform_terminal_output", TerminalOutput, (ReplaceOutput,), "transform"
    )
    """Fires on captured command output before secret redaction and the final size limit. Return
    `ReplaceOutput` to change it.
    """


class tool:
    """Tool calls, from proposal to result."""

    observe_call: Hook[ToolProposed, None] = Hook("pre_tool_call", ToolProposed)
    """Fires for each proposed tool call. Observes only and never vetoes the call."""
    before_call: Hook[ToolProposed, ToolDecision | None] = Hook(
        "pre_tool_call", ToolProposed, (ToolBlock, RequestApproval), "decide"
    )
    """Fires after argument edits and validation. Return `ToolBlock` or `RequestApproval` to stop or gate the call."""
    edit_args: Hook[ToolProposed, ModifyArgs | None] = Hook(
        "pre_tool_call", ToolProposed, (ModifyArgs,), "edit"
    )
    """Fires before validation. Return `ModifyArgs` to patch individual arguments."""
    finished: Hook[ToolFinished, None] = Hook("post_tool_call", ToolFinished)
    """Fires after a tool call returns, fails or is blocked."""
    started: Hook[ToolStarted, None] = Hook("on_tool_start", ToolStarted)
    """Fires after checks and approvals pass, immediately before the tool runs."""
    transform_result: Hook[ToolResultReady, ReplaceResult | None] = Hook(
        "transform_tool_result", ToolResultReady, (ReplaceResult,), "transform"
    )
    """Fires before a tool result joins the conversation. Return `ReplaceResult` to change it."""


class transcription:
    """Speech-to-text requests."""

    before_start: Hook[Transcribing, TranscriptionOverrides | None] = Hook(
        "pre_transcription", Transcribing, (TranscriptionOverrides,)
    )
    """Fires after the speech provider is chosen and before it runs. Return `TranscriptionOverrides` to
    adjust the request.
    """


class turn:
    """One user message and the agent's work on it."""

    before_start: Hook[TurnInput, TurnAction | None] = Hook(
        "pre_llm_call", TurnInput, (BlockTurn, AddContext)
    )
    """Fires once per turn before the first model request. Return `AddContext` or `BlockTurn`."""
    before_verify: Hook[VerifyStop, ContinueTurn | None] = Hook(
        "pre_verify", VerifyStop, (ContinueTurn,)
    )
    """Fires when a turn that edited code is about to finish. Return `ContinueTurn` to keep it working."""
    end: Hook[TurnEnded, None] = Hook("on_session_end", TurnEnded)
    """Fires when a turn ends, whatever the outcome. Use it for per-turn cleanup."""
    interim_message: Hook[InterimMessage, None] = Hook(
        "on_interim_message", InterimMessage
    )
    """Fires when the assistant shows text mid-turn, before the final reply."""
    interrupted: Hook[LoopStopped, None] = Hook("agent_loop_stopped", LoopStopped)
    """Fires when a running turn is interrupted by `/stop`, `/new` or a client's stop button."""
    reply_ready: Hook[TurnReply, None] = Hook("post_llm_call", TurnReply)
    """Fires after a successful turn has its final reply."""
    steer_drained: Hook[SteerDrained, None] = Hook("on_steer_drained", SteerDrained)
    """Fires when the running turn takes in queued `/steer` text."""


_BY_PHASE: Mapping[tuple[str, str], Hook[object, object]] = MappingProxyType({
    (hook.name, hook.phase): hook
    for hook in (
        approval.requested,
        approval.resolved,
        command.before_dispatch,
        curator.finished,
        gateway.admitted,
        gateway.before_dispatch,
        gateway.before_text_send,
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
        tool.observe_call,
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
        turn.steer_drained,
    )
})


def descriptor(name: str, phase: str) -> Hook[object, object]:
    """Resolve a registered subscription against the host's own event definitions."""
    return _BY_PHASE[name, phase]


class InvalidResult(TypeError):
    """Invalid SDK result; never include the supplied value in diagnostics."""


def _action_fields(token: Hook[object, object], result: object) -> dict[str, object]:
    if not is_dataclass(result) or isinstance(result, type):
        raise InvalidResult("expected an action record")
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


def lower(token: Hook[object, object], result: object) -> str | dict[str, object] | None:
    if result is None:
        return None
    if type(result) not in token.actions:
        raise InvalidResult(f"{token.name}: wrong action")
    if token is model.output:
        if not isinstance(result, str) or not result:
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
        case BlockText():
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


_HINTS = frozenset(("retryable", "should_compress", "should_rotate_credential", "should_fallback"))
