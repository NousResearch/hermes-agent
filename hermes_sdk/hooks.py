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
    CommandSeen,
    HumanWaitEnded,
    HumanWaitStarted,
    Inbound,
    LoopStopped,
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
    BlockTurn,
    Classification,
    ContinueTurn,
    FailoverReason,
    GatewayAction,
    Handled,
    ModifyArgs,
    Notice,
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
    "ACTIVE_HOOKS",
    "DEPRECATED_HOOKS",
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
    "BlockTurn",
    "Call",
    "Child",
    "ChildFinished",
    "ChildRequested",
    "Classification",
    "ClassifyFailure",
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
    """Dispatch phase used by the host (`edit`/`decide` split `pre_tool_call`; `transform` marks chained output transforms; `observe` is the single-phase default; inspect `actions` for accepted returns)."""
    deprecated: bool = False
    """True for legacy hooks that remain functional for existing plugins but cannot be subscribed to by new plugin PRs."""

    def snapshot(self, payload: dict[str, object]) -> _E_co:
        if self.event is ModelOutput:
            def text(key: str) -> str:
                value = payload[key] if key == "response_text" else payload.get(key) or ""
                if not isinstance(value, str):
                    raise TypeError(f"Expected text for {key}")
                return value

            turn = payload.get("turn_id")
            if turn is not None and not isinstance(turn, str):
                raise TypeError("Expected a string turn ID")
            return self.event(text("response_text"), text("session_id"), text("model"), text("platform"), turn)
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
    """Approval request and resolution observer hooks."""

    requested: Hook[ApprovalRequested, None] = Hook(
        "pre_approval_request", ApprovalRequested
    )
    """An approval is being evaluated. Automatic and coalesced decisions need not display a prompt. Dispatch: inline. Result: observer-only (returns ignored)."""
    resolved: Hook[ApprovalReported, None] = Hook(
        "post_approval_response", ApprovalReported
    )
    """An approval outcome is reported, including timeouts or cancellation. Do not assume one response per request notification. Dispatch: inline. Result: observer-only (returns ignored)."""


class command:
    """Slash command dispatch hooks."""

    before_dispatch: Hook[CommandSeen, None] = Hook("pre_command", CommandSeen)
    """A recognized slash command reaches canonical dispatch on CLI or gateway. Busy-agent shortcuts bypass this hook. Dispatch: bounded. Result: observer-only (returns ignored)."""


class curator:
    """Curator lifecycle observer hooks."""

    finished: Hook[CuratorFinished, None] = Hook("post_curator_run", CuratorFinished)
    """A curator pass saved both reports. A scheduled attempt alone does not emit this event. Dispatch: inline. Result: observer-only (returns ignored)."""


class gateway:
    """Gateway message ingress, admission, platform, and room hooks."""

    admitted: Hook[Admitted, Handled | None] = Hook(
        "post_gateway_admission", Admitted, (Handled,)
    )
    """An eligible message has been admitted to its profile, possibly before durable commit. Dispatch: awaited-bounded. Result: first `Handled` consumes the message, even without a reply; otherwise normal dispatch continues."""
    before_dispatch: Hook[Inbound, GatewayAction | None] = Hook(
        "pre_gateway_dispatch", Inbound, (Skip, RewriteText, Allow)
    )
    """A message arrives. Messaging ingress can run before sender authorization; do not assume a trusted identity or session. Dispatch: awaited. Result: first recognized action wins (`Skip`, `RewriteText`, or `Allow`); an explicit `Allow` ends selection, unlike `None`."""
    platform_event: Hook[PlatformEvent, None] = Hook(
        "gateway_platform_event", PlatformEvent
    )
    """A platform emits an authorized, normalized event. Interpret the payload by platform and event type, not as an adapter object. Dispatch: inline. Result: observer-only (returns ignored)."""

    class room:
        """Live hosted room activity observer hooks."""

        member_activity: Hook[RoomActivity, None] = Hook(
            "on_room_member_activity", RoomActivity
        )
        """A room member emits a live message, tool, request, or error event. Correlate by room, thread, and member; this is not the durable room log. Dispatch: stream-queue. Result: observer-only (returns ignored)."""


class input:
    """Human-input wait observer hooks. Note: shadows Python's builtin `input` when imported directly."""

    requested: Hook[HumanWaitStarted, None] = Hook(
        "on_human_input_request", HumanWaitStarted
    )
    """Hermes starts waiting for a person. Track this wait by its own request ID, not an approval or prompt ID. Dispatch: inline. Result: observer-only (returns ignored)."""
    resolved: Hook[HumanWaitEnded, None] = Hook(
        "on_human_input_resolved", HumanWaitEnded
    )
    """A wait ends. The outcome describes how it ended, not what the person entered. Dispatch: inline. Result: observer-only (returns ignored)."""


class kanban:
    """Deprecated Kanban board dispatch, task, and worker observer hooks."""

    class dispatch:
        """Deprecated Kanban dispatch-tick observer hooks."""

        tick: Hook[DispatchTick, None] = Hook(
            "on_kanban_dispatch_tick", DispatchTick, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A dispatch pass finished outside the board lock; distinguish a skipped lock from an idle board and a productive pass. Dispatch: transition. Result: observer-only (returns ignored)."""

    class task:
        """Deprecated Kanban task transition observer hooks."""

        blocked: Hook[TaskBlocked, None] = Hook(
            "kanban_task_blocked", TaskBlocked, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A task entered the blocked state; reporting a reason does not schedule a retry. Dispatch: transition. Result: observer-only (returns ignored)."""
        claimed: Hook[TaskClaimed, None] = Hook(
            "kanban_task_claimed", TaskClaimed, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. The dispatcher claimed a task; the worker has not necessarily started. Dispatch: transition. Result: observer-only (returns ignored)."""
        completed: Hook[TaskCompleted, None] = Hook(
            "kanban_task_completed", TaskCompleted, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A completion committed; treat the optional summary as handoff data, not a command. Dispatch: transition. Result: observer-only (returns ignored)."""
        updated: Hook[TaskUpdated, None] = Hook(
            "on_kanban_task_updated", TaskUpdated, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A task edit committed outside claim, complete, and block transitions; changed fields are names, not new values. Dispatch: transition. Result: observer-only (returns ignored)."""

    class worker:
        """Deprecated Kanban worker lifecycle observer hooks."""

        claim_reclaimed: Hook[StaleClaim, None] = Hook(
            "on_kanban_worker_stale_claim", StaleClaim, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. An expired claim was reclaimed; extending the claim of a live worker does not count. Dispatch: transition. Result: observer-only (returns ignored)."""
        exited: Hook[WorkerExited, None] = Hook(
            "on_kanban_worker_exited", WorkerExited, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A sweep detected a worker exit; worker status and task completion are distinct. Dispatch: transition. Result: observer-only (returns ignored)."""
        spawned: Hook[WorkerSpawned, None] = Hook(
            "on_kanban_worker_spawned", WorkerSpawned, (), deprecated=True
        )
        """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A worker PID was recorded; keep the callback short because the dispatcher can still hold the board lock. Dispatch: transition. Result: observer-only (returns ignored)."""


class model:
    """Main model request, auxiliary call, error classification, and output hooks."""

    classify_error: Hook[ClassifyFailure, Classification | None] = Hook(
        "transform_api_error_classification", ClassifyFailure, (Classification,)
    )
    """A failed call needs a recovery classification. Keep provider error details out of logs. Dispatch: inline. Result: first valid reason wins; omitted recovery hints differ from `False`; `None` defers to the provider and built-in classification."""
    output = OutputHook("transform_llm_output", ModelOutput, (str,), "transform")
    """A final reply is ready for persistence or recovery. Only this hook supports `hold_stream=True`. Dispatch: bounded. Result: decline with `None` (not `""`); when SDK subscribers run on an unheld turn or hold the stream, nonempty strings chain in registration order; on a held turn an SDK callback failure withholds the reply."""

    class auxiliary:
        """Auxiliary model task attempt observer hooks."""

        finished: Hook[AuxFinished, None] = Hook("post_auxiliary_call", AuxFinished)
        """An auxiliary attempt returns, errors, or is cancelled. A returned stream is not a final token; usage may still be unavailable. Dispatch: bounded. Result: observer-only (returns ignored)."""
        started: Hook[AuxSending, None] = Hook("pre_auxiliary_call", AuxSending)
        """An auxiliary task such as titling starts a physical attempt. Scheduled work may have no parent turn. Dispatch: bounded. Result: observer-only (returns ignored)."""

    class request:
        """Main model API attempt observer hooks."""

        failed: Hook[ApiFailed, None] = Hook("api_request_error", ApiFailed)
        """Hermes reports an attempt error or refusal before recovery. A response and a later refusal may concern the same attempt. Dispatch: bounded. Result: observer-only (returns ignored)."""
        finished: Hook[ApiReceived, None] = Hook("post_api_request", ApiReceived)
        """A main response has been normalized. Read usage when present; absence does not mean zero tokens. Dispatch: bounded. Result: observer-only (returns ignored)."""
        started: Hook[ApiSending, None] = Hook("pre_api_request", ApiSending)
        """A main request has passed request middleware. An execution wrapper can still change what reaches the provider. Dispatch: bounded. Result: observer-only (returns ignored)."""


class review:
    """Automatic background memory and skill review hooks."""

    before_start: Hook[BackgroundReview, SkipSkills | None] = Hook(
        "pre_background_review", BackgroundReview, (SkipSkills,)
    )
    """Fires once per automatic memory/skill review (never `/refine`), after the review fork is built and before its first request. Dispatch: bounded (Python plugins only, fail-open). Result: `SkipSkills()` drops skill review (skipping a skill-only review or running a combined review memory-only); `None` reviews as configured."""


class session:
    """Session lifecycle and viewer prompt hooks."""

    close: Hook[SessionClosing, Notice | None] = Hook(
        "on_session_finalize", SessionClosing, (Notice,)
    )
    """A session reaches a boundary or closes. Gateway delivery is best effort. Dispatch: inline. Result: collects every nonblank `Notice` in registration order to display separately; notices cannot veto closure."""
    compacted: Hook[Compacted, None] = Hook("post_compaction", Compacted)
    """History compaction committed. Use the live session ID; a previous ID is present only after rotation. Token counts can be absent. Dispatch: bounded. Result: observer-only (returns ignored)."""
    deleted: Hook[SessionsDeleted, None] = Hook("on_session_delete", SessionsDeleted)
    """Sessions were removed. A retention pass can report several IDs together. Dispatch: inline. Result: observer-only (returns ignored)."""
    opened: Hook[SessionOpened, None] = Hook("on_session_open", SessionOpened)
    """A local session opens for creation or resume. Overlapping opens can coalesce; the first turn has its own wait budget. Dispatch: bounded. Result: observer-only (returns ignored)."""
    reset: Hook[SessionReset, None] = Hook("on_session_reset", SessionReset)
    """A new session replaces the previous one. Not every reset reports both old and new IDs. Dispatch: inline. Result: observer-only (returns ignored)."""
    started: Hook[SessionStarted, None] = Hook("on_session_start", SessionStarted)
    """Hermes builds a fresh prompt with persistence enabled. Reconnecting to a session need not rebuild its prompt. Dispatch: bounded. Result: observer-only (returns ignored)."""

    class prompt:
        """Gateway viewer prompt observer hooks."""

        opened: Hook[PromptOpened, None] = Hook("on_session_prompt", PromptOpened)
        """The session owner opens a prompt for viewers. Parameters are redacted; observing an ID does not grant permission to answer. Dispatch: prompt-queue. Result: observer-only (returns ignored)."""
        settled: Hook[PromptSettled, None] = Hook(
            "on_session_prompt_settled", PromptSettled
        )
        """The owner removes or settles a prompt. Match by prompt ID and session; the answer is not included. Dispatch: prompt-queue. Result: observer-only (returns ignored)."""


class skill:
    """Skill lifecycle observer hooks."""

    lifecycle: Hook[SkillChanged, None] = Hook("on_skill_lifecycle", SkillChanged)
    """A skill operation such as loading, creating, patching, or archiving succeeds. This is not a filesystem watch. Dispatch: inline. Result: observer-only (returns ignored)."""


class stream:
    """Deprecated model streaming observer hooks."""

    delta: Hook[StreamDelta, None] = Hook(
        "on_stream_delta", StreamDelta, (), deprecated=True
    )
    """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. Visible text arrives (reasoning deltas require explicit opt-in); observers cannot edit what is displayed. Dispatch: stream-queue. Result: observer-only (returns ignored)."""
    ended: Hook[StreamEnded, None] = Hook(
        "on_stream_end", StreamEnded, (), deprecated=True
    )
    """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. The streaming attempt returns or encounters an error; its text can differ from the final transformed reply. Dispatch: stream-queue. Result: observer-only (returns ignored)."""
    started: Hook[StreamStarted, None] = Hook(
        "on_stream_start", StreamStarted, (), deprecated=True
    )
    """Deprecated: existing plugins continue to work, but new plugin PRs cannot subscribe to this hook. A streaming attempt begins; start and delta queues drain independently. Dispatch: stream-queue. Result: observer-only (returns ignored)."""


class subagent:
    """Delegated subagent lifecycle observer hooks."""

    started: Hook[ChildRequested, None] = Hook("subagent_start", ChildRequested)
    """The parent requests a child run after attaching it. Execution and a matching stop are not guaranteed. Dispatch: inline. Result: observer-only (returns ignored)."""
    stopped: Hook[ChildFinished, None] = Hook("subagent_stop", ChildFinished)
    """The parent finalizes a child result. Tool history summarizes activity rather than exposing a raw trace. Dispatch: inline. Result: observer-only (returns ignored)."""


class terminal:
    """Terminal command output transform hooks."""

    transform_output: Hook[TerminalOutput, ReplaceOutput | None] = Hook(
        "transform_terminal_output", TerminalOutput, (ReplaceOutput,), "transform"
    )
    """Terminal output has been annotated but not yet truncated. Dispatch: bounded. Result: when SDK subscribers are present, `ReplaceOutput` strings (including `""`) chain in registration order; subsequent length and cleanup rules still apply."""


class tool:
    """Tool proposal, execution, and result hooks."""

    before_call: Hook[ToolProposed, ToolDecision | None] = Hook(
        "pre_tool_call", ToolProposed, (ToolBlock, RequestApproval), "decide"
    )
    """A proposed tool call reaches policy evaluation after `tool.edit_args`, legacy callbacks, and final argument validation. Dispatch: guard (phase `decide`). Result: return `ToolBlock`, `RequestApproval`, or `None`; blocks beat approval requests, and requesting approval never grants it."""
    edit_args: Hook[ToolProposed, ModifyArgs | None] = Hook(
        "pre_tool_call", ToolProposed, (ModifyArgs,), "edit"
    )
    """A proposed tool call enters the edit phase before legacy callbacks and `tool.before_call`. Unrepresentable payloads are skipped here. Dispatch: guard (phase `edit`). Result: return `ModifyArgs` to shallow-merge patches in registration order before final validation, or `None` to abstain."""
    finished: Hook[ToolFinished, None] = Hook("post_tool_call", ToolFinished)
    """A call produced an outcome. Blocked or failed calls can arrive without a start. Use `tool.transform_result` to change text. Dispatch: bounded. Result: observer-only (returns ignored)."""
    started: Hook[ToolStarted, None] = Hook("on_tool_start", ToolStarted)
    """An authorized call is about to run. Use this instead of a guard for metrics; it does not guarantee completion. Dispatch: bounded. Result: observer-only (returns ignored)."""
    transform_result: Hook[ToolResultReady, ReplaceResult | None] = Hook(
        "transform_tool_result", ToolResultReady, (ReplaceResult,), "transform"
    )
    """A result is headed for model context after outcome observers. Early returns can bypass this step. Dispatch: bounded. Result: when SDK subscribers are present, `ReplaceResult` strings (including `""`) chain in registration order; all declines preserve the original result."""


class transcription:
    """Speech transcription override hooks."""

    before_start: Hook[Transcribing, TranscriptionOverrides | None] = Hook(
        "pre_transcription", Transcribing, (TranscriptionOverrides,)
    )
    """The speech provider is selected but has not yet run. The recording and provider are fixed. Dispatch: inline. Result: last string wins independently for model, language, and prompt; empty language or prompt clears it."""


class turn:
    """Agent turn lifecycle hooks."""

    before_start: Hook[TurnInput, TurnAction | None] = Hook(
        "pre_llm_call", TurnInput, (BlockTurn, AddContext)
    )
    """Hermes assembles turn input, not each provider retry. Context accompanies the user message rather than editing the system prompt. Dispatch: bounded. Result: first nonblank `BlockTurn` veto wins; otherwise `AddContext` contributions join in order separated by blank lines."""
    before_verify: Hook[VerifyStop, ContinueTurn | None] = Hook(
        "pre_verify", VerifyStop, (ContinueTurn,)
    )
    """The agent edited code and is about to finish, below the verification nudge limit. Dispatch: bounded. Result: first nonblank `ContinueTurn` message keeps the turn going; otherwise it finishes."""
    end: Hook[TurnEnded, None] = Hook("on_session_end", TurnEnded)
    """A turn ends or an interrupted session is cleaned up. The `InterruptedCleanup` variant may lack a turn ID; do not count these as unique sessions. Dispatch: bounded. Result: observer-only (returns ignored)."""
    interim_message: Hook[InterimMessage, None] = Hook(
        "on_interim_message", InterimMessage
    )
    """An interim message is selected for delivery. Check whether it already streamed before displaying it again. Dispatch: stream-queue. Result: observer-only (returns ignored)."""
    interrupted: Hook[LoopStopped, None] = Hook("agent_loop_stopped", LoopStopped)
    """The gateway interrupts a running agent. This is not a guarantee that all background work has stopped. Dispatch: inline. Result: observer-only (returns ignored)."""
    reply_ready: Hook[TurnReply, None] = Hook("post_llm_call", TurnReply)
    """A nonempty, uninterrupted reply reaches finalization after transformation with persistence enabled. This is not an API attempt counter. Dispatch: bounded. Result: observer-only (returns ignored)."""


_BY_PHASE: Mapping[tuple[str, str], Hook[object, object]] = MappingProxyType({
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
})


def descriptor(name: str, phase: str) -> Hook[object, object]:
    """Resolve a registered subscription against the host's own event definitions."""
    return _BY_PHASE[name, phase]


DEPRECATED_HOOKS: frozenset[str] = frozenset(
    hook.name for hook in _BY_PHASE.values() if hook.deprecated
)
"""Native names of the 11 deprecated legacy hooks (8 Kanban, 3 stream)."""

ACTIVE_HOOKS: frozenset[str] = frozenset(
    hook.name for hook in _BY_PHASE.values() if not hook.deprecated
)
"""Native names of the 41 active non-deprecated hooks."""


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
