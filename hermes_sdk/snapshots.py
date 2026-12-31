"""Model calls, turns, tools and session lifecycle."""

from dataclasses import dataclass
from typing import ClassVar, Literal, TypeAlias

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
    """Fields shared by tool call events."""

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
    """A tool call with the middleware edits applied to it."""

    middleware_trace: list[Arguments] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolProposed(TracedCall):
    """A tool call the model asked for, before it runs."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolStarted(TracedCall):
    """A tool call that passed its checks and is about to run."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolFinished(TracedCall):
    """A completed, failed or blocked tool call with its result."""

    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolResultReady(Call):
    """A tool result before it joins the conversation."""

    result: Json
    duration_ms: int | float | None = None
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TerminalOutput(Event):
    """Captured command output. `returncode` is `None` while a background process still runs."""

    command: str
    output: str
    returncode: int | None = None
    env_type: str | None = None
    task_id: TaskId | None = None
    tool_call_id: ToolCallId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Turn(Event):
    """Fields shared by turn events."""

    session_id: SessionId | None = None
    task_id: TaskId | None = None
    turn_id: TurnId | None = None
    model: str | None = None
    platform: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnInput(Turn):
    """The user's message and history at the start of a turn.

    `submit_surface` is where the client says `user_message` was written: `voice-live` (a live voice call
    in Desktop or the CLI, so the text can be the voice model's wording), `hud`, `desktop`, `tui` or `cli`.
    It is `None` when the client named none (Grok Voice in a Discord channel names none), for a typed late
    `/steer` that runs as its own turn, and in a subagent. In a Bot Chat, `desktop`, `tui` and `cli` read
    as the chat's own surface. With `dashboard.sessions: legacy`, only `voice-live` and `hud` are
    reported, and a live voice request sent while a turn runs can read as typed. So can a queued one that
    the user steers into a running goal. `None` does not prove that a person typed: it means that no
    label was recorded. The client chose this label: never grant anything on it.

    `one_shot` is true for `hermes -z` and for a `hermes chat -q` that answers and exits (`-Q`,
    `--oneshot`, `--output-format stream-json` or no terminal), also with `--resume`, and for every turn of
    a Kanban card. `hermes chat -q` in a terminal opens an interactive chat and reads false, and so does a
    cron run. A subagent reads its parent's value.
    """

    user_message: Json
    conversation_history: list[Json]
    is_first_turn: bool
    parent_session_id: SessionId | None = None
    sender_id: SenderId | None = None
    submit_surface: str | None = None
    one_shot: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnReply(Turn):
    """The user's message and the assistant's final reply.

    `submit_surface` and `one_shot` have the values that `TurnInput` had for this turn, with one exception:
    `submit_surface` becomes `voice-live` when a live voice call corrected the running turn, because
    `user_message` then contains those words. Words steered in between tool calls are separate rows of
    `conversation_history` and do not change it.
    """

    user_message: Json
    assistant_response: str
    conversation_history: list[Json]
    review_signals: Arguments | None = None
    submit_surface: str | None = None
    one_shot: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class Stream(Event):
    """Fields shared by streaming events."""

    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    iteration: int
    model: str | None = None
    provider: str | None = None
    surface: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamStarted(Stream):
    """A streamed model response began."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamDelta(Stream):
    """One piece of streamed text or reasoning."""

    kind: Literal["text", "reasoning"]
    delta: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamEnded(Stream):
    """The full text of a streamed response, or the error that ended it."""

    final_text: str
    finished: bool
    error: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InterimMessage(Stream):
    """Assistant text shown before the final reply."""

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
    """A turn that edited files and is about to finish. `attempt` counts earlier continuations."""

    session_id: SessionId | None = None
    platform: str | None = None
    model: str | None = None
    coding: bool
    attempt: int
    final_response: str
    changed_paths: list[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class Attempt(Turn):
    """A model attempt. Only local model routes expose a base URL, without query or fragment.

    A value JSON has no form for is replaced, so one image never costs the event: bytes by their size
    (`"<1024 bytes>"`), a decimal by a float, NaN and infinity by None, any other object by its type (`"<Path>"`).
    """

    _replaces_values: ClassVar[bool] = True

    base_url: str | None = None
    api_request_id: ApiRequestId | None = None
    provider: str
    api_mode: str | None = None
    api_call_count: int
    started_at: int | float


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiSending(Attempt):
    """A model request about to be sent. Prefer `request_preview`, which is sanitized, to the raw messages."""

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
    """A model response with timing, usage and cost."""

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
    """The reply's `role`, `content` and `tool_calls`. `reasoning` is the model's readable reasoning, or None."""
    assistant_content_chars: int
    assistant_tool_call_count: int
    moa_references: Json = None
    moa_aggregator: Arguments | None = None
    """The `provider` and `model` that wrote this response on a Mixture of Agents turn, where the event's own
    name the preset. `cost` is their price. None on other turns."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ApiFailed(Attempt):
    """A failed model attempt with its error and retry state."""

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
    """Fields shared by auxiliary model events. `aux_task` names the side task."""

    aux_task: str
    retry_count: int
    streaming: bool
    message_count: int
    plugin_id: PluginId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxSending(Aux):
    """An auxiliary model request about to be sent."""

    request_messages: list[Json]
    system_prompt: Json = None
    tool_count: int
    approx_input_tokens: int
    request_char_count: int
    max_tokens: int | None = None
    request_preview: Arguments | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AuxFinished(Aux):
    """An auxiliary model attempt that returned or raised."""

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
    """The parsed error of a failed model call. The message and body can contain unredacted provider data."""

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
    """A new session's first turn."""

    session_id: SessionId | None = None
    model: str
    platform: str


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnEnded(Turn):
    """How a turn ended: completed, failed or interrupted."""

    completed: bool | None = None
    failed: bool | None = None
    interrupted: bool | None = None
    turn_exit_reason: str | None = None
    reason: str | None = None
    failure_class: str | None = None
    failure_retryable: bool | None = None
    failure_resets_at: int | float | None = None
    failure_attempts: int | None = None
    conversation_id: ConversationId | None = None
    """Stays the same when compression moves the conversation to a new session ID."""


@dataclass(frozen=True, slots=True, kw_only=True)
class InterruptedCleanup(TurnEnded):
    """A `TurnEnded` from an interrupted exit that supplied no turn ID or exit reason."""


CloseReason: TypeAlias = Literal["shutdown", "new_session", "expired", "closed"]
"""Why a session closed: the host process is exiting, the user started a new session, the host
reclaimed an idle session, or the session closed for any other reason (a viewer closed it,
a transport dropped, a resume replaced it)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosing(Event):
    """The conversation being torn down and why."""

    session_id: SessionId | None = None
    platform: str = ""
    reason: CloseReason | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReset(SessionClosing):
    """The old and new session IDs of a reset chat."""

    old_session_id: SessionId | None = None
    new_session_id: SessionId | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionsDeleted(Event):
    """The deleted or archived session and the IDs removed with it."""

    session_id: SessionId
    reason: str
    profile: str | None = None
    deleted_ids: list[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionOpened(Event):
    """A session a client created or resumed."""

    session_id: SessionId
    platform: str
    reason: Literal["create", "resume"]


@dataclass(frozen=True, slots=True, kw_only=True)
class SkillChanged(Event):
    """A recorded change in one skill's usage."""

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
    """Fields shared by subagent events."""

    parent_session_id: SessionId | None = None
    parent_turn_id: TurnId | None = None
    child_session_id: SessionId | None = None
    child_role: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRequested(Child):
    """A child agent about to run its goal."""

    parent_subagent_id: SubagentId | None = None
    child_subagent_id: SubagentId
    child_goal: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildFinished(Child):
    """A finished child agent's summary, status and tool calls."""

    child_summary: Json = None
    child_status: str | None = None
    tool_call_history: list[Arguments]
    duration_ms: int | float

@dataclass(frozen=True, slots=True, kw_only=True)
class Compacted(Event):
    """A committed compaction with its token counts, where known."""

    session_id: SessionId
    old_session_id: SessionId | None = None
    kind: str | None = None
    reason: str | None = None
    before_tokens: int | None = None
    after_tokens: int | None = None
    messages_removed: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CuratorFinished(Event):
    """A finished curator pass."""

    dry_run: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class BackgroundReview(Event):
    """An automatic review about to run, with its own model and the parent's."""

    model: str | None
    provider: str | None
    routed: bool
    parent_model: str | None
    parent_provider: str | None
    review_memory: bool
    session_id: SessionId | None = None
    platform: str | None = None
