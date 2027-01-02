"""Shared method names whose canonical session wire differs from standalone serve.

Reuse upstream authority-only value shapes; these overrides do not widen METHODS.
"""
from typing import Literal

from pydantic import Field, RootModel

from .base import JsonValue, Params, Result
from .common import ApprovalFileDiff, ApprovalJob, CanonicalClientIdentity, ProfileParams, TranscriptMessage, VoiceAside
from .connectors_operation import ConnectionRequestPayload
from .sessions import OpenRequestEntry, TodoState
from .canonical import (AdmissionStatus, CanonicalClientLabel, CanonicalSessionRef, PromptResponseResult,
                        SessionInventoryFields)
from .registry import canonical_method


class CanonicalSessionParams(ProfileParams):
    session_id: str


class CanonicalCreateParams(ProfileParams):
    request_id: str | None = None
    source: Literal['cli', 'tui', 'gui', 'acp', 'tool', 'oneshot'] = 'cli'
    cwd: str | None = None
    # The sessions-row ``cwd`` when it differs from the execution ``cwd`` (the classic CLI records
    # main's stamp: the launch dir, ``""`` = none); ``cwd`` stays where the tools run.
    row_cwd: str | None = None
    # Explicit project id stamped on the new sessions row (row metadata only; never enters policy/prompt).
    project_id: str | None = None
    model: str | None = None
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    toolsets: list[str] | None = None
    reasoning: str | None = None
    max_turns: int | str | None = None
    ignore_rules: bool = False
    yolo: bool = False
    safe_mode: bool = False
    ignore_user_config: bool = False
    skills: list[str] | None = None
    checkpoints: bool = False
    accept_hooks: bool = False
    pass_session_id: bool = False
    editor: dict[str, JsonValue] | None = None
    title: str | None = None
    hidden: bool = False
    follow_profile_config: bool | None = None
    service_tier: str | None = None
    cwd_explicit: bool | None = None
    # Wall-clock budget per run in seconds (the classic CLI's `--run-budget`).
    run_budget: float | None = None
    # The classic CLI's `-v`: the session agent's status lines are not quieted.
    verbose: bool = False
    # A shell-launched client's allowlisted environment (HERMES_* behaviour values, toolchain PATH/venv),
    # applied to this session only; never echoed in ``launch_request``.
    client_env: dict[str, str] | None = None
    # The creating client's self-declared label, echoed as ``session.info.client``; no policy reads it.
    client: CanonicalClientIdentity | None = None
    # The client's terminal width, as session.resume takes it: the Hermes-Relay app sends it on every create.
    cols: int | None = None


class CanonicalResumeParams(ProfileParams):
    session_id: str = ''
    title: str | None = None
    # Bare `-c` / `--resume latest`: the owner resolves the most recent session of this surface
    # family (``workspace`` = the caller's git root / cwd, tried first).
    latest: Literal['cli', 'tui'] | None = None
    workspace: str | None = None
    source: str | None = None
    editor: dict[str, JsonValue] | None = None
    # Re-supplies a launch-only key a restart revoked; never durable, must match the launch's.
    api_key: str | None = None
    defer_history: bool = False
    omit_messages: bool = False
    cols: int | None = None
    # A renderer (the Ink TUI) asks for main's display projection of the same rows
    # (``tui_gateway.session_history._history_to_messages``) as ``display_messages``.
    display_projection: bool = False


class CanonicalSessionHandle(Result):
    ref: CanonicalSessionRef
    instance_id: str
    authority_epoch: int
    revision: int
    execution_generation: int
    execution_state: Literal['idle', 'running', 'waiting', 'unknown', 'terminal']


class CanonicalInterruptResult(CanonicalSessionHandle):
    """``session.interrupt``'s handle. ``hold_stored`` is ``false`` only when a Stop's ``hold_queue``
    held queued input but the owner could not store that hold: the turn is stopped and this owner keeps
    the queue paused, but an owner restart releases it. Absent otherwise."""
    hold_stored: bool | None = None


class CanonicalDetachedHold(Result):
    """Epoch seconds and time left on the owner clock. Expiry ends checks, not the hold."""
    first_detected_at: float
    check_deadline_at: float
    remaining_s: float


class CanonicalPendingAdmission(AdmissionStatus):
    detached_hold: CanonicalDetachedHold | None = None
    input_id: str
    text: str
    # The queued-row verbs the owner serves for this row: ``steer`` (``prompt.steer_queued``) and
    # ``replace`` (``prompt.replace_queued``) and ``send_next`` (``prompt.send_queued_next``). Absent
    # from an owner that predates them.
    controls: list[Literal['steer', 'replace', 'send_next']] | None = None
    # A queued admission in transfer to the running turn (``prompt.steer_queued``): listed ``started``
    # until that turn settles it, but it returns to ``queued`` if its text never reached the turn, so a
    # client keeps it at its queued rank. Absent from an owner that predates it.
    steering: bool | None = None
    # The label the submitting connection announced (attribution only), and whether the gateway admitted
    # it for an automation: a viewer that did not send the turn shows where it came from. Absent from an
    # owner that predates them.
    client: CanonicalClientLabel | None = None
    automation: bool | None = None
    #: ``hidden``: model-facing text (a widget intent, a goal control) no client shows as a user bubble.
    display_kind: Literal['hidden'] | None = None


class CanonicalPendingPrompt(Result):
    kind: Literal['approval', 'clarify']
    prompt_id: str
    execution_generation: int
    choices: list[str]
    command: str | None = None
    description: str | None = None
    # A consent question that is not a shell command (MCP elicitation, card fill) carries its own
    # card title; absent means the title of its ``approval_kind``.
    title: str | None = None
    # Which approval card (``ApprovalKind``); absent = command. Not ``kind``: that names the prompt type.
    approval_kind: Literal['command', 'access', 'network', 'schedule', 'schedule_edit', 'spend'] | None = None
    # A job Hermes suggested: typing a message instead of answering dismisses the card. Absent = required.
    optional: bool | None = None
    edit: dict[str, JsonValue] | None = None
    # Each file a multi-file edit changes: [path, text now or null, text after]. Absent when ``edit`` says it all.
    edit_changes: list[list[str | None]] | None = None
    # A batched schedule card's jobs ({index, name, summary}); ``include`` on the answer names those kept.
    jobs: list[ApprovalJob] | None = None
    question: str | None = None
    multi_select: bool | None = None
    # Local viewer turns: the seconds the gateway waits before it gives up on this prompt.
    timeout_s: int | None = None
    # A prompt with a deadline: when it opened and when it ends (epoch seconds), and the seconds left as of
    # this snapshot, so a reconnecting viewer counts down from the original deadline. Absent from an
    # owner that predates them.
    created_at: float | None = None
    deadline_at: float | None = None
    remaining_s: float | None = None
    # A clarify question an earlier owner asked before a restart: answering it queues the answer as the
    # person's next input. Absent from an owner that predates it.
    restored: bool | None = None
    # Approvals: which policy asked and what the chat's and profile's saved choices already cover.
    why: str | None = None
    # A connector approval's effect summary (tools/connectors/effects.py::redact_effect), so a resumed
    # viewer redraws the same card. Absent for every other prompt and from an owner that predates it.
    effect: dict[str, JsonValue] | None = None
    # A file write's change. Absent for every other prompt and from an owner that predates it.
    file_diff: ApprovalFileDiff | None = None


class CanonicalSnapshotInfo(SessionInventoryFields):
    desktop_protocol: Literal['hermes-gateway-v1']
    source: str | None = None
    model: str | None = None
    lazy: bool | None = None
    profile_id: str | None = None
    profile_name: str | None = None
    cwd: str | None = None
    # The session's frozen terminal backend (``local``, ``docker``, ``ssh``, ...), as the dashboard reports it.
    terminal_backend: str | None = None
    edit_approval_policy: Literal['ask', 'workspace_session', 'session'] | None = None
    launch_request: dict[str, JsonValue] | None = None
    # ``session.info``'s ``client``: create and resume return the same projection.
    client: CanonicalClientLabel | None = None
    reasoning_effort: str | None = None
    reasoning_effort_wire: str | None = None
    service_tier: str | None = None
    fast: bool | None = None
    title: str | None = None
    # SQLite stores 0/1; the wire is a JSON boolean so Desktop's ``archived === true`` probe matches.
    archived: bool | None = None
    started_at: float | None = None
    last_active_at: float | None = None
    # Epoch seconds the running turn started; null while idle, absent from an owner that predates it.
    turn_started_at: float | None = None
    yolo: bool | None = None
    # The owning profile's ``approvals.mode`` (manual / smart / off). Absent from an owner that predates it.
    approval_mode: str | None = None
    api_mode: str | None = None
    tool_count: int | None = None
    credential_hint: str | None = None
    # ``session.info``'s session-start notice: ``session.create`` returns the same projection.
    config_warning: str | None = None


class FailedEditorMcpServer(Result):
    name: str
    # A fixed short phrase, never the server's own error text. Null when unknown.
    reason: str | None = None


class CanonicalSnapshot(Result):
    session_id: str
    stored_session_id: str
    messages: list[TranscriptMessage]
    # True when the resume asked ``omit_messages``: ``messages`` is empty and the client pages the transcript.
    messages_omitted: bool | None = None
    # Present only when ``display_projection`` was asked: the rows as main's TUI rendered them.
    display_messages: list[TranscriptMessage] | None = None
    message_count: int
    running: bool
    # Epoch seconds the running turn started; null while idle, absent from an owner that predates it.
    turn_started_at: float | None = None
    # The running turn's live status line (its newest ``thinking.delta``, e.g. a network wait); null when it
    # has none, absent from an owner that predates it.
    wait_notice: str | None = None
    authority_epoch: int
    replay_epoch: str
    last_sequence: int
    subscription_id: str
    revision: int
    execution_generation: int
    pending: list[CanonicalPendingAdmission]
    # A person's Stop holds the queued rows (``session.interrupt hold_queue``). Absent from an owner
    # that predates the hold, whose clients must not send ``hold_queue``.
    queue_held: bool | None = None
    prompts: list[CanonicalPendingPrompt]
    info: CanonicalSnapshotInfo
    # The open ``manage_connections`` card, so a resume restores it while the tool waits.
    pending_connection: ConnectionRequestPayload | None = None
    # The editor's MCP servers this session runs without because they did not connect; null when there are
    # none, absent from an owner that predates it.
    editor_mcp_failed: list[FailedEditorMcpServer] | None = None
    # The session's todo snapshot (its transcript's newest todo result); null when it has none.
    todo_state: TodoState | None = None
    # The owner's server→client requests still unanswered (``session_server_requests.open_requests``).
    open_requests: list[OpenRequestEntry] | None = None


class CanonicalListParams(ProfileParams):
    scope: Literal['live', 'stored'] = 'live'
    limit: int = 200
    title: str | None = None
    include_hidden: bool = False
    # Only conversations of this folder, judged on each conversation's first row by the classic CLI's
    # ``hermes -c`` rule (``persistence.conversation.sessions.workspace_key``): its git repo root equals this, or
    # (no root recorded) its cwd is this folder or under it. Pass the caller's repo root (else its cwd).
    workspace: str | None = None
    # Each row also carries the picker fields below (off by default: a live-list poll does not pay for them).
    picker: bool = False
    # Stored scope only. ``query``: conversations whose title or id contains this text (1-200 characters).
    # ``cursor``: an earlier stored page's ``next_cursor``, valid only with that page's ``workspace``,
    # ``query`` and ``include_hidden``.
    query: str | None = None
    cursor: str | None = None


class CanonicalSessionListRow(Result):
    session_id: str
    id: str
    title: str
    source: str | None
    started_at: float | None
    message_count: int
    running: bool
    model: str | None = None
    resolved_id: str | None = None
    root_title: str | None = None
    # Picker fields, only with ``picker: true`` (``gateway/session_picker_fields.py``). From the
    # conversation's first row: ``cwd`` and ``workspace`` (its ``workspace_key``, the row the filter
    # reads). From its current segment (the compression tip, as the stored listing projects it): the
    # first prompt there (``preview``), the newest reply (``last_reply``, shortened as ``preview`` is;
    # a compaction handoff is no reply), ``git_branch``, ``last_active_at``, ``pinned`` and the read state
    # every device shares (#171466): ``unread``, and its ``last_read_at`` watermark (null = never tracked,
    # which reads as read; 0 = marked unread).
    preview: str | None = None
    last_reply: str | None = None
    cwd: str | None = None
    git_branch: str | None = None
    workspace: str | None = None
    last_active_at: float | None = None
    pinned: bool | None = None
    unread: bool | None = None
    last_read_at: float | None = None


class CanonicalListResult(Result):
    sessions: list[CanonicalSessionListRow]
    scope: Literal['stored', 'live']
    # Stored scope: null once the listing is exhausted (a last page may be empty). Live scope: absent.
    next_cursor: str | None = None


class CanonicalAttachment(Params):
    path: str
    mime: str


class CanonicalTurnAuthor(Params):
    id: str | None = None
    name: str | None = None
    is_bot: bool = False
    origin: str | None = None


class CanonicalModelOverride(Params):
    model: str
    provider: str | None = None
    # ``/model B --once --reasoning X``: this admission alone runs level X. The owner refuses a level
    # ``parse_reasoning_effort`` cannot read (``gateway/session_cli_turn.py``).
    reasoning: str | None = None


class CanonicalSubmitParams(CanonicalSessionParams):
    text: str
    submission_id: str | None = None
    input_id: str | None = None
    queued: bool = False
    # Stop only this admission, and only after its replacement is safely stored.
    interrupt_admission_id: str | None = None
    attachments: list[CanonicalAttachment] | None = None
    finite: bool = False
    unattended: bool = False
    # A Hermes turn ran this finite submitter (``agent.turn_lineage``). It only removes trust (no
    # remote repository writes under ``single_query_mode: deny``); ``false`` is the same as omitting it.
    hermes_launched: bool = False
    surface: str | None = None
    voice_context: str | None = None
    interrupted: bool = False
    voice_turn: bool = False
    voice_aside: VoiceAside | None = None
    # With ``surface: voice-live``: the request was spoken in the HUD. Sent only where ``gateway.ready`` says ``hud_origin``.
    hud_origin: bool = False
    # Desktop composer presentation, committed per admission (``display_v1``): a hidden widget
    # intent persists ``display_kind=hidden`` (never a user bubble); a large paste's preview is
    # titler input only, never model input.
    display_kind: Literal['hidden'] | None = None
    title_preview: str | None = None
    # Desktop quote-reply target (HADESK-838), committed per admission as display_v1.reply_to.
    reply_to: dict[str, JsonValue] | None = None
    # Classic CLI per-turn inputs, committed per admission (``cli_turn_v1``): who wrote the turn
    # (memory attribution only), the model-facing text when it differs from the persisted ``text``
    # (voice prefix, model-switch / skills-reload notes) and a one-turn ``/model --once`` override.
    turn_author: CanonicalTurnAuthor | None = None
    api_text: str | None = None
    goal_resume: str | None = None
    model_override: CanonicalModelOverride | None = None
    # The submitter answers the clarify tool's whole batch in one ``clarify`` server request (main's
    # batch panel); without it the turn's viewers get one ``clarify.request`` card per question.
    clarify_batch: bool = False
    # Interactive CLI with explicitly selected computer_use only; never a grant of input permission.
    observe_computer: bool = False
    # The client sent this prompt by itself (the CLI's ``/goal`` and ``/loop`` turns), nobody typed it: the
    # turn is not stamped with the connection's client and is no presence. Sent only where ``gateway.ready``
    # says ``automatic_turns``.
    automatic: bool = False


class CanonicalVoiceStopped(Result):
    """A bare stop phrase typed while the session's voice chat is on: the chat ended, nothing was
    admitted (TUI-26)."""

    voice_stopped: Literal[True]


class CanonicalSubmitResult(RootModel):
    """``prompt.submit``: the admission receipt, or ``{voice_stopped: true}``."""

    root: AdmissionStatus | CanonicalVoiceStopped


class CanonicalSteerQueuedParams(CanonicalSessionParams):
    admission_id: str


class CanonicalReplaceQueuedParams(CanonicalSessionParams):
    """The edited prompt: admitted as a NEW admission (``submission_id``) at the FIFO tail."""

    admission_id: str
    submission_id: str
    text: str
    surface: Literal['desktop', 'tui', 'cli'] | None = None
    attachments: list[CanonicalAttachment] | None = None
    display_kind: Literal['hidden'] | None = None
    title_preview: str | None = None
    # The edited prompt keeps (or sets) its quote target (HADESK-838).
    reply_to: dict[str, JsonValue] | None = None


class CanonicalControlParams(CanonicalSessionParams):
    execution_generation: int


class CanonicalInterruptParams(CanonicalControlParams):
    # A person's Stop pauses the running goal. True also parks queued input until ``prompt.resume_queue``
    # or their next ``prompt.submit``; false leaves it flowing. Non-Stop interrupts (send-now) omit it.
    hold_queue: bool | None = None


class CanonicalCorrectionParams(CanonicalControlParams):
    text: str
    voice_aside: VoiceAside | None = None
    # ``session.steer`` only (a redirect refuses them): staged media, the ``prompt.submit`` shape. The
    # owner captures the bytes and the running turn reads them as path notes (text may then be empty).
    attachments: list[CanonicalAttachment] | None = None


class CanonicalCorrectionAck(Result):
    status: Literal['queued', 'redirected', 'rejected']
    text: str
    execution_generation: int
    authority_epoch: int
    # Only on a 'rejected' no agent ever saw (none was live): safe to admit as the next prompt. A plain
    # 'rejected' may follow delivery (a Codex steer whose ACK timed out), so clients never re-send it.
    delivered: Literal[False] | None = None
    # Accepted: the id the stored row carries (``display_metadata.submission_id``).
    submission_id: str | None = None


class CanonicalCorrectionResult(RootModel):
    """``session.steer`` / ``session.redirect``: the correction verdict, or ``{voice_stopped: true}``
    when the busy-time text was a bare stop phrase that ended the LOCAL voice chat."""

    root: CanonicalCorrectionAck | CanonicalVoiceStopped


class CanonicalApprovalParams(CanonicalControlParams):
    prompt_id: str
    choice: str
    # Only for a prompt that lists ``jobs``, and then required on an allow: without it the allow is
    # refused (invalid_params), never read as every job.
    include: list[int] | None = None


class CanonicalEventsParams(CanonicalSessionParams):
    last_sequence: int = 0
    last_seen: int = 0
    replay_epoch: str | None = None
    #: Answer at most about this many bytes of events and say ``more`` when some are left, so a large
    #: replay does not hold every other frame of the socket behind it. Only for a connection whose
    #: ``gateway.ready`` advertised ``replay_paging``; an older owner refuses the key. Only when
    #: ``max_bytes`` is set can a window over 256 KiB trigger ``snapshot_required`` by size alone,
    #: and only if it contains neither open text deltas nor terminal output.
    max_bytes: int | None = Field(default=None, ge=0)


class CanonicalReplayEvent(Result):
    type: str
    session_id: str
    payload: dict[str, JsonValue]
    replay_epoch: str
    seq: int
    authority_epoch: int | None = None
    execution_generation: int | None = None
    admission_id: str | None = None


class CanonicalEventsResult(Result):
    events: list[CanonicalReplayEvent]
    latest_seq: int
    last_sequence: int
    epoch: str
    replay_epoch: str
    truncated: bool
    snapshot_required: bool
    count: int
    #: ``max_bytes`` left newer events out: ask again from the last ``seq`` in ``events``. Absent
    #: when the call set no limit.
    more: bool | None = None
    open_requests: list[OpenRequestEntry] | None = None


for _name, _params, _result in (
    ('session.create', CanonicalCreateParams, CanonicalSnapshot),
    ('session.resume', CanonicalResumeParams, CanonicalSnapshot),
    ('session.list', CanonicalListParams, CanonicalListResult),
    ('session.interrupt', CanonicalInterruptParams, CanonicalInterruptResult),
    ('session.steer', CanonicalCorrectionParams, CanonicalCorrectionResult),
    ('session.redirect', CanonicalCorrectionParams, CanonicalCorrectionResult),
    ('session.events.since', CanonicalEventsParams, CanonicalEventsResult),
    ('prompt.submit', CanonicalSubmitParams, CanonicalSubmitResult),
    ('approval.respond', CanonicalApprovalParams, PromptResponseResult),
):
    canonical_method(_name, params=_params, result=_result)

canonical_method('prompt.steer_queued', params=CanonicalSteerQueuedParams, result=AdmissionStatus,
                 doc="Hand a still-queued admission's text to the running turn's agent as a steer. "
                     "The admission reads 'started' with that turn (pending snapshots mark it "
                     "'steering') and never runs on its own; it settles terminal 'steered' when the "
                     "turn completes with its text, else 'interrupted' (its completion frame says "
                     "'cancelled', as an interrupted turn's does); a text the turn never consumed "
                     "goes back to its queue place. "
                     "Refusals: admission_started (after a delivered transfer ended 'interrupted': "
                     "field admission_id, detail 'steer_evidence=<state>: ...', as prompt.receipt "
                     "answers it), session_idle, steer_unavailable (no agent to take "
                     "it: the admission stays queued), unsupported_control, not_found.")
canonical_method('prompt.resume_queue', params=CanonicalSessionParams, result=CanonicalSessionHandle,
                 doc="Release the queued input a Stop held (session.interrupt hold_queue) and let the "
                     "FIFO run. A no-op when nothing is held.")
canonical_method('prompt.send_queued_next', params=CanonicalSteerQueuedParams, result=AdmissionStatus,
                 doc="Run a still-queued admission next, alone, ahead of the rest of the FIFO, and "
                     "interrupt the turn running now. It also resumes a queue a Stop held. An admission "
                     "that already started answers its receipt and interrupts nothing. "
                     "Refusals: admission_started (it already settled), unsupported_control, not_found.")
canonical_method('prompt.replace_queued', params=CanonicalReplaceQueuedParams, result=AdmissionStatus,
                 doc="Cancel a still-queued admission and admit the edited prompt as a new admission "
                     "at the back of the FIFO, in one write bound to the replaced admission. "
                     "Refusals: admission_started, admission_conflict (the submission_id replaced "
                     "another admission), queue_full, unsupported_control, not_found.")


class SessionWorktree(Result):
    """One checkout a lane of the conversation worked in (``agent/session_worktrees.py``)."""

    path: str
    #: The branch checked out there now; None when HEAD is detached.
    branch: str | None = None
    #: The main checkout ``path`` is a linked worktree of (``path`` itself for a main checkout).
    repo: str
    #: The delegated child that worked there; None for the conversation itself.
    subagent_id: str | None = None
    goal: str | None = None


class SessionWorktreesResult(Result):
    worktrees: list[SessionWorktree] = Field(default_factory=list)


canonical_method("session.worktrees", params=CanonicalSessionParams, result=SessionWorktreesResult,
                 doc="The git checkouts this conversation and its subagents ran commands or edited files in, one row per "
                     "(folder, lane); folders that no longer exist are omitted.")
