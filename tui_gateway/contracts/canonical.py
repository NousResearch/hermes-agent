"""Canonical ``hermes-gateway-v1`` methods that only the session authority serves.

``gateway/session_controls.py::AuthorityConnection.dispatch`` answers these on the authenticated
native socket; the TUI sidecar (``server._methods``) never registers them, so they live in
``CANONICAL_METHODS`` rather than ``METHODS``. Shared names with different authority semantics are overridden in
``canonical_sessions`` / ``canonical_projections``; unchanged names reuse ``METHODS``. The dispatcher refuses an unknown or missing key with ``4001 invalid_params`` before the
handler runs; value checks stay in the handlers, which own their domain reasons.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import JsonValue, Params, Result
from .common import McpServerStatus, OpenModel, PlanGauge, ProfileParams, ProjectRef, PromptCacheMiss, Usage
from .events import SkinPayload
from .groups_bot_relay import (
    GroupsListParams, GroupsPeerInviteResult, GroupsPeerReachableParams, GroupsPeerReachableResult,
    GroupsPeerRegisterResult, GroupsPeerRevokeResult, GroupsPeerSeatParams,
    Room, RoomParams, RoomTaskReceipt,
)
from .prompt_voice import ClarifyLockParams, ClarifyLockResult, ClarifyLockStatus
from .registry import canonical_method, canonical_namespace, method

# ── admissions ────────────────────────────────────────────────────────────────────────────────


class CanonicalSessionRef(Result):
    profile_id: str
    session_id: str


class AdmissionStatus(Result):
    """``gateway/session_contract.py::AdmissionReceipt`` as ``dataclasses.asdict`` sends it."""

    admission_id: str
    ref: CanonicalSessionRef
    sequence: int
    status: Literal["queued", "started", "unknown", "terminal"]
    outcome: str | None
    authority_epoch: int
    execution_generation: int | None
    cancelled_input_ids: list[str] | None = None
    terminal_input_ids: list[str] | None = None


class PromptReceiptParams(Params):
    session_id: str
    admission_id: str
    include_result: bool | None = None


class PromptReceiptResult(AdmissionStatus):
    """``result`` / ``usage``: the structured turn result committed at settlement, only with
    ``include_result`` on a terminal admission that saved one. ``steer_evidence``: on an
    ``interrupted`` queued correction steered into a turn that then ended, what its delivery reached
    (``consumed``: a model response came back after it was sent; ``needs_confirmation``: sent, none
    came back; ``unknown``: no evidence). It never re-runs; absent on every other admission."""

    result: JsonValue | None = None
    usage: dict[str, JsonValue] | None = None
    steer_evidence: Literal["consumed", "needs_confirmation", "unknown"] | None = None


canonical_method("prompt.receipt", params=PromptReceiptParams, result=PromptReceiptResult,
                 doc="Current receipt of one admission the caller submitted (or controls).")


class PromptCancelParams(Params):
    session_id: str
    admission_id: str | None = None
    input_id: str | None = None
    admission_ids: list[str] | None = None
    input_ids: list[str] | None = None


canonical_method("prompt.cancel", params=PromptCancelParams, result=AdmissionStatus,
                 doc="Retire a queued admission; a started one is interrupted in the same call.")


class PromptResolveUnknownParams(Params):
    session_id: str
    admission_id: str
    execution_generation: int


canonical_method("prompt.resolve_unknown", params=PromptResolveUnknownParams, result=AdmissionStatus,
                 doc="Acknowledge a turn lost across an owner restart; the FIFO behind it resumes. "
                     "Never requeues the lost input.")


class PromptRecheckDetachedHoldResult(Result):
    status: Literal['alive', 'dead', 'unverified']


canonical_method("prompt.recheck_detached_hold", params=PromptResolveUnknownParams, result=PromptRecheckDetachedHoldResult,
                 doc="Check a held execution after automatic checks end. Never discard or retry its input.")


# ── session ───────────────────────────────────────────────────────────────────────────────────


class SessionMutateParams(Params):
    """``operation`` + ``payload`` are validated by ``persistence.authority.runtime.parse_mutation``;
    ``expected_generation`` is required for delete/rewind/reset/branch/model/compress/reasoning/workspace.
    ``rename`` (``{title}``, plus ``voice_chat: true`` for a Desktop voice-only chat: derived title, listed with no
    message) and ``reasoning`` (``{effort}``) and ``workspace`` (``{cwd}``, refused ``session_busy`` mid-turn) rewrite
    the session's frozen policy: session-scope ``/reasoning`` and Desktop's Move to project. ``edit_policy``
    (``{policy}``: ask / workspace_session / session) is an ACP session's edit approval (main's ACP modes)."""

    session_id: str
    request_id: str
    expected_revision: int
    operation: str
    payload: dict[str, JsonValue]
    expected_generation: int | None = None


class SessionMutateResult(OpenModel):
    """The committed mutation receipt plus the operation's projection (``title``, ``archived``,
    ``branched_session_id``, compress ``status``/``lines``, …). ``revision`` is absent only on a
    read-only compress preview."""

    session_id: str
    operation: str
    revision: int | None = None


canonical_method("session.mutate", params=SessionMutateParams, result=SessionMutateResult,
                 doc="Revision-fenced, retry-idempotent session edit (rename, archive, sidebar, branch, "
                     "delete, rewind, reset, model, reasoning, workspace, edit_policy, compress, import).")


class SessionPruneParams(Params):
    """Exactly one of ``filters`` (``older_than_days``, ``source`` and ``PruneCriteria`` fields, as
    ``hermes sessions prune`` builds them), ``never_active_days`` (``--never-active``), ``ids`` (the
    dashboard's bulk delete: hand-picked rows, compression chains whole) or ``empty`` (the dashboard's
    delete-empty sweep)."""

    filters: dict[str, JsonValue] | None = None
    never_active_days: float | None = None
    ids: list[str] | None = None
    empty: bool | None = None


class SessionPruneResult(Result):
    deleted: int
    routing_deleted: int | None = None
    skipped: int | None = None
    #: ``ids`` only: the selected rows a live turn or compression still owns, kept.
    skipped_ids: list[str] | None = None


canonical_method("session.prune", params=SessionPruneParams, result=SessionPruneResult,
                 doc="Local operator only: the owner deletes the ended sessions `hermes sessions prune` "
                     "selected, skipping busy sessions and retained reset owners; or the dashboard's "
                     "bulk delete of named sessions, or its sweep of empty ones.")



class PromptHistoryListResult(Result):
    """Newest first, unique, at most 1000: the owner's typed prompts from every surface."""

    entries: list[str]


class PromptHistoryAddParams(ProfileParams):
    text: str


class PromptHistoryAddResult(Result):
    ok: bool
    remembered: bool  # False: left out (credential shape); the sender drops its cached copy


canonical_method("prompt.history.list", params=ProfileParams, result=PromptHistoryListResult,
                 doc="The machine owner's prompt history (`<profile home>/.hermes_history`, the file the "
                     "classic CLI and the TUI complete from), for Desktop's composer suggestions. "
                     "A prompt with a credential shape is left out.")
canonical_method("prompt.history.add", params=PromptHistoryAddParams, result=PromptHistoryAddResult,
                 doc="Append one prompt the owner sent from Desktop to the profile's prompt history "
                     "(skipped when it repeats the newest entry or has a credential shape).")

class CommandObserveParams(Params):
    session_id: str
    name: str
    arg: str | None = None
    profile: str | None = None


class CommandObserveResult(Result):
    queued: bool


canonical_method("command.observe", params=CommandObserveParams, result=CommandObserveResult,
                 doc="Fire-only: a recognized command the classic CLI or the TUI runs itself; the gateway fires "
                     "`pre_command` for it in the session's profile after replying (`queued` false: not fired).")


class CanonicalSessionInfoParams(Params):
    session_id: str


class SessionInventoryFields(Result):
    """Main's banner / status-bar inventory (``gateway/session_local_inventory.py::session_inventory``):
    the shapes ``tui_gateway/server.py::_session_info`` sent, computed for the session's frozen policy.
    ``enabled_toolsets`` / ``tool_availability`` / ``context_length`` feed the classic CLI banner."""

    provider: str | None = None
    tools: dict[str, list[str]] | None = None
    skills: dict[str, list[str]] | None = None
    mcp_servers: list[McpServerStatus] | None = None
    version: str | None = None
    release_date: str | None = None
    update_behind: JsonValue | None = None
    update_command: str | None = None
    branch: str | None = None
    project: ProjectRef | None = None
    system_prompt: str | None = None
    context_length: int | None = None
    enabled_toolsets: list[str] | None = None
    tool_availability: dict[str, JsonValue] | None = None
    # Classic CLI surface (``source: cli``) only: main's startup lines under the banner (Rich markup).
    tool_availability_warnings: list[str] | None = None
    unknown_toolsets: list[str] | None = None  # main's "Unknown toolsets" warning, judged by the gateway
    # The resident agent's status-bar usage (``gateway/session_usage.py::snapshot_usage``); absent agentless.
    usage: Usage | None = None


class CanonicalClientLabel(Result):
    """The client a session's creator declared itself as (``session.create`` ``client``); ``kind`` only
    when it named one this owner knows."""

    name: str
    version: str | None = None
    kind: str | None = None


class CanonicalSessionInfo(SessionInventoryFields, OpenModel):
    """``gateway/session_local_inventory.py::snapshot_info``: ``local_session_info`` + the inventory."""

    source: str
    model: str | None = None
    lazy: bool
    profile_id: str
    desktop_protocol: str
    profile_name: str
    cwd: str | None = None
    # An ACP session's edit approval policy (``session.mutate edit_policy``): ask / workspace_session / session.
    edit_approval_policy: Literal["ask", "workspace_session", "session"] | None = None
    launch_request: dict[str, JsonValue] | None = None
    # The creator's self-declared client; absent when it sent none. A label, never a grant.
    client: CanonicalClientLabel | None = None
    reasoning_effort: str | None = None
    reasoning_effort_wire: str | None = None
    service_tier: str | None = None
    fast: bool | None = None
    # What main's classic CLI read off itself (/status, status bar, exit summary).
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
    # A session-start notice (the project plugins this gateway does not load).
    config_warning: str | None = None


canonical_method("session.info", params=CanonicalSessionInfoParams, result=CanonicalSessionInfo,
                 doc="Frozen launch policy projection of one local session.")


class SessionStatsParams(Params):
    session_id: str


class SessionStats(Result):
    """``gateway/session_usage.py::usage_stats``: session-cumulative counters (the agent's ``session_*``),
    context / compressor figures, rolling latency and throughput, rate-limit state, live subagents."""

    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int
    api_calls: int
    last_prompt_tokens: int
    context_tokens: int
    context_length: int | None = None
    config_context_length: int | None = None
    context_source: str | None = None
    compression_count: int
    avg_latency_s: float | None = None
    tokens_per_s: float | None = None
    last_turn_tokens: int
    rate_limit: dict[str, JsonValue] | None = None
    active_subagents: int
    model: str
    provider: str
    fallback_model: str | None = None
    plan_gauge: PlanGauge | None = None
    # ``agent/prompt_cache_clock.py::prompt_cache_warm_until``: epoch seconds; absent = unknown.
    prompt_cache_warm_until: float | None = None
    # ``agent/prompt_cache_lifecycle/miss.py::miss_payload``; absent until a reply was observed.
    prompt_cache_miss: PromptCacheMiss | None = None


canonical_method("session.stats", params=SessionStatsParams, result=SessionStats,
                 doc="The session.usage dict on demand: what main's classic CLI read off its agent.")


class SessionAccountUsageParams(Params):
    session_id: str


class NousUsageBar(Result):
    """``agent.billing_usage.UsageBar``: one dollar bar (``topup`` has no cap, so total == remaining)."""

    kind: Literal["plan", "topup"]
    remaining_usd: float
    total_usd: float
    spent_usd: float = 0.0


class NousUsageDollars(Result):
    """``agent.billing_usage.UsageModel`` in numbers: the classic CLI's two-bar Nous balance block."""

    available: bool
    status: str = "free"
    plan_name: str | None = None
    renews_at: str | None = None
    renews_display: str | None = None
    subscription_remaining_usd: float | None = None
    topup_remaining_usd: float | None = None
    total_spendable_usd: float | None = None
    plan_bar: NousUsageBar | None = None
    topup_bar: NousUsageBar | None = None


class SessionAccountUsage(Result):
    """``gateway/session_usage.py::account_usage``: the account blocks of ``/usage``. ``lines``: the
    route's provider plan limits. ``nous_lines``: the Nous balance whenever Nous is signed in on the
    profile, after them (headed as a separate account off a Nous route). ``nous_route``: the route is
    Nous inference, so the ``/topup`` CTA applies. ``nous_usage``: on a Nous route, the same account
    read's dollar model, so the CLI draws its two bars without reading the account again."""

    lines: list[str]
    nous_lines: list[str] = []
    nous_route: bool
    nous_usage: NousUsageDollars | None = None


canonical_method("session.account_usage", params=SessionAccountUsageParams, result=SessionAccountUsage,
                 doc="The /usage account blocks for this session's route: provider plan limits, then the Nous balance.")


class RollbackSessionDiffParams(Params):
    session_id: str
    profile: str | None = None


class RollbackSessionDiffResult(Result):
    """``gateway/session_tui_ops.py::_session_diff``: ``CheckpointManager.session_diff`` under the
    session's frozen checkpoint policy (``enabled: false`` when that policy does not checkpoint).
    ``diff`` is bounded to fit one frame; ``diff_lines`` counts the whole body."""

    enabled: bool
    success: bool = False
    stat: str = ""
    diff: str = ""
    diff_lines: int = 0
    empty: bool = False
    error: str | None = None


canonical_method("rollback.session_diff", params=RollbackSessionDiffParams, result=RollbackSessionDiffResult,
                 doc="The classic CLI's /diff session: everything changed since the session's earliest "
                     "retained checkpoint, as data for its terminal renderer.")


class RollbackFileHistoryParams(Params):
    """``path``: absolute under the session's cwd, or relative to it. ``hash``: a full hash from
    ``versions``, to also read that version."""

    session_id: str
    profile: str | None = None
    path: str
    hash: str | None = None


class RollbackFileVersion(Result):
    """One retained content of the file, named by the first checkpoint that holds it."""

    hash: str
    timestamp: float
    reason: str


class RollbackFilePreview(Result):
    """The selected version: ``text`` (with ``diff``, unified, current -> selected; empty when equal) or
    ``image`` (a png/jpeg/gif/webp data URL). ``unavailable`` says why there is neither, or, beside
    ``text``, why there is no ``diff``. Nothing is ever cut short."""

    text: str | None = None
    image: str | None = None
    diff: str | None = None
    unavailable: str | None = None


class RollbackFileHistoryResult(Result):
    """``gateway/session_file_versions.py::file_history``. ``versions`` are newest first; ``current_hash``
    is the sha256 of the file on disk (``""`` when checkpoints are off) and ``matches`` the newest
    version with those bytes. A later checkpoint can rename every hash, so reload after a restore."""

    enabled: bool
    versions: list[RollbackFileVersion]
    current_hash: str
    matches: str | None = None
    preview: RollbackFilePreview | None = None


canonical_method("rollback.file_history", params=RollbackFileHistoryParams, result=RollbackFileHistoryResult,
                 doc="One file's retained checkpoint versions, and with a hash that version's content and diff.")


class RollbackFileRestoreParams(Params):
    """``hash`` and ``current_hash`` as ``rollback.file_history`` returned them."""

    session_id: str
    profile: str | None = None
    path: str
    hash: str
    current_hash: str


class RollbackFileRestoreResult(Result):
    """``ok: false`` carries the reason. The file is only replaced once its current content is proven to
    be in a checkpoint."""

    ok: bool
    error: str | None = None


canonical_method("rollback.file_restore", params=RollbackFileRestoreParams, result=RollbackFileRestoreResult,
                 doc="Replace one file with a checkpoint version, unless it changed since current_hash was read.")


class SessionExportParams(Params):
    """``format``: json (default) / md / markdown / html / snapshot (``normalize_save_format``)."""

    session_id: str
    profile: str | None = None
    format: str = "json"
    redact: bool = False


class SessionExportResult(Result):
    """``gateway/session_tui_ops.py::export_session``: the rendered ``/save`` body and its default
    file name. The client writes it (the gateway may be remote); nothing is written on the host."""

    format: str
    filename: str
    content: str


canonical_method("session.export", params=SessionExportParams, result=SessionExportResult,
                 doc="The /save transcript rendered for the client to write (the gateway writes nothing).")


class SessionAutomationParams(Params):
    session_id: str
    kind: Literal["goal", "loop", "heartbeat"]
    call: str
    args: list[JsonValue] | None = None
    kwargs: dict[str, JsonValue] | None = None


class SessionAutomationResult(Result):
    """``gateway/session_viewer_automation.py``: the manager's persisted state after the call (its own
    JSON, ``null`` when none) and the call's value, or the refusal main's manager raised."""

    state: str | None
    value: JsonValue | None = None
    error: dict[str, str] | None = None


canonical_method("session.automation", params=SessionAutomationParams, result=SessionAutomationResult,
                 doc="The classic CLI's /goal, /subgoal, /loop, /heartbeat manager calls (state writes, the "
                     "goal judge, quality gates), run by the owner on the session's row.")


class SessionDetachParams(Params):
    session_id: str
    subscription_id: str
    end_reason: str | None = None
    # Explicit /new only: the replacement this same connection already holds. The owner fires
    # on_session_reset toward it when this close ends the row; switches and closes omit it.
    reset_to_session_id: str | None = None


class SessionDetachResult(Result):
    session_id: str
    subscription_id: str
    detached: bool


canonical_method("session.detach", params=SessionDetachParams, result=SessionDetachResult,
                 doc="Drop this connection's subscription; a stale subscription id answers detached=false. "
                     "end_reason (snake_case): the viewer is closing the conversation; the last viewer "
                     "leaving an idle local session ends its row with that reason.")


class RuntimeDescribeParams(Params):
    pass


class SessionCreateDescriptor(Result):
    sources: list[str]
    parameters: list[str]


class RuntimeDescribeResult(Result):
    instance_id: str
    profile_id: str
    authority_epoch: int
    capabilities: list[str]
    session_create: SessionCreateDescriptor
    #: The owning profile's resolved skin (``resolve_skin()``, main's ``gateway.ready.skin``).
    skin: SkinPayload | None = None


canonical_method("runtime.describe", params=RuntimeDescribeParams, result=RuntimeDescribeResult,
                 doc="Owner identity and the canonical capabilities a client may rely on.")


class PluginRpcParams(Params):
    """Open: the plugin's handler owns every other key. ``session_id`` names the session the call
    acts in and passes that session's authorization first."""

    model_config = Params.model_config | {"extra": "allow"}
    session_id: str | None = None


canonical_namespace("plugin.{plugin_id}.{name}", prefix="plugin.", capability="plugin-rpc-v1",
                    params=PluginRpcParams,
                    doc="A method a loaded plugin registered with ctx.register_rpc; the result is its handler's "
                        "JSON value. With plugin-rpc-v1 in runtime.describe, -32601 means that plugin method is "
                        "not loaded; without plugin-rpc-v1, clients must not assume plugin RPC is supported.")


class ClarifyRespondParams(Params):
    session_id: str
    execution_generation: int
    prompt_id: str
    answer: str


class PromptResponseResult(Result):
    status: Literal["resolved", "already_resolved"]
    prompt_id: str


canonical_method("clarify.respond", params=ClarifyRespondParams, result=PromptResponseResult,
                 doc="Generation-fenced answer to a pending clarify prompt (empty answer = skipped).")

# The owner serves the sidecar's ``clarify.lock`` wire unchanged (``gateway/session_clarify_lock.py``):
# declaring it here lets the dispatcher refuse a mistyped or unknown key before the handler runs.
canonical_method("clarify.lock", params=ClarifyLockParams, result=ClarifyLockResult,
                 doc="Lock one answer of the owner's batch clarify request (editable until every question is "
                     "locked); only a viewer attached to that session with session:respond may lock.")


class ClarifyActivityParams(Params):
    session_id: str
    request_id: str  # the question set's ``srq-`` id, or a single question's prompt id
    profile: str | None = None


class ClarifyActivityResult(Result):
    status: ClarifyLockStatus  # ``expired``: no wait was extended (it ended, or has no timeout to extend)


canonical_method("clarify.activity", params=ClarifyActivityParams, result=ClarifyActivityResult,
                 doc="Someone is filling in this question's card: its wait starts its timeout again. Anyone "
                     "who may answer it, with its chat open or from the Inbox. An older gateway has no such method; clients ignore the refusal.")


# ── cron / kanban / a2a producers ─────────────────────────────────────────────────────────────


class CronRunParams(Params):
    job_id: str
    request_id: str
    extra_prompt: str | None


class CronSubmitResult(Result):
    session_id: str
    admission_id: str


canonical_method("cron.submit", params=CronRunParams, result=CronSubmitResult,
                 doc="Admit one cron firing into the owning profile's durable FIFO.")


class CronStatusResult(OpenModel):
    """``result`` is the ``run_job`` tuple once terminal; ``recover`` adds the frozen ``job`` and
    answers ``status='missing'`` for a firing that was never admitted."""

    status: str
    result: list[JsonValue] | None
    job_flags: dict[str, JsonValue] | None = None
    job: dict[str, JsonValue] | None = None
    consumes_prepared: str | None = None  # recover of a never-admitted firing: echoes the firer's probe nonce (it reads that journal)


canonical_method("cron.recover", params=CronRunParams, result=CronStatusResult,
                 doc="Re-observe a firing after a scheduler restart (same request identity).")


class CronAdmissionParams(Params):
    session_id: str
    admission_id: str


canonical_method("cron.status", params=CronAdmissionParams, result=CronStatusResult,
                 doc="Status and, once terminal, the result of one cron admission.")


class CronCancelResult(Result):
    ok: bool


canonical_method("cron.cancel", params=CronAdmissionParams, result=CronCancelResult,
                 doc="Cancel a queued cron admission or latch cancellation on a started one.")


# ── inbox (gateway/session_inbox.py) ──────────────────────────────────────────────────────────


class InboxListParams(ProfileParams):
    limit: int = 50


class InboxItem(Result):
    """A scheduled job's finished (or still running) run session filed into the profile's Inbox."""

    session_id: str
    job_id: str
    job_name: str
    delivered_at: float
    preview: str
    unread: bool
    running: bool
    failed: bool | None = None  # true only for a failed run the user has not replied in


class WaitingItem(Result):
    """One thing the user has to decide. ``blocks`` says what it holds up: the running ``turn``, the ``chat``
    (idle until it is answered), the messages ``queue``d behind a lost turn, a board ``task``, or ``nothing``
    (the chat went on with other work). ``held``: how many messages or cards wait behind it. ``see_chat``: an
    approval with details only its card in the chat shows, so this row offers ``deny`` alone. ``request_id``: a
    question its turn still waits for; ``clarify.activity`` takes it while the answer is being written."""

    id: str
    kind: Literal["approval", "question", "lost_turn", "card"]
    session_id: str
    asker: str
    since: float
    text: str
    detail: str
    choices: list[str]
    multi_select: bool
    blocks: Literal["turn", "chat", "queue", "task", "nothing"]
    held: int
    see_chat: bool = False
    request_id: str | None = None


class InboxListResult(Result):
    """``waiting``: what needs the user's answer, oldest blocking item first. ``archive``: a run archived by the user leaves this list, so a client may offer Archive on it. A
    gateway that does not say so keeps listing archived runs."""

    items: list[InboxItem]
    unread_count: int
    archive: bool = False
    waiting: list[WaitingItem] = []


canonical_method("inbox.list", params=InboxListParams, result=InboxListResult,
                 doc="The owning profile's Inbox: cron run sessions filed by deliver=inbox, newest first.")


class InboxReadParams(ProfileParams):
    session_id: str
    read: bool = True


class InboxReadResult(Result):
    session_id: str
    unread: bool


canonical_method("inbox.read", params=InboxReadParams, result=InboxReadResult,
                 doc="Mark one Inbox item read (or unread): the session's shared last_read_at watermark.")


class InboxAnswerParams(ProfileParams):
    """One of: ``picks`` (options as listed) and/or ``text`` (the person's own words, never read as an option;
    both together only where several answers are allowed); ``answer`` (what followed a command: an option's
    number or label, several apart by commas, or own words); ``dismiss`` (a kept question only)."""

    id: str
    answer: str | None = None
    picks: list[str] | None = None
    text: str | None = None
    dismiss: bool = False


class InboxAnswerResult(Result):
    """``already_answered`` carries the answer that stands; ``in_chat``: the person wrote in the chat since, so
    it is answered there; ``see_chat``: its details are only in the chat, so it is allowed there; ``invalid``
    and ``see_chat`` carry the choices there are."""

    status: Literal["answered", "dismissed", "already_answered", "in_chat", "see_chat", "gone", "invalid"]
    answer: str | None = None
    choices: list[str] | None = None


canonical_method("inbox.answer", params=InboxAnswerParams, result=InboxAnswerResult,
                 doc="Answer one item of inbox.list's waiting list through the path its own card uses.")


class KanbanRunParams(Params):
    board: str
    task_id: str
    run_id: int
    claim_lock: str
    db: str | None = None


class KanbanRunResult(Result):
    session_id: str
    receipt: AdmissionStatus


canonical_method("kanban.run", params=KanbanRunParams, result=KanbanRunResult,
                 doc="Native-owner only: admit the dispatcher's current claim on a kanban task.")


class A2aForwardParams(Params):
    agent: str
    tenant: str
    peer: str
    context_id: str
    input_id: str
    text: str


class A2aForwardResult(AdmissionStatus):
    session_id: str
    result: JsonValue | None


canonical_method("a2a.forward", params=A2aForwardParams, result=A2aForwardResult,
                 doc="Forward one A2A input into the conversation its identity tuple names.")


# ── managed workers ───────────────────────────────────────────────────────────────────────────


class WorkerScopeParams(Params):
    """The producer claim every worker verb proves (``gateway/session_worker.py::_SCOPE``)."""

    profile_id: str
    session_id: str
    execution_id: str
    generation: int
    pid: int
    birth: float
    secret: str


class WorkerRegisterParams(WorkerScopeParams):
    kind: str


class WorkerExecution(OpenModel):
    """A ``worker_executions`` row without its adoption digest."""

    execution_id: str
    session_id: str
    kind: str
    owner_epoch: int
    generation: int
    status: str
    last_sequence: int


class WorkerAdoption(WorkerExecution):
    """The adopted execution plus what this owner supports: ``dispatch_receipts`` means an occupied-ID
    ``delegation.dispatch`` refusal is recorded as a replayable receipt (``refusal_receipt``);
    ``publish_excluded_tail_ids`` means ``compression.publish`` accepts ``excluded_tail_ids``;
    ``compaction_prompt`` means ``compression.archive`` accepts ``system_prompt`` and commits it with the
    transcript; ``turn_clock`` means ``session.activity`` accepts ``turn_started_at``; ``compression_count`` means
    it takes the ``compression.count`` receipt. An owner predating any of them omits it."""

    dispatch_receipts: bool
    publish_excluded_tail_ids: bool = False
    compaction_prompt: bool = False
    turn_clock: bool = False
    compression_count: bool = False


canonical_method("worker.register", params=WorkerRegisterParams, result=WorkerExecution,
                 doc="Register a compute worker execution on an idle session.")
canonical_method("worker.adopt", params=WorkerScopeParams, result=WorkerAdoption,
                 doc="Adopt a registered execution after verifying the live producer claim.")


class WorkerPersistParams(WorkerScopeParams):
    epoch: int
    sequence: int
    operation: str
    payload: dict[str, JsonValue]


class WorkerPersistResult(OpenModel):
    """The operation's durable receipt (``message_id`` for an append, delegation results, …)."""


canonical_method("worker.persist", params=WorkerPersistParams, result=WorkerPersistResult,
                 doc="Sequence-fenced typed persistence write from an adopted worker.")


# ── hosted rooms ─────────────────────────────────────────────────────────────────────────────────


class GroupsAttachmentUploadParams(RoomParams):
    upload_id: str
    kind: str
    name: str
    mime: str
    data_base64: str


class RoomAttachment(OpenModel):
    attachment_id: str
    kind: str
    name: str
    size: int
    mime: str
    sha256: str
    state: str
    created_at: float
    idempotent: bool
    event_id: str | None = None


_UPLOAD_DOC = "Store one attachment for a later groups.send manifest (idempotent per upload_id)."
# Both routes serve the room byte verbs with one wire, so a group composer attaches files the same
# way whichever backend owns the room; the canonical table keeps its closed-set key check.
canonical_method("groups.attachment.upload", params=GroupsAttachmentUploadParams, result=RoomAttachment,
                 doc=_UPLOAD_DOC)
method("groups.attachment.upload", params=GroupsAttachmentUploadParams, result=RoomAttachment, doc=_UPLOAD_DOC)


class GroupsAttachmentDownloadParams(RoomParams):
    event_id: str
    attachment_id: str


class RoomAttachmentBytes(RoomAttachment):
    data_base64: str


_DOWNLOAD_DOC = "Read one committed attachment for a live room viewer."
canonical_method("groups.attachment.download", params=GroupsAttachmentDownloadParams,
                 result=RoomAttachmentBytes, doc=_DOWNLOAD_DOC)
method("groups.attachment.download", params=GroupsAttachmentDownloadParams, result=RoomAttachmentBytes,
       doc=_DOWNLOAD_DOC)


class GroupsDiscardParams(RoomParams):
    member_id: str
    task_id: str
    execution_generation: int


class GroupsDiscardResult(Result):
    discarded: bool = True
    task: RoomTaskReceipt


_DISCARD_DOC = "Discard one indeterminate room task after explicit user confirmation."
canonical_method("groups.discard", params=GroupsDiscardParams, result=GroupsDiscardResult, doc=_DISCARD_DOC)
# The standalone route forwards it to the room's owning gateway (#145960), like the byte verbs.
method("groups.discard", params=GroupsDiscardParams, result=GroupsDiscardResult, doc=_DISCARD_DOC)


class ListedProfileRoom(Room):
    profile: str


class GroupsListAllResult(Result):
    rooms: list[ListedProfileRoom]
    next_offset: int | None
    # Served profiles whose rooms could not be read this time: absent from ``rooms``, not gone.
    unread_profiles: list[str] | None = None


canonical_method("groups.list_all", params=GroupsListParams, result=GroupsListAllResult,
                 doc="Host scoped: list visible rooms across served local profiles, most recently changed first.")
method("groups.list_all", params=GroupsListParams, result=GroupsListAllResult,
       doc="List rooms across this backend's profiles, each tagged with the profile that stores it.")


# Cross-gateway members: the shared names, with the keys the gateway accepts. Grant ids are the
# target's to choose, and the room's home derives a route's trace and cancellation identity itself
# (``gateway/session_group_peers.py``).


class CanonicalGroupsPeerInviteParams(RoomParams):
    home_install_id: str
    authority_gateway_id: str
    authority_epoch: int
    member_id: str
    ttl_seconds: float = 3600
    #: How long the home may renew the grant (``ttl_seconds`` to 30 days); absent, ``ttl_seconds``.
    #: Never null, like ``ttl_seconds``, so the schema publishes no default. Advertised by the
    #: ``peer_renewal_horizon`` feature.
    status_ttl_seconds: float = Field(default=None, json_schema_extra=lambda schema: schema.pop('default', None))


canonical_method("groups.peer.invite", params=CanonicalGroupsPeerInviteParams, result=GroupsPeerInviteResult,
                 doc="Operator only: mint one room grant for a member of another gateway's room.")


class CanonicalGroupsPeerRevokeParams(ProfileParams):
    grant: str


canonical_method("groups.peer.revoke", params=CanonicalGroupsPeerRevokeParams, result=GroupsPeerRevokeResult,
                 doc="Operator only: revoke one grant this gateway issued, by its exact room scope.")


class CanonicalGroupsPeerRegisterParams(RoomParams):
    member_id: str
    #: Exactly one of the two: a RoomLink address, or a machine in this home's saved gateway list.
    target_url: str | None = None
    connection_id: str | None = None
    target_profile: str
    grant: str
    catalog: dict[str, JsonValue]  # a RoomLinkCatalog mapping; ``GatewayRoomCatalog.from_mapping`` is exact


canonical_method("groups.peer.register", params=CanonicalGroupsPeerRegisterParams,
                 result=GroupsPeerRegisterResult,
                 doc="Bind a target grant to the room's pinned peer member after a live scoped probe.")
canonical_method("groups.peer.seat", params=GroupsPeerSeatParams, result=GroupsPeerRegisterResult,
                 doc="Operator only: seat a peer member over a machine in this home's saved gateway list.")
canonical_method("groups.peer.reachable", params=GroupsPeerReachableParams, result=GroupsPeerReachableResult,
                 doc="Operator only: which saved machines this home can seat a room member from.")


# Shared-name overrides load after the authority-only value shapes above.
from . import canonical_hello, canonical_sessions, canonical_projections, canonical_stored_reads
