"""Contracts: system / process / slash-command / rollback / cron / browser / config RPCs
(handlers in ``tui_gateway/methods_tools.py``, browser helpers in ``methods_browser.py``).

Several results here are pass-throughs of dicts another module owns (``terminal_backends/process_registry.py``,
``agent/checkpoints/manager.py``, ``tools/cronjob_tools.py``): those declare every key the producer is
known to emit plus ``extra="allow"`` so a new upstream key never trips the strict gate.
"""

from __future__ import annotations

from pydantic import Field

from .base import JsonValue, Params, Result, WireEnum
from .common import UndoRollbackHint
from .registry import canonical_method, method


class _Open(Result):
    """A pass-through row whose closed set is owned by another module."""

    model_config = Result.model_config | {"extra": "allow"}


# ── system.battery ────────────────────────────────────────────────────────────────────────────


class BatteryCategory(WireEnum):
    """``agent/battery.py::battery_category`` colour bucket."""

    good = "good"
    warn = "warn"
    bad = "bad"
    critical = "critical"
    dim = "dim"


class SystemBatteryParams(Params):
    profile: str | None = None


class SystemBatteryResult(Result):
    available: bool
    percent: int | None = None
    plugged: bool | None = None
    category: BatteryCategory = BatteryCategory.dim


method("system.battery", params=SystemBatteryParams, result=SystemBatteryResult,
       doc="Host battery for the status bar; always resolves, ``available: false`` when unreadable.")


# ── process.* / agents.list ───────────────────────────────────────────────────────────────────


class ProcessStopParams(Params):
    session_id: str | None = None
    profile: str | None = None


class ProcessStopResult(Result):
    killed: int
    delegations: int = 0


method("process.stop", params=ProcessStopParams, result=ProcessStopResult,
       doc="``/stop``: on the shared owner, kill the background processes ``session_id`` owns (required); a "
           "standalone sidecar kills every process it holds. Answers the count killed.")


class AgentsListParams(Params):
    profile: str | None = None


class AgentProcessRow(Result):
    session_id: str
    command: str
    status: str
    uptime: int


class AgentsListResult(Result):
    processes: list[AgentProcessRow] = Field(default_factory=list)


method("agents.list", params=AgentsListParams, result=AgentsListResult,
       doc="Registry-wide background process summary for ``/agents``.")


class ProcessListParams(Params):
    session_id: str
    profile: str | None = None


class ProcessEntry(_Open):
    """``terminal_backends/process_registry.py::list_sessions`` row plus the gateway's ``output_tail``."""

    session_id: str
    command: str = ""
    cwd: str | None = None
    pid: int | None = None
    owner_task_id: str | None = None
    started_at: str | None = None
    uptime_seconds: int | None = None
    status: str = "running"
    output_preview: str = ""
    output_tail: str | None = None
    session_scoped: bool | None = None
    watch_patterns: list[str] | None = None
    watch_hit: bool | None = None
    notify_on_complete: bool | None = None
    exit_code: int | None = None
    exited_at: float | None = None
    started_epoch: float | None = None
    completion_reason: str | None = None
    detached: bool | None = None


class ProcessListResult(Result):
    processes: list[ProcessEntry] = Field(default_factory=list)


method("process.list", params=ProcessListParams, result=ProcessListResult,
       doc="Background processes owned by the caller's session (desktop status stack poll).")


class ProcessKillParams(Params):
    session_id: str
    process_id: str
    profile: str | None = None


class ProcessKillStatus(WireEnum):
    killed = "killed"
    already_exited = "already_exited"
    not_found = "not_found"
    error = "error"


class ProcessKillResult(_Open):
    """``terminal_backends/process_registry.py::kill_process`` snapshot; ``error`` rides on the failure statuses."""

    status: ProcessKillStatus
    session_id: str | None = None
    command: str | None = None
    exit_code: int | None = None
    completion_reason: str | None = None
    termination_source: str | None = None
    output: str | None = None
    error: str | None = None


method("process.kill", params=ProcessKillParams, result=ProcessKillResult,
       doc="Kill one background process the caller's session owns and return its output snapshot.")


# ── shell.exec / cli.exec ─────────────────────────────────────────────────────────────────────


class ShellExecParams(Params):
    command: str
    profile: str | None = None


class ShellExecResult(Result):
    stdout: str
    stderr: str
    code: int


method("shell.exec", params=ShellExecParams, result=ShellExecResult,
       doc="Run a safe (non-dangerous) shell command captured for ``!cmd`` / inline substitution.")


class CanonicalShellExecParams(Params):
    session_id: str
    command: str
    profile: str | None = None


canonical_method("shell.exec", params=CanonicalShellExecParams, result=ShellExecResult,
                 doc="Ink ``!cmd`` / ``{!cmd}`` on the shared owner: one safe command for a local session, in "
                     "its frozen launch cwd (``gateway/session_shell.py``).")


class CliExecParams(Params):
    argv: list[str]
    timeout: int | None = None
    profile: str | None = None


class CliExecResult(Result):
    blocked: bool
    code: int
    output: str
    hint: str | None = None


method("cli.exec", params=CliExecParams, result=CliExecResult,
       doc="Run ``hermes <argv>`` non-interactively and capture its output; ``blocked`` explains a refusal.")


# ── command catalog / resolve / dispatch / slash.exec ─────────────────────────────────────────


class CommandsCatalogParams(Params):
    session_id: str | None = None
    profile: str | None = None


class ArgumentMode(WireEnum):
    options = "options"
    text = "text"
    mixed = "mixed"


class CommandCatalogMeta(Result):
    argument_mode: ArgumentMode | None = None
    desktop: str | None = None
    desktop_subcommands: list[str] | None = None
    # Registry commands only: the shared gateway's slash.exec runs the bare command for a local session
    # (gateway/session_commands.py ``command_verdict``). False = only a client-local handler can run it.
    slash_exec: bool | None = None


class CommandCategory(Result):
    name: str
    pairs: list[list[str]] = Field(default_factory=list)


class SkillCatalogEntry(Result):
    usage: int = 0
    origin: str = "local"


class CommandsCatalogResult(Result):
    pairs: list[list[str]] = Field(default_factory=list)
    sub: dict[str, list[str]] = Field(default_factory=dict)
    canon: dict[str, str] = Field(default_factory=dict)
    commands: dict[str, CommandCatalogMeta] = Field(default_factory=dict)
    categories: list[CommandCategory] = Field(default_factory=list)
    skills: dict[str, SkillCatalogEntry] = Field(default_factory=dict)
    skill_count: int = 0
    warning: str = ""
    # Non-empty when plugin command discovery failed: the plugin list is unknown, not empty.
    plugin_discovery_error: str = ""
    # Every plugin command (name without ``/`` -> description), also one a display row such as Ink's
    # ``/logs`` hides from ``categories``: route on this, not on the display list.
    plugin_commands: dict[str, str] = Field(default_factory=dict)
    # The plugin commands registered with ``busy_policy="dispatch"``: a client runs them while a turn runs.
    plugin_busy_commands: list[str] = Field(default_factory=list)
    # Retired ``/old`` -> its rendered rename notice; clients answer these before alias/fuzzy matching.
    retired: dict[str, str] = Field(default_factory=dict)


method("commands.catalog", params=CommandsCatalogParams, result=CommandsCatalogResult,
       doc="Categorized slash metadata (registry, quick, plugin, skill) for completion menus.")


class CommandResolveParams(Params):
    name: str | None = None
    profile: str | None = None


class CommandResolveResult(Result):
    canonical: str
    description: str
    category: str


method("command.resolve", params=CommandResolveParams, result=CommandResolveResult,
       doc="Canonical registry command for a name or alias.")


class DispatchType(WireEnum):
    """``apps/shared/src/slash.ts::parseCommandDispatch`` branches on this."""

    exec = "exec"
    alias = "alias"
    plugin = "plugin"
    send = "send"
    skill = "skill"
    prefill = "prefill"


class CommandDispatchParams(Params):
    name: str
    arg: str | None = None
    session_id: str | None = None
    profile: str | None = None


class CommandDispatchResult(Result):
    """One structured directive: ``exec``/``plugin`` carry ``output``; ``alias`` a ``target``;
    ``send``/``prefill``/``skill`` a ``message`` (UIs render ``display``, never ``message``)."""

    type: DispatchType
    output: str | None = None
    target: str | None = None
    message: str | None = None
    notice: str | None = None
    display: str | None = None
    name: str | None = None
    status: str | None = None


method("command.dispatch", params=CommandDispatchParams, result=CommandDispatchResult,
       doc="Run a quick/plugin/bundle/skill/built-in slash command and answer a structured directive.")


class SlashExecParams(Params):
    session_id: str
    command: str
    profile: str | None = None
    # Opaque viewer token echoed as ``owner`` on the clarify requests the command's ``ctx.ask_choice`` sends.
    ask_owner: str | None = None


class SlashExecResult(Result):
    """Plain worker/plugin text in ``output`` (+ ``warning``), or — when the command was rerouted to
    ``command.dispatch`` — that method's directive fields with ``type`` set."""

    output: str | None = None
    warning: str | None = None
    type: DispatchType | None = None
    target: str | None = None
    message: str | None = None
    notice: str | None = None
    display: str | None = None
    name: str | None = None
    status: str | None = None


method("slash.exec", params=SlashExecParams, result=SlashExecResult,
       doc="Execute a slash command against the session's slash worker (or a live/plugin shortcut).")


# ── insights.get / config.show ────────────────────────────────────────────────────────────────


class InsightsOverview(_Open):
    """``agent/insights.py::InsightsEngine._compute_overview``. Every key defaults: the report is
    owned by that module, and a key it stops emitting must degrade one row, never the whole verb."""

    total_sessions: int = 0
    total_messages: int = 0
    total_tool_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0
    actual_cost: float = 0.0
    total_hours: float = 0.0
    avg_session_duration: float = 0.0
    avg_messages_per_session: float = 0.0
    avg_tokens_per_session: float = 0.0
    user_messages: int = 0
    assistant_messages: int = 0
    tool_messages: int = 0
    date_range_start: float | None = None
    date_range_end: float | None = None
    models_with_pricing: list[str] = Field(default_factory=list)
    models_without_pricing: list[str] = Field(default_factory=list)
    unknown_cost_sessions: int = 0
    included_cost_sessions: int = 0


class InsightsModelRow(_Open):
    model: str = "unknown"
    sessions: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    tool_calls: int = 0
    cost: float = 0.0
    actual_cost: float = 0.0
    cost_status: str = "unknown"
    has_pricing: bool = False


class InsightsPlatformRow(_Open):
    platform: str = "unknown"
    sessions: int = 0
    messages: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0


class InsightsToolRow(_Open):
    tool: str = ""
    count: int = 0
    percentage: float = 0.0


class InsightsSkillRow(_Open):
    skill: str = ""
    view_count: int = 0
    manage_count: int = 0
    total_count: int = 0
    percentage: float = 0.0
    last_used_at: float | None = None


class InsightsSkillSummary(_Open):
    total_skill_loads: int = 0
    total_skill_edits: int = 0
    total_skill_actions: int = 0
    distinct_skills_used: int = 0


class InsightsSkills(_Open):
    summary: InsightsSkillSummary = Field(default_factory=InsightsSkillSummary)
    top_skills: list[InsightsSkillRow] = Field(default_factory=list)


class InsightsDayRow(_Open):
    day: str = ""
    count: int = 0


class InsightsHourRow(_Open):
    hour: int = 0
    count: int = 0


class InsightsActivity(_Open):
    by_day: list[InsightsDayRow] = Field(default_factory=list)
    by_hour: list[InsightsHourRow] = Field(default_factory=list)
    busiest_day: InsightsDayRow | None = None
    busiest_hour: InsightsHourRow | None = None
    active_days: int = 0
    max_streak: int = 0


class InsightsTopSession(_Open):
    label: str = ""
    session_id: str = ""
    value: str = ""
    date: str = ""


class InsightsReport(_Open):
    """The engine's ``generate()`` dict. Its empty branch ships ``overview: {}`` / ``activity: {}``,
    which the strict gate has no keys to validate, so the handler normalises that branch to
    ``empty: true`` with the scalars."""

    days: int = 30
    source_filter: str | None = None
    empty: bool = False
    generated_at: float | None = None
    overview: InsightsOverview | None = None
    models: list[InsightsModelRow] = Field(default_factory=list)
    platforms: list[InsightsPlatformRow] = Field(default_factory=list)
    tools: list[InsightsToolRow] = Field(default_factory=list)
    skills: InsightsSkills | None = None
    activity: InsightsActivity | None = None
    top_sessions: list[InsightsTopSession] = Field(default_factory=list)


class InsightsGetParams(Params):
    days: int | None = None
    profile: str | None = None
    source: str | None = None


class InsightsGetResult(Result):
    days: int
    sessions: int
    messages: int
    report: InsightsReport | None = None


method("insights.get", params=InsightsGetParams, result=InsightsGetResult,
       doc="Session/message counts over the last ``days`` days for the (optionally scoped) profile "
           "store, plus ``report``: the full ``agent/insights.py`` report (overview, cost buckets, "
           "model/platform/tool/skill breakdowns, activity patterns, notable sessions) that main's "
           "``/insights`` prints.")


class ConfigShowParams(Params):
    profile: str | None = None


class ConfigSection(Result):
    title: str
    rows: list[list[str]] = Field(default_factory=list)


class ConfigShowResult(Result):
    model_config = Result.model_config | {"extra": "allow"}

    sections: list[ConfigSection] = Field(default_factory=list)


method("config.show", params=ConfigShowParams, result=ConfigShowResult,
       doc="Masked, display-ready config summary (model / agent / environment rows).")


# ── rollback.* ────────────────────────────────────────────────────────────────────────────────


class RollbackListParams(Params):
    session_id: str
    profile: str | None = None
    # Epoch seconds an /undo's span began (``agent/checkpoints/undo_hint.py::undo_span_start``): the result
    # then carries ``undo_hint`` naming the files that span changed.
    undo_since: float | None = None
    # The rewound user row's id (``session.mutate`` rewind's ``target_message.id``): the kept rows before it
    # bound the span, so a turn another viewer starts after the rewind cannot move it.
    undo_message_id: int | None = None


class RollbackCheckpoint(Result):
    hash: str = ""
    timestamp: str = ""
    message: str = ""


class RollbackListResult(Result):
    enabled: bool
    checkpoints: list[RollbackCheckpoint] = Field(default_factory=list)
    undo_hint: UndoRollbackHint | None = None


method("rollback.list", params=RollbackListParams, result=RollbackListResult,
       doc="Checkpoints for the session's cwd; ``enabled: false`` when checkpointing is off.")


class RollbackRestoreParams(Params):
    session_id: str
    hash: str
    file_path: str | None = None
    profile: str | None = None
    # A whole-tree restore keeps the user's hand-edits (``CheckpointManager.restore(safe=True)``, as the
    # gateway text command and the in-process CLI do); ``all`` reverts them too (main's ``--all``).
    all: bool | None = None


class RollbackRestoreResult(_Open):
    """``agent/checkpoints/manager.py::restore`` outcome; ``history_removed`` is added for a full
    (non-file) restore that also rewound the live transcript."""

    success: bool
    restored_to: str | None = None
    reason: str | None = None
    directory: str | None = None
    file: str | None = None
    restored_files: list[str] | None = None
    skipped_user_edits: list[str] | None = None
    skipped_oversize: list[str] | None = None
    failed_deletes: list[str] | None = None
    history_removed: int | None = None
    error: str | None = None
    debug: JsonValue | None = None


method("rollback.restore", params=RollbackRestoreParams, result=RollbackRestoreResult,
       doc="Restore the working tree (or one file) to a checkpoint by hash or 1-based index.")


class RollbackDiffParams(Params):
    session_id: str
    hash: str
    profile: str | None = None


class RollbackDiffResult(Result):
    stat: str = ""
    diff: str = ""
    rendered: str | None = None


method("rollback.diff", params=RollbackDiffParams, result=RollbackDiffResult,
       doc="Diff between a checkpoint and the working tree, with an ANSI rendering sized to the TUI.")


# ── cron.manage ───────────────────────────────────────────────────────────────────────────────


class CronAction(WireEnum):
    list = "list"
    add = "add"
    remove = "remove"
    pause = "pause"
    resume = "resume"


class CronManageParams(Params):
    action: CronAction = CronAction.list
    name: str | None = None
    include_disabled: bool | str | None = None
    schedule: str | None = None
    prompt: str | None = None
    repeat: int | str | None = None
    continuity: bool | str | None = None
    deliver: str | None = None
    profile: str | None = None


class CronJobRow(_Open):
    """``cron/job_args.py::_format_job``."""

    job_id: str
    name: str = ""
    skill: str | None = None
    skills: list[str] = Field(default_factory=list)
    prompt_preview: str = ""
    model: str | None = None
    provider: str | None = None
    base_url: str | None = None
    schedule: str = "?"
    repeat: int | str | None = None
    deliver: str | None = None
    next_run_at: str | None = None
    last_run_at: str | None = None
    last_status: str | None = None
    last_delivery_error: str | None = None
    last_delivery_unverified: list[str] | None = None  # unconfirmed ``platform:chat_id[:thread_id]`` targets
    last_fire_error: str | None = None
    last_error: str | None = None
    enabled: bool = True
    state: str | None = None
    paused_at: str | None = None
    paused_reason: str | None = None
    workdir: str | None = None
    script: str | None = None
    reasoning_effort: str | None = None
    monitor_script: str | None = None
    monitor_url: str | None = None
    monitor_state: JsonValue | None = None
    no_agent: bool | None = None
    enabled_toolsets: list[str] | None = None
    continuity: bool | None = None
    context_from: list[str] | None = None
    attach_to_session: bool | None = None


class CronRemovedJob(Result):
    id: str
    name: str = ""
    schedule: str | None = None


class CronManageResult(_Open):
    """Pass-through of ``tools/cronjob_tools.py::cronjob`` JSON: ``list`` → ``jobs``/``count``
    (+ ``scoped`` when profile-scoped); ``add`` → the created job's summary + ``job``; ``remove`` →
    ``removed_job``; ``pause``/``resume`` → ``job``. A tool-level failure lands in ``error``."""

    success: bool | None = None
    error: str | None = None
    count: int | None = None
    jobs: list[CronJobRow] | None = None
    scoped: str | None = None
    gateway_running: bool | None = None
    warning: str | None = None
    job_id: str | None = None
    name: str | None = None
    skill: str | None = None
    skills: list[str] | None = None
    schedule: str | None = None
    repeat: int | str | None = None
    deliver: str | None = None
    next_run_at: str | None = None
    job: CronJobRow | None = None
    message: str | None = None
    guidance: JsonValue | None = None
    removed_job: CronRemovedJob | None = None


method("cron.manage", params=CronManageParams, result=CronManageResult,
       doc="List/add/remove/pause/resume cron jobs in the (optionally profile-scoped) cron store.")


# ── browser.manage ────────────────────────────────────────────────────────────────────────────


class BrowserAction(WireEnum):
    status = "status"
    connect = "connect"
    disconnect = "disconnect"


class BrowserManageParams(Params):
    action: BrowserAction = BrowserAction.status
    url: str | None = None
    session_id: str | None = None
    profile: str | None = None


class BrowserManageResult(Result):
    connected: bool
    url: str | None = None
    messages: list[str] | None = None


method("browser.manage", params=BrowserManageParams, result=BrowserManageResult,
       doc="Inspect, attach to, or drop the CDP browser the tools use; ``messages`` narrate a connect.")
