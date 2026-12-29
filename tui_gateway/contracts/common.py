"""Value shapes shared by several methods and events (declared once, imported everywhere)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from .base import JsonValue, Params, Payload, Result, WireEnum


class OpenModel(Result):
    """A result/payload row whose known fields are typed but which the producer may extend
    (the closed set is owned elsewhere: hermes_state rows, provider inventories)."""

    model_config = Result.model_config | {"extra": "allow"}


class PlanGauge(Result):
    """``gateway/session_usage.py::plan_gauge``: a window plan's allowance for the status bar."""

    id: str
    label: str
    used_bp: int
    resets_at_ms: int | None = None


class PromptCacheMissReport(Result):
    """``agent/prompt_cache_lifecycle/miss.py::MissReport``: the latest prompt-cache miss, content-free.
    ``kind`` is ``expected`` (Hermes rewrote the prefix) or ``surprise``; ``confidence`` is ``expected`` |
    ``likely`` | ``possible`` | ``unknown``; ``diverged_at`` names the first request piece that changed."""

    at: float
    kind: str
    cause: str
    confidence: str
    read_tokens: int
    write_tokens: int | None = None  # None: the reply named no write counter
    prompt_tokens: int
    diverged_at: str


class PromptCacheMissChildren(Result):
    """``agent/prompt_cache_lifecycle/miss.py::ChildTally``: subagents' misses folded into their root chat."""

    expected: int
    surprises: int
    written_tokens: int
    last: PromptCacheMissReport | None = None


class PromptCacheMiss(Result):
    """``agent/prompt_cache_lifecycle/miss.py::miss_payload``: this agent's local cache-miss ledger.
    ``observed`` is the latest reply's ``hit`` | ``miss`` | ``first`` | ``unreported``; ``scope`` is
    ``main`` or ``child`` (a subagent's own agent). ``written_tokens`` is what the provider reported
    writing on unexpected misses (``writes_unknown`` of them named no write counter), ``recached_tokens``
    Hermes' estimate of what they did not read."""

    scope: str
    observed: str
    requests: int
    expected: int
    surprises: int
    recached_tokens: int
    written_tokens: int = 0
    writes_unknown: int = 0
    last: PromptCacheMissReport | None = None
    children: PromptCacheMissChildren | None = None


class Usage(OpenModel):
    """``tui_gateway/server.py::_get_usage`` + ``agent/compaction/ui/display.py::context_usage_fields``."""

    model: str = ""
    input: int = 0
    output: int = 0
    reasoning: int = 0
    prompt: int = 0
    completion: int = 0
    total: int = 0
    calls: int = 0
    compressions: int | None = None
    context_used: int | None = None
    context_max: int | None = None
    context_percent: int | None = None
    context_source: str | None = None
    context_estimated: bool | None = None
    cache_hit_pct: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    avg_latency_s: float | None = None
    avg_tps: float | None = None
    active_subagents: int | None = None
    dev_credits_spent_micros: int | None = None
    cost_usd: float | None = None
    cost_status: str | None = None
    plan_gauge: PlanGauge | None = None
    # When the prompt cache goes cold, epoch seconds (a past value, 0 included: cold now); absent = unknown.
    cache_warm_until: float | None = None
    # Why the latest prompt-cache miss happened; absent until a reply was observed.
    cache_miss: PromptCacheMiss | None = None


class ProjectRef(Result):
    """``tui_gateway/server.py::_project_info_for_cwd``."""

    id: str
    slug: str
    name: str
    primary_path: str | None = None


class McpServerStatus(OpenModel):
    name: str = ""
    status: str | None = None
    tool_count: int | None = None
    error: str | None = None


class SessionLiveInfo(OpenModel):
    """``tui_gateway/server.py::_session_info`` — the ``session.info`` event and the ``info`` field of
    ``session.create`` / ``session.resume`` / ``session.activate`` results."""

    model: str = ""
    provider: str = ""
    reasoning_effort: str = ""
    # The level the route's entry clamp actually sends for ``reasoning_effort`` ("" when unset/none;
    # equal when verbatim). Lets clients label a clamped Hermes step ("ultra sends max on this route").
    reasoning_effort_wire: str = ""
    service_tier: str = ""
    fast: bool = False
    yolo: bool = False
    approval_mode: str = "manual"
    tools: dict[str, list[str]] = Field(default_factory=dict)
    skills: dict[str, list[str]] = Field(default_factory=dict)
    cwd: str = ""
    branch: str | None = None
    project: ProjectRef | None = None
    terminal_backend: str = ""
    personality: str = ""
    running: bool = False
    turn_started_at: float | None = None
    title: str = ""
    stored_session_id: str = ""
    desktop_contract: int | str | None = None
    version: str = ""
    release_date: str = ""
    update_behind: JsonValue | None = None
    update_command: str = ""
    usage: Usage | None = None
    profile_name: str | None = None
    mcp_servers: list[McpServerStatus] = Field(default_factory=list)
    system_prompt: str | None = None
    credential_warning: str | None = None
    lazy: bool | None = None


class StoredSessionRow(OpenModel):
    """One ``sessions`` row as ``hermes_state`` lists it (``session.list`` / ``session.info`` rows /
    ``sessions.changed``)."""

    id: str
    title: str | None = None
    preview: str | None = None
    source: str | None = None
    model: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    last_active: float | None = None
    message_count: int = 0
    tool_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    is_active: bool = False
    cwd: str | None = None
    git_branch: str | None = None
    git_repo_root: str | None = None
    project_id: str | None = None
    parent_session_id: str | None = None
    pinned: bool | None = None
    unread: bool | None = None
    last_read_at: float | None = None
    archived: bool | None = None
    actual_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    handoff_platform: str | None = None
    handoff_state: str | None = None
    lineage_root_id: str | None = Field(default=None, alias="_lineage_root_id")
    lineage_ids: list[str] | None = Field(default=None, alias="_lineage_ids")
    # #121148: provenance of a projected continuation tip — 'compression' when the row
    # continues a sealed segment (automatic rotation), None for plain rows and branches.
    continuation_kind: str | None = None


class ToolLabelKind(WireEnum):
    """Which surface one inner call of a bridged ``tool_call`` runs on."""

    connector = "connector"
    mcp = "mcp"
    tool = "tool"


class ToolLabel(Payload):
    """``tools.tool_labels.ToolLabel`` — what one call executed through the tool_search bridge is,
    in words. Clients render ``text`` (or ``app``/``action`` in their own columns) and never parse
    the tool name themselves."""

    kind: ToolLabelKind
    app: str
    action: str
    emoji: str
    text: str
    name: str
    preview: str = ""


class TranscriptMessage(OpenModel):
    """One transcript row as the gateway PROJECTS it for renderers (``session_history._project_history``):
    ``text``, display-only ``timestamp`` / ``display_kind`` / ``display_metadata``, the durable ``row_id``
    rewind targets, and for tool rows raw ``content``, ``tool_call_id``, ``name``, ``context`` and ``args``.
    Assistant detail sidecars (``reasoning``, …) ride as extra keys."""

    role: str
    text: str | None = None
    content: JsonValue | None = None
    tool_call_id: str | None = None
    timestamp: float | None = None
    row_id: int | None = None
    display_kind: str | None = None
    display_metadata: JsonValue | None = None
    name: str | None = None
    context: str | None = None
    args: dict[str, JsonValue] | None = None
    labels: list[ToolLabel] | None = None
    reasoning: str | None = None


class SubagentStatus(WireEnum):
    """Lifecycle of one delegated child (``agent/subagents/child_run.py``); ``failed`` /
    ``error`` / ``timeout`` / ``interrupted`` / ``completed`` are terminal."""

    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    error = "error"
    timeout = "timeout"
    interrupted = "interrupted"


TERMINAL_SUBAGENT_STATUSES = frozenset({
    SubagentStatus.completed, SubagentStatus.failed, SubagentStatus.error,
    SubagentStatus.timeout, SubagentStatus.interrupted,
})


class ApprovalJob(Result):
    """One job of a batched ``schedule`` card: ``index`` (1-based) is what ``include`` names."""

    index: int
    name: str = ""
    summary: str = ""


class ApprovalBoundaryMounts(OpenModel):
    """What the command's backend can see on disk: ``host``/``device`` (everything there), ``listed``
    (``paths``: container-side targets only) or ``unknown``."""
    scope: Literal["host", "device", "listed", "unknown"]
    source: Literal["verified", "configured", "unknown"]
    paths: list[str] | None = None
    host_access: bool | None = None


class ApprovalBoundaryNetwork(OpenModel):
    policy: Literal["unrestricted", "on", "off", "unknown"]
    source: Literal["verified", "configured", "unknown"]


class ApprovalBoundary(OpenModel):
    """``approval/boundary.py::boundary_facts``: where a command runs and how Hermes knows it."""
    host: Literal["tool_host", "device"]
    availability: Literal["verified", "configured", "unavailable", "unknown"]
    mounts: ApprovalBoundaryMounts
    network: ApprovalBoundaryNetwork


class RuleProposal(Params):
    """The narrow rule an ``always`` answer would save (``approval/expired_rules.py::rule_proposal``):
    this profile's ``command_allowlist`` entries for these detector keys. Present only when saving
    one is safe, so a client offers "save a rule for next time" on an expired card only then."""

    kind: Literal["command_patterns"]
    scope: Literal["profile"]
    pattern_keys: list[str]


class ApprovalFileDiff(Result):
    """A file write awaiting approval (tools/builtin/files/guards.py): the full target path(s) and a
    unified diff, secrets already masked. ``partial``: too long to send whole, its middle is left out."""

    path: str
    diff: str
    partial: bool = False


class ApprovalCardField(Result):
    """One changed value on the generic approval diff card (approval/diff_card.py). ``format`` picks
    the renderer: ``text``, ``code``, or ``diff`` (a unified diff in ``diff``, masked and cut
    server-side). ``before`` / ``after`` are the plain values as shown, secrets already masked."""

    key: str
    label: str
    format: Literal["text", "code", "diff"] = "text"
    before: str | None = None
    after: str | None = None
    diff: str | None = None
    partial: bool = False


class ApprovalCardFact(Result):
    """A labelled fact beside the change list, such as the next run time."""

    label: str
    value: str


class ApprovalCard(Result):
    """The generic diff card payload: metadata plus the change fields. Presence of ``card`` selects
    the diff renderer; ``kind`` still picks the choices, copy and timeout."""

    title: str
    icon: str = "info"
    summary: str | None = None
    fields: list[ApprovalCardField] = Field(default_factory=list)
    facts: list[ApprovalCardFact] = Field(default_factory=list)


class PendingApproval(OpenModel):
    """One unresolved ``approval/gate.py`` gateway queue entry as ``server._approval_request_payload``
    renders it (command redacted; ``choices`` precomputed). The key set is owned by the approval tool."""

    request_id: str | None = None
    command: str | None = None
    description: str | None = None
    pattern_key: str | None = None
    pattern_keys: list[str] | None = None
    allow_permanent: bool | None = None
    allow_session: bool | None = None
    smart_denied: bool | None = None
    choices: list[str] | None = None
    tool_name: str | None = None
    kind: str | None = None  # ApprovalKind value; absent = command
    jobs: list[ApprovalJob] | None = None  # a batched schedule card's jobs
    runs_on: str | None = None  # the terminal backend it runs under; ``device`` = the user's own computer
    boundary: ApprovalBoundary | None = None  # approval/boundary.py facts for that backend
    why: str | None = None
    file_diff: ApprovalFileDiff | None = None
    card: ApprovalCard | None = None
    rule_proposal: RuleProposal | None = None


class MessageReaction(OpenModel):
    """One persisted reaction row (``MessageRepository.set_reaction``); ``seen`` is
    stamped once announced."""

    emoji: str
    author: str
    at: float | None = None
    seen: bool | None = None


class VoiceAside(Params):
    """Words the client heard said aloud to a voice chat (``session.steer`` / ``session.redirect`` /
    ``prompt.submit``; agent/voice_turn_route.py ``VOICE_ASIDE_MODES``). ``mode``: ``live`` when a live
    voice (GPT-Live, Grok, Gemini Live) already answered the user aloud, ``chained`` for standard Voice
    Chat, where Hermes still owes the spoken answer."""

    spoken: bool
    mode: Literal["live", "chained"] | None = None


class SessionParams(Params):
    """Any method addressed at one live session."""

    session_id: str
    profile: str | None = None


class ProfileParams(Params):
    """Any method the desktop may route to a named profile (``requestGatewayForProfile`` adds ``profile``)."""

    profile: str | None = None


class SessionOwner(Params):
    type: Literal["session"]
    session_id: str = Field(min_length=1)


class AccountOwner(Params):
    type: Literal["account"]


ConnectorOwner = Annotated[SessionOwner | AccountOwner, Field(discriminator="type")]


class CanonicalClientIdentity(Params):
    """A client naming itself: ``name`` matches ``[a-z0-9][a-z0-9._-]{0,63}``, ``version`` is 1-64
    printable ASCII without spaces, ``kind`` is 1-32 characters (``desktop``, ``webapp``, ``tui``,
    ``cli`` and ``mobile`` are known; another is kept off the label, not refused). Attribution only: on
    ``session.create`` (owners advertising ``session-client-v1``) and in the per-connection hello
    (``client.capabilities`` ``client``)."""

    name: str
    version: str | None = None
    kind: str | None = None


class OkResult(Result):
    ok: bool = True


class StatusResult(OpenModel):
    status: str


class EmptyResult(Result):
    pass


class EmptyPayload(Payload):
    pass


class PlanUsageGauge(Result):
    """One server allowance on ``ModelOptionProvider.plan_usage``, in the server's order. ``label`` is the
    server's id (``day`` / ``week`` / ``month`` / ``top_tier`` have client words; any other id shows
    ``title``). ``scope``: which models a full one stops (``all`` / ``top_tier``)."""

    label: str
    left_fraction: float
    style: str
    resets_at_ms: int | None = None
    scope: str = "all"
    title: str = ""


class PlanUsage(Result):
    """``hermes_cli/model_picker_usage.py::PickerUsage.to_payload`` — usage-window plan chrome."""

    kind: str
    plan: str | None = None
    gauges: list[PlanUsageGauge] = Field(default_factory=list)
    # Ids billed to a subscription the account holds: in ``usage_free_models`` (never dimmed), no "Free" chip.
    subscription_model_ids: list[str] = Field(default_factory=list)
    featured_model_ids: list[str] = Field(default_factory=list)
    paused_reason: str | None = None
    # Past a full allowance, top-up credits pay (pay as you go): Keep going on credits on + a balance.
    # False: the turn stops. None: unknown (older portal).
    credits_pay: bool | None = None


__all__ = [
    "TERMINAL_SUBAGENT_STATUSES", "AccountOwner", "ConnectorOwner", "EmptyPayload", "EmptyResult", "McpServerStatus",
    "MessageReaction", "OkResult", "OpenModel", "PendingApproval", "PlanUsage", "PlanUsageGauge",
    "ProfileParams", "ProjectRef", "SessionLiveInfo", "SessionOwner", "SessionParams", "StatusResult", "StoredSessionRow",
    "SubagentStatus", "ToolLabel", "ToolLabelKind", "TranscriptMessage", "Usage",
]


class UndoRollbackHint(Result):
    """``/undo``'s line naming the files the undone turns changed and pointing at ``/rollback``: ``files`` are
    the changed paths, ``text`` is the rendered line in the backend's language."""

    files: list[str] = Field(default_factory=list)
    text: str
