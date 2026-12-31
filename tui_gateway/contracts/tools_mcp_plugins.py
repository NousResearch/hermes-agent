"""Tools / toolsets / MCP servers / plugins / skills / learning graph / reload contracts
(``tui_gateway/methods_tools.py``).

Every ``mcp.servers.*``, ``mcp.catalog``, ``skills.manage`` and ``plugins.manage`` handler runs under
``_profile_scoped_rpc`` and the desktop routes them via ``requestGatewayForProfile`` /
``requestForBot``, so all of them accept the optional ``profile`` key.
"""

from __future__ import annotations

from pydantic import Field

from .base import JsonValue, Params, Result, WireEnum
from .common import OpenModel, ProfileParams, SessionLiveInfo
from .connectors_operation import CatalogAppState, CatalogTier
from .registry import method


class _SessionScoped(Params):
    """Handlers that look a live session up with ``_sessions.get(params.get("session_id"))``: an
    absent / unknown id falls back to the launch profile's config, so it is never required."""

    session_id: str | None = None


# ── tools / toolsets ──────────────────────────────────────────────────────────────────────────


class ToolsetRow(Result):
    """One row of ``methods_tools._toolset_rows``; ``tools`` only when the caller asked for them
    (``tools.list``)."""

    name: str
    description: str
    tool_count: int
    enabled: bool
    tools: list[str] | None = None


class ToolsetsListResult(Result):
    toolsets: list[ToolsetRow]


method("tools.list", params=_SessionScoped, result=ToolsetsListResult,
       doc="Every toolset with its resolved tool names, flagged against the session's (or config's) enabled set.")

method("toolsets.list", params=_SessionScoped, result=ToolsetsListResult,
       doc="Toolset summaries (no tool names) for the desktop Toolsets tab.")


class ToolShowRow(Result):
    name: str
    description: str


class ToolShowSection(Result):
    name: str
    tools: list[ToolShowRow]


class ToolsShowResult(Result):
    sections: list[ToolShowSection]
    total: int


method("tools.show", params=_SessionScoped, result=ToolsShowResult,
       doc="The /tools listing grouped by toolset, including tools deferred behind the tool_search bridge.")


class ToolsAction(WireEnum):
    enable = "enable"
    disable = "disable"


class ToolsConfigureParams(Params):
    """``names`` are toolset keys or ``server:tool`` MCP targets; with ``session_id`` the live session's
    profile is authoritative and its agent is rebuilt."""

    action: ToolsAction
    names: list[str]
    session_id: str | None = None
    profile: str | None = None


class ToolsConfigureResult(Result):
    changed: list[str]
    enabled_toolsets: list[str]
    info: SessionLiveInfo | None = None
    missing_servers: list[str]
    reset: bool
    unknown: list[str]


method("tools.configure", params=ToolsConfigureParams, result=ToolsConfigureResult,
       doc="Persist a toolset / MCP enable-disable change and rebuild the session agent so it takes effect now.")


# ── reload ────────────────────────────────────────────────────────────────────────────────────


class ReloadEnvParams(Params):
    """The shared owner serves ``/reload`` for one session the caller controls (``session_id``)."""

    session_id: str | None = None
    profile: str | None = None


class ReloadEnvResult(Result):
    updated: int


method("reload.env", params=ReloadEnvParams, result=ReloadEnvResult,
       doc="Re-read ~/.hermes/.env (CLI /reload parity); built agents keep their pool until /new.")


class ReloadMcpParams(Params):
    """Without consent the handler may answer ``confirm_required`` (per ``approvals.mcp_reload_confirm``);
    a typed cancel answers ``cancelled``. Consent is ``confirm``, ``always`` (also persists the opt-out) or ``answer``, the word a user typed after
    ``/reload mcp`` (``now``, ``always``, ...), which the gateway parses (``approval.slash_confirm``) so no
    client keeps its own word list. ``rev`` is the config revision the caller wants loaded (coalescing)."""

    session_id: str | None = None
    confirm: bool = False
    always: bool = False
    answer: str | None = None
    rev: str | None = None


class ReloadMcpStatus(WireEnum):
    confirm_required = "confirm_required"
    cancelled = "cancelled"  # the typed answer was a cancel: nothing reloaded
    reloaded = "reloaded"


class ReloadMcpSession(WireEnum):
    applied = "applied"
    unchanged = "unchanged"
    busy = "busy"


class ReloadMcpResult(Result):
    """``session``: what the calling local session's MCP servers did (a new policy generation, nothing to
    change, or deferred while a turn runs or waits); ``unavailable``: configured servers that did not connect
    beside what did apply; ``session_servers``: the MCP servers that session's committed policy runs;
    ``opted_out``: an ``always`` consent persisted ``approvals.mcp_reload_confirm: false``; ``loaded_rev``:
    the config revision the servers now hold, ``""`` when the config changed during every pass so none is
    known loaded (absent: the revision asked for)."""

    status: ReloadMcpStatus
    message: str | None = None
    opted_out: bool | None = None
    loaded_rev: str | None = None
    coalesced: bool | None = None
    turn_isolation: bool | None = None
    host_ack: JsonValue | None = None
    session: ReloadMcpSession | None = None
    unavailable: list[str] | None = None
    session_servers: list[str] | None = None


method("reload.mcp", params=ReloadMcpParams, result=ReloadMcpResult,
       doc="Tear down and rediscover MCP servers for every live session (prompt cache is invalidated).")


# ── skills ────────────────────────────────────────────────────────────────────────────────────


class SkillsAction(WireEnum):
    list = "list"
    search = "search"
    install = "install"
    browse = "browse"
    inspect = "inspect"


class SkillsManageParams(ProfileParams):
    """``query`` is the search text / hub identifier / browse page (digits); ``page`` / ``page_size``
    apply to ``browse``."""

    action: SkillsAction = SkillsAction.list
    query: str | None = None
    page: int | None = None
    page_size: int | None = None


class SkillHubHit(Result):
    name: str
    description: str


class SkillBrowseItem(OpenModel):
    """``hermes_cli.skills_hub.browse_skills`` row."""

    name: str = ""
    description: str = ""
    source: str = ""
    trust: str | None = None
    identifier: str | None = None


class SkillInspectInfo(OpenModel):
    """``hermes_cli.skills_hub.inspect_skill``; ``{}`` when the identifier resolves nowhere."""

    name: str | None = None
    description: str | None = None
    source: str | None = None
    identifier: str | None = None
    tags: list[str] | None = None
    skill_md_preview: str | None = None


class SkillsManageResult(Result):
    """Shape follows the action: ``list`` → ``skills`` (category → names); ``search`` → ``results``;
    ``install`` → ``installed`` + ``name`` + ``log`` (the scan report and source, as text);
    ``browse`` → ``items`` + paging; ``inspect`` → ``info``."""

    skills: dict[str, list[str]] | None = None
    results: list[SkillHubHit] | None = None
    installed: bool | None = None
    name: str | None = None
    log: str | None = None
    items: list[SkillBrowseItem] | None = None
    page: int | None = None
    total_pages: int | None = None
    total: int | None = None
    info: SkillInspectInfo | None = None


method("skills.manage", params=SkillsManageParams, result=SkillsManageResult,
       doc="Skills hub backend: list the profile's skills or search / browse / inspect / install from the hub.")


class SkillsReloadParams(Params):
    """``session_id`` binds the rescan to that session's profile and workspace (project skills);
    ``profile`` scopes a session-less rescan."""

    session_id: str | None = None
    profile: str | None = None


class SkillCommandRef(Result):
    name: str
    description: str = ""


class SkillsReloadDiff(OpenModel):
    """``agent.skill_commands.reload_skills``."""

    added: list[SkillCommandRef] = Field(default_factory=list)
    removed: list[SkillCommandRef] = Field(default_factory=list)
    unchanged: list[str] = Field(default_factory=list)
    total: int = 0
    commands: int = 0


class SkillsReloadResult(Result):
    output: str
    result: SkillsReloadDiff


method("skills.reload", params=SkillsReloadParams, result=SkillsReloadResult,
       doc="Re-scan skill dirs; the pre-rendered ``output`` is what /reload skills prints.")


# ── learning graph (/journey) ─────────────────────────────────────────────────────────────────


class LearningFramesParams(Params):
    cols: int | None = None
    rows: int | None = None
    frames: int | None = None


class LearningFrame(Result):
    """``agent.learning_graph_render.render_graph`` projection; ``grid`` rows are lists of
    ``[text, styleKey, alpha?, hexOverride?]`` runs."""

    reveal: float
    date: str
    visible: int
    grid: list[list[JsonValue]]
    labels: list[dict[str, JsonValue]] = Field(default_factory=list)


class LearningLegendItem(Result):
    glyph: str
    label: str
    style: str | None = None
    color: str | None = None


class LearningNodeRow(Result):
    id: str
    glyph: str
    label: str
    fullLabel: str
    meta: str
    body: str
    style: str


class LearningBucketRow(Result):
    index: int
    label: str
    date: str
    skills: int
    memories: int
    total: int
    category: str | None = None
    color: str | None = None
    nodes: list[LearningNodeRow]


class LearningAxis(Result):
    start: str
    end: str


class LearningFramesResult(Result):
    frames: list[LearningFrame]
    legend: list[LearningLegendItem]
    categories: list[LearningLegendItem]
    buckets: list[LearningBucketRow]
    summary: list[str]
    axis: LearningAxis
    count: int
    cols: int
    rows: int


method("learning.frames", params=LearningFramesParams, result=LearningFramesResult,
       doc="Pre-render the /journey timeline (frames + legend/summary) so the TUI walks it locally.")


class LearningNodeParams(Params):
    id: str | None = None


class LearningEditParams(LearningNodeParams):
    content: str | None = None


class LearningMutationResult(Result):
    """``agent.learning_mutations`` — ``ok: false`` carries the reason in ``message``."""

    ok: bool
    message: str | None = None


class LearningDetailResult(LearningMutationResult):
    kind: str | None = None
    id: str | None = None
    label: str | None = None
    content: str | None = None


method("learning.detail", params=LearningNodeParams, result=LearningDetailResult,
       doc="Node content (SKILL.md or memory chunk) for an edit prefill.")

method("learning.delete", params=LearningNodeParams, result=LearningMutationResult,
       doc="Archive a skill (restorable via curator) or remove a memory chunk.")

method("learning.edit", params=LearningEditParams, result=LearningMutationResult,
       doc="Rewrite a node's content (SKILL.md or memory chunk).")


# ── per-profile MCP server lifecycle ──────────────────────────────────────────────────────────


class McpCatalogEntry(Result):
    name: str
    description: str
    connector_slug: str | None = None
    installed: bool
    enabled: bool
    requires: list[str]
    transport: str


class McpCatalogResult(Result):
    servers: list[McpCatalogEntry]


method("mcp.catalog", params=ProfileParams, result=McpCatalogResult,
       doc="Deprecated: always ``{servers: []}`` (the bundled MCP catalog is gone); removed next release.")


class McpServerSource(WireEnum):
    config = "config"
    plugin = "plugin"


class McpServerSummary(Result):
    """``tui_gateway/mcp_rpc_helpers.summarize_server`` — a server's config without secret values."""

    name: str
    transport: str
    url: str | None = None
    command: str | None = None
    args: list[str]
    env: list[str]
    auth: str | None = None
    oauth_tokens_present: bool | None = None
    enabled: bool
    tools: JsonValue | None = None
    source: McpServerSource
    plugin: str | None = None
    description: str | None = None


class McpServersListResult(Result):
    servers: list[McpServerSummary]


method("mcp.servers.list", params=ProfileParams, result=McpServersListResult,
       doc="Configured MCP servers for the (scoped) profile, secrets redacted to env-key names.")


class McpRuntimeStatus(WireEnum):
    connected = "connected"
    disabled = "disabled"
    connecting = "connecting"
    failed = "failed"
    lazy = "lazy"
    configured = "configured"


class McpServerRuntimeRow(Result):
    """Safe projection of ``tools.mcp.manager.get_mcp_status`` rows."""

    name: str
    transport: str
    tools: int
    connected: bool
    disabled: bool
    status: McpRuntimeStatus
    source: McpServerSource
    plugin: str | None = None
    # Parked on a rejected OAuth credential (older backends omit it).
    needs_auth: bool = False
    # Sanitized inline raster ``data:image/...`` URIs from MCP serverInfo.icons on initialize.
    # Remote URLs (including same-origin HTTPS) are never accepted, so an <img> can neither
    # follow an off-origin redirect nor parse untrusted SVG XML.
    icon_url: str | None = None
    icon_url_dark: str | None = None


class McpServersStatusResult(Result):
    servers: list[McpServerRuntimeRow]
    checked_at: int


method("mcp.servers.status", params=ProfileParams, result=McpServersStatusResult,
       doc="Cached runtime state per configured server; never connects, probes, or starts auth.")


class McpServerNameParams(ProfileParams):
    name: str


class McpServersAddParams(McpServerNameParams):
    """``preset`` (a CLI preset name) and/or ``config`` (url/command/args/env/headers/auth/tools); a
    ``bearer_token`` is written to the profile's .env, only the header template persists."""

    preset: str | None = None
    config: dict[str, JsonValue] | None = None
    bearer_token: str | None = None


class McpServersAddResult(Result):
    ok: bool
    name: str
    server: McpServerSummary


method("mcp.servers.add", params=McpServersAddParams, result=McpServersAddResult,
       doc="Add a server to the profile's config from a CLI preset and/or an explicit config.")


class McpServersSetApiKeyParams(McpServerNameParams):
    value: str
    env_var: str | None = None


class McpServersSetApiKeyResult(Result):
    ok: bool
    name: str
    env_var: str
    server: McpServerSummary


method("mcp.servers.set_api_key", params=McpServersSetApiKeyParams, result=McpServersSetApiKeyResult,
       doc="Store a credential in the profile's .env and reference it from the server config (header or env).")


class McpToolAnnotations(Result):
    readOnlyHint: bool | None = None
    destructiveHint: bool | None = None
    idempotentHint: bool | None = None
    openWorldHint: bool | None = None


class McpProbeTool(Result):
    name: str
    description: str
    schema_chars: int | None = None
    annotations: McpToolAnnotations | None = None


class McpServersTestParams(McpServerNameParams):
    refresh: bool = False


class McpServersTestResult(Result):
    """``ok: false`` carries ``error``; ``prompts`` / ``resources`` are only counted on success."""

    ok: bool
    tools: list[McpProbeTool]
    error: str | None = None
    prompts: int | None = None
    resources: int | None = None
    oauth_needed: bool
    oauth_tokens_present: bool | None = None


method("mcp.servers.test", params=McpServersTestParams, result=McpServersTestResult,
       doc="Return live server tools when connected (unless refresh=true), else probe; OAuth without token is not ok.")


class McpServersRemoveResult(Result):
    ok: bool
    removed: bool


method("mcp.servers.remove", params=McpServerNameParams, result=McpServersRemoveResult,
       doc="Drop a server from the profile's config.yaml.")


class McpOauthStartParams(McpServerNameParams):
    """With ``client_redirect_uri`` the CLIENT hosts the loopback and relays the code via
    ``mcp.servers.oauth.callback``."""

    client_redirect_uri: str | None = None


class McpOauthStartResult(Result):
    ok: bool
    session_id: str
    auth_url: str
    flow: str


method("mcp.servers.oauth.start", params=McpOauthStartParams, result=McpOauthStartResult,
       doc="Begin a PKCE OAuth flow; the client opens auth_url and polls mcp.servers.oauth.poll.")


class McpOauthFlowParams(McpServerNameParams):
    """``session_id`` is the OAuth flow id returned by ``oauth.start`` (not a gateway session)."""

    session_id: str


class McpOauthPollStatus(WireEnum):
    pending = "pending"
    approved = "approved"
    error = "error"


class McpOauthPollResult(Result):
    ok: bool
    status: McpOauthPollStatus
    session_id: str | None = None
    error_message: str | None = None
    auth_url: str | None = None
    tools: list[McpProbeTool] | None = None


method("mcp.servers.oauth.poll", params=McpOauthFlowParams, result=McpOauthPollResult,
       doc="Poll a flow; approved persists tokens for the profile and returns the probed tools.")


class McpOauthCancelResult(Result):
    ok: bool
    status: str | None = None
    error_message: str | None = None


method("mcp.servers.oauth.cancel", params=McpOauthFlowParams, result=McpOauthCancelResult,
       doc="Cancel a flow owned by the resolved profile, waking its callback worker.")


class McpOauthCallbackParams(McpOauthFlowParams):
    code: str | None = None
    state: str | None = None
    error: str | None = None
    # RFC 9207 issuer; extra="forbid" would otherwise 4000 the desktop relay that always sends it.
    iss: str | None = None


class McpOauthCallbackResult(Result):
    ok: bool
    session_id: str | None = None
    error_message: str | None = None


method("mcp.servers.oauth.callback", params=McpOauthCallbackParams, result=McpOauthCallbackResult,
       doc="Relay a client-captured redirect into a client_redirect_uri flow.")


# ── plugins ───────────────────────────────────────────────────────────────────────────────────


class PluginsListParams(Params):
    pass


class LegacyPluginRow(Result):
    name: str
    version: str
    enabled: bool
    # The canonical gateway's rows also carry the load details the classic CLI's /plugins prints.
    key: str | None = None
    tools: int | None = None
    hooks: int | None = None
    commands: int | None = None
    error: str | None = None


class PluginToolsetRow(Result):
    key: str
    label: str
    description: str
    # Platforms the toolset defaults on for (``register_tool(default_platforms=...)``); empty = every platform.
    default_platforms: list[str] | None = None


class PluginsListResult(Result):
    plugins: list[LegacyPluginRow]
    # The canonical gateway's plugin toolsets and portable MCP servers (the classic CLI's /tools reads them).
    toolsets: list[PluginToolsetRow] | None = None
    portable_mcp_servers: list[str] | None = None


method("plugins.list", params=PluginsListParams, result=PluginsListResult,
       doc="Loaded plugin manager entries (legacy flat view); the Plugins Hub uses plugins.manage list.")


class PluginsAction(WireEnum):
    list = "list"
    toggle = "toggle"
    install = "install"
    inspect = "inspect"
    install_desktop = "install_desktop"
    remove_desktop = "remove_desktop"
    update = "update"
    remove = "remove"
    settings = "settings"
    onboarding = "onboarding"
    presence = "presence"
    update_all = "update_all"
    auto_update = "auto_update"
    check = "check"


class PluginCapabilityConsent(Params):
    sha: str
    hash: str


class PluginCapabilityDisclosure(Result):
    declared: list[str]
    hash: str
    descriptions: dict[str, str]


class PluginUpdateApproval(Params):
    """The ``update_review`` the user confirmed, sent back unchanged (without ``delta_lines``). It applies
    only while the update still equals it. ``revision`` alone holds ``force`` to the ``sha`` of the
    ``scan_blocked`` answer the user saw."""

    revision: str
    delta: dict[str, list[str]] = Field(default_factory=dict)
    python_dependencies: list[str] = Field(default_factory=list)
    packaging_only: bool = False
    activation_required: bool = False


class PluginUpdateReview(Result):
    """Everything an ``update`` asks the user, read from one candidate. ``revision``: its full commit.
    ``delta`` / ``delta_lines``: what a catalog pin adds. ``python_dependencies``: requirements new to
    Hermes's shared environment; ``packaging_only``: it installs packages through its ``pyproject.toml``
    without a new requirement to name. ``activation_required``: the plugin is off and this version turns
    it on."""

    revision: str
    delta: dict[str, list[str]] = Field(default_factory=dict)
    delta_lines: list[str] = Field(default_factory=list)
    python_dependencies: list[str] = Field(default_factory=list)
    packaging_only: bool = False
    activation_required: bool = False


class PluginsManageParams(ProfileParams):
    """``toggle``: ``key``/``name`` + ``enable`` (+ ``force`` to disable a plugin that runs a profile
    elsewhere); ``install``: ``identifier``/``repo`` or ``catalog_name``
    (+ ``force``, ``enable``, ``ref``, ``inspected_sha`` = the commit ``inspect`` read: a custom source with no
    ``ref`` whose branch moved since is refused); ``inspect``: ``identifier``/``repo`` or ``catalog_name``;
    ``install_desktop``: ``identifier``/``repo`` (any source ``install`` takes) or ``catalog_name``, always
    with ``ref`` (the commit ``inspect`` read and the dialog showed; another commit is refused) (+ ``force``) — the desktop half onto
    the host that serves this client; ``remove_desktop``: ``name``
    (+ ``force`` for a package's own half); ``update``: ``name`` (+ ``update_approval`` = the
    ``update_review`` the user confirmed, sent only to a backend that returned one; ``accept_capabilities``
    is the older form and covers only a re-pin's ``delta``, + ``force`` to apply an update whose
    security scan returned caution after the user saw the findings); ``remove``: ``name`` (user installs only)
    (+ ``force`` to remove a plugin that runs a profile elsewhere);
    ``settings``: ``key`` + ``values`` (``{setting_key: value}``, non-secret schema keys only);
    ``presence``: ``names`` (catalog names, answered in that order); ``update_all``: no fields;
    ``auto_update``: ``enable`` to set ``plugins.auto_apply`` (omit to read it); ``check``: no fields."""

    action: PluginsAction = PluginsAction.list
    key: str | None = None
    name: str | None = None
    enable: bool | None = None
    identifier: str | None = None
    repo: str | None = None
    catalog_name: str | None = None
    force: bool | None = None
    ref: str | None = None
    inspected_sha: str | None = None
    capability_consent: PluginCapabilityConsent | None = None
    accept_capabilities: bool | None = None
    update_approval: PluginUpdateApproval | None = None
    values: dict[str, JsonValue] | None = None
    names: list[str] | None = None


class PluginSettingFieldType(WireEnum):
    string = "string"
    number = "number"
    boolean = "boolean"
    enum = "enum"
    secret = "secret"
    json = "json"


class PluginSettingField(Result):
    """One ``config_schema`` key of a plugin manifest, rendered by the Plugins hub
    (``hermes_cli.plugins_settings.plugin_settings_fields``). ``secret`` fields carry no value: ``env``
    names the ``.env`` variable and ``has_value`` whether it is set."""

    key: str
    type: PluginSettingFieldType
    label: str
    description: str
    required: bool
    value: JsonValue | None = None
    default: JsonValue | None = None
    choices: list[str] | None = None
    env: str | None = None
    has_value: bool | None = None


class PluginServerState(WireEnum):
    connected = "connected"
    app_not_running = "app_not_running"
    hermes_not_connected = "hermes_not_connected"
    endpoint_unavailable = "endpoint_unavailable"
    no_interactive_session = "no_interactive_session"
    version_too_old = "version_too_old"
    missing_app = "missing_app"
    unsupported_gpu = "unsupported_gpu"
    unknown = "unknown"


class PluginServerRow(Result):
    name: str
    state: PluginServerState
    sentence: str


class AgentPluginRow(Result):
    """``methods_tools._plugin_rows`` + ``plugins_cmd_catalog.catalog_row_fields`` provenance."""

    name: str
    key: str
    version: str
    description: str
    source: str
    status: str
    portable: bool
    install_dir: str
    has_desktop_half: bool
    servers: list[PluginServerRow]
    catalog_name: str | None = None
    catalog_tier: str | None = None
    catalog_default: bool | None = None
    # The installer's record: the repository (``url`` or ``url#subdir``) and the full commit installed now.
    installed_source: str | None = None
    installed_sha: str | None = None
    catalog_sha: str | None = None
    catalog_version: str | None = None
    update_available: bool | None = None
    # git installs: what the last update check found to move to, a commit or a feed version
    # (``update_available`` is then True).
    update_target: str | None = None
    pinned_sha: str | None = None
    settings_schema: list[PluginSettingField] | None = None
    # Exact tool names this package's own code registered (native + its MCP servers' tools):
    # Desktop renders a plugin's tool-media renderer only for these.
    tools: list[str] = Field(default_factory=list)


class PluginLiveServer(Result):
    """One plugin MCP server connected at activation: its callable tool names, or the reason it did not connect."""

    name: str
    connected: bool
    tools: list[str] = Field(default_factory=list)
    error: str | None = None


class PluginLiveSkill(Result):
    """One plugin skill usable now through ``skill_view`` (qualified ``<plugin>:<skill>``)."""

    name: str
    description: str = ""


class PluginLiveNow(Result):
    mcp_servers: list[PluginLiveServer] = Field(default_factory=list)
    skills: list[PluginLiveSkill] = Field(default_factory=list)
    # Plugins whose dashboard API routes (``/api/plugins/<name>/``) were remounted from updated code.
    dashboard_apis: list[str] = Field(default_factory=list)


class PluginRestartTarget(WireEnum):
    gateway = "gateway"
    backend = "backend"


class PluginActivation(Result):
    """What a plugin loaded mid-run does NOW vs later (``hermes_cli.plugins_activation``). ``activated_now``
    kinds (``{kind: [names]}``): ``gateway_commands`` (slash names), ``locales`` (``<lang>.<surface>``
    language-pack layers), ``gateway_transforms`` / ``hooks`` (hook
    names), ``callbacks`` (platforms / ``slack:<action_id>``) — live in the running gateway once it reloaded
    (``gateway_reloaded``). ``live_now``: the plugin's MCP servers (connected, with their tools, or the
    error) and skills, usable in every open chat of the profile from its next turn — the chats also get a
    note listing them. ``deferred`` kinds: ``tools`` (Python tool names) and ``prompt`` (section ids)
    apply from the next session. ``missing_dependencies``: the plugin's declared Python requirements a
    running process cannot import (installed after it booted, or never); ``missing_in`` names which
    processes (``gateway``, ``backend`` = the Desktop / dashboard process) — only restarting them loads them.
    ``activated_now.provider``: a model-provider plugin whose current tree serves new sessions. ``load_error``: a
    model-provider plugin's updated tree failed to import (the previous version keeps serving).
    ``dashboard_api_failed``: plugins whose updated dashboard API did not load (the previous one keeps serving)."""

    name: str
    key: str
    activated_now: dict[str, list[str]] = Field(default_factory=dict)
    live_now: PluginLiveNow | None = None
    deferred: dict[str, list[str]] = Field(default_factory=dict)
    missing_dependencies: list[str] = Field(default_factory=list)
    missing_in: list[PluginRestartTarget] = Field(default_factory=list)
    load_error: str | None = None
    dashboard_api_failed: list[str] = Field(default_factory=list)


class OnboardingCatalogPlugin(Result):
    """A catalog plugin curated for the onboarding card (``onboarding: true``) that this OS runs.
    ``app_state`` is the pinned ``plugin.json`` declaration judged on this host; ``sentence`` names what
    is missing (empty when present or unknown)."""

    name: str
    title: str
    description: str
    tier: CatalogTier
    platforms: list[str]
    app_state: CatalogAppState
    sentence: str


class CatalogPluginPresence(Result):
    """A named catalog plugin this OS runs. ``state`` is the pinned ``plugin.json`` app declaration judged
    on this host; ``sentence`` names what is missing (empty when present or unknown); ``disclosure`` is the
    catalog description's ``Disclosure:`` sentence (empty when it has none)."""

    name: str
    title: str
    state: CatalogAppState
    sentence: str
    disclosure: str


class PluginScanFinding(Result):
    """One security-scan finding (``hermes_cli.plugins_install_scan``) on a plugin tree the scan blocked."""

    pattern_id: str
    severity: str
    category: str
    file: str
    line: int
    description: str


class PluginUpdateAllStatus(WireEnum):
    updated = "updated"
    current = "current"
    failed = "failed"
    needs_review = "needs_review"


class PluginUpdateAllRow(Result):
    """One plugin ``update_all`` tried. ``needs_review``: nothing changed because the update widens the
    plugin or its scan returned caution; the plugin's own ``update`` walks that review."""

    name: str
    status: PluginUpdateAllStatus
    detail: str = ""


class PluginUpdateAllSkip(Result):
    name: str
    reason: str


class PluginCheckRow(Result):
    """``hermes_cli.plugins_updates.CheckResult.to_json()`` — one plugin's read-only update check
    (``plugins.manage check``); ``update_available`` is None when the check could not tell."""

    name: str
    klass: str = Field(alias="class")  # ``class`` is a keyword
    current: str | None = None
    latest: str | None = None
    update_available: bool | None = None
    needs_fixing: str | None = None
    min_hermes: str | None = None
    reason: str = ""


class PluginsManageResult(Result):
    """``list`` → ``plugins`` + counts; ``toggle`` → ``ok``/``unchanged``/``restart_required``/``name``
    (the canonical key written)/``plugin``; ``install`` → ``hermes_cli.plugins_cmd.dashboard_install_plugin``'s
    ok payload; ``inspect`` → ``ok``/``agent``/``desktop``/``agent_name``/``desktop_name``/``sha`` (the commit
    read)/``warnings``/``insecure`` or ``ok=false`` + ``error``; ``toggle``/``install``/``update`` that loaded a plugin also carry ``gateway_reloaded`` (the
    running gateway picked it up and re-wired its handlers) and ``activation`` — the honest split of what is
    live now vs deferred, so ``restart_required`` is True only when no gateway answered or the running
    gateway/backend cannot import the plugin's Python dependencies (``activation.missing_dependencies``); ``update`` → ``ok``/``unchanged``/``sha``, or ``ok=false`` + ``consent_required`` with the
    ``update_review`` the client shows and sends back as ``update_approval`` (``delta`` / ``delta_lines``
    repeat it for older clients) — nothing changed until then — or ``ok=false`` + ``scan_blocked`` with ``scan_verdict`` /
    ``scan_findings`` (retry a caution verdict with ``force``); ``remove`` → ``ok``/``name`` plus
    ``cleared_memory_provider`` when the removed plugin was the live ``memory.provider``."""

    plugins: list[AgentPluginRow] | None = None
    user_count: int | None = None
    bundled_count: int | None = None
    ok: bool | None = None
    unchanged: bool | None = None
    restart_required: bool | None = None
    gateway_reloaded: bool | None = None
    # Platforms whose adapter the running gateway rebuilt from the plugin's updated code.
    platforms_restarted: list[str] | None = None
    activation: PluginActivation | None = None
    cleared_memory_provider: bool | None = None
    name: str | None = None
    plugin: AgentPluginRow | None = None
    plugin_name: str | None = None
    warnings: list[str] | None = None
    missing_env: list[str] | None = None
    # ``install`` → the manifest's ``python_dependencies`` the installer applied (``[]`` when none).
    python_dependencies: list[str] | None = None
    capabilities: PluginCapabilityDisclosure | None = None
    # ``install`` from the catalog → the entry's informational ``known_issues`` (``[]`` when none).
    known_issues: list[str] | None = None
    after_install_path: str | None = None
    enabled: bool | None = None
    sha: str | None = None
    consent_required: bool | None = None
    delta: dict[str, list[str]] | None = None
    delta_lines: list[str] | None = None
    update_review: PluginUpdateReview | None = None
    # ``update`` of a git install whose new code the security scan blocked: nothing changed. A ``caution``
    # verdict can be retried with ``force`` once the user saw ``scan_findings``; ``dangerous`` cannot.
    scan_blocked: bool | None = None
    scan_verdict: str | None = None
    scan_findings: list[PluginScanFinding] | None = None
    error: str | None = None
    written: list[str] | None = None
    # ``onboarding`` → the curated catalog plugins for the onboarding card.
    onboarding: list[OnboardingCatalogPlugin] | None = None
    # ``presence`` → the named catalog plugins this OS runs, in the order asked; unknown names dropped.
    presence: list[CatalogPluginPresence] | None = None
    # ``inspect`` → which halves the source ships (``ok`` + ``warnings``, or ``ok=false`` + ``error``),
    # the commit it read (``sha``) and whether its URL scheme is insecure; nothing was installed
    # (``hermes_cli.plugins_cmd_inspect``).
    agent: bool | None = None
    desktop: bool | None = None
    agent_name: str | None = None
    desktop_name: str | None = None
    insecure: bool | None = None
    # ``install_desktop`` → the folder it published on the host that serves this client (``plugin_name``,
    # ``path``, the cloned ``sha``) and whether that folder is the desktop half of a package
    # (``paired_with_agent``); ``remove_desktop`` → the same ``plugin_name``/``path`` gone, with
    # ``unpaired_from`` naming the package whose half it was.
    path: str | None = None
    paired_with_agent: bool | None = None
    unpaired_from: str | None = None
    # ``update_all`` → one row per plugin it tried, the ones it could not move (with why) and how many
    # were already current.
    results: list[PluginUpdateAllRow] | None = None
    skipped: list[PluginUpdateAllSkip] | None = None
    current: int | None = None
    # ``check`` → one read-only check row per installed plugin; nothing was installed or applied.
    check_results: list[PluginCheckRow] | None = None
    # ``auto_update`` → the profile's ``plugins.auto_apply`` and ``plugins.auto_update_check_hours``.
    auto_apply: bool | None = None
    check_hours: float | None = None


method("plugins.manage", params=PluginsManageParams, result=PluginsManageResult,
       doc="Plugins Hub backend: list installed plugins, toggle, git-install, re-pin a catalog install, "
           "or remove a user install.")


class PluginCatalogLookupStatus(WireEnum):
    found = "found"
    invalid_name = "invalid_name"
    unknown = "unknown"
    unavailable = "unavailable"


class PluginCatalogLookupParams(ProfileParams):
    name: str


class PluginCatalogLookupEntry(Result):
    """The fields an install needs: the same ones the embedded catalog picker posts on a pick."""

    name: str
    repo: str
    sha: str
    subdir: str
    tier: str = "community"


class PluginCatalogLookupResult(Result):
    """``found`` carries ``entry``. ``unknown`` covers a name the catalog doesn't list and one it removed;
    ``unavailable`` means neither the live catalog nor the in-tree fallback could be read."""

    status: PluginCatalogLookupStatus
    entry: PluginCatalogLookupEntry | None = None


method("plugins.catalog.lookup", params=PluginCatalogLookupParams, result=PluginCatalogLookupResult,
       doc="One curated plugin-catalog entry by name, from the backend's live catalog (cached, with the "
           "in-tree fallback and kill list); backs hermes://plugin/install?catalog= deep links.")
