"""Pydantic request/response models for the Hermes dashboard web server."""

from __future__ import annotations

import math
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, SecretStr, StrictBool, StrictInt, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema


#: Blocks whose named entries ``PUT /api/config`` may remove (``unset``): the user-defined
#: personalities. Advertised on ``/api/status`` as ``config_unset`` so a client offers a removal only
#: where the backend performs it. Widen deliberately: every other key is a setting, cleared by value.
UNSETTABLE_CONFIG_BLOCKS: tuple[tuple[str, ...], ...] = (("personalities",), ("agent", "personalities"))


class ConfigUpdate(BaseModel):
    config: dict
    profile: Optional[str] = None
    # Keys to remove after the merge, each a path of segments (``["personalities", "poet"]``):
    # the deep merge can add and change entries but never drop one.
    unset: list[list[str]] = Field(default_factory=list)

    @field_validator("unset")
    @classmethod
    def _only_unsettable_entries(cls, paths: list[list[str]]) -> list[list[str]]:
        """One named entry of an allowed block per path; anything else (a whole section, a setting)
        refuses the request before anything is written."""
        for path in paths:
            if not path or tuple(path[:-1]) not in UNSETTABLE_CONFIG_BLOCKS or not path[-1].strip():
                raise ValueError(f"cannot unset {'.'.join(path) or '(empty path)'}: only an entry of "
                                 + ", ".join(".".join(block) for block in UNSETTABLE_CONFIG_BLOCKS))
        return paths

class EnvVarUpdate(BaseModel):
    key: str
    value: str
    profile: Optional[str] = None
    # Bearer for the OPENAI_BASE_URL connectivity probe (auth-gated /v1/models otherwise looks
    # "reachable but empty"); ignored by plain PUT /api/env.
    api_key: str = ""
    # Sent by the Desktop's provider-connection forms: a key a tool panel also asks for (Gemini,
    # xAI...) then still counts as a provider setup in shared metrics.
    provider_setup: bool = False

class EnvVarDelete(BaseModel):
    key: str
    profile: Optional[str] = None

class EnvVarReveal(EnvVarDelete):
    pass

class MemoryProviderConfigUpdate(BaseModel):
    values: dict[str, Any] = {}

class MemoryProviderSetupRequest(BaseModel):
    values: dict[str, Any] = {}

class CustomEndpointModelDetail(BaseModel):
    """One ``/v1/models`` row with the routing metadata a gateway may advertise on a
    reasoning alias (``gpt-5.6-sol-high`` → ``gpt-5.6-sol`` @ ``high``). See #93622."""
    id: str
    canonical_model: Optional[str] = None
    reasoning_effort: Optional[str] = None

class CustomEndpointUpdate(BaseModel):
    id: str = ""
    name: str
    base_url: str
    model: str
    api_key: Optional[str] = None
    # Same choices as the CLI's custom-provider setup; "" = auto-detect at runtime.
    # None (older UI payload) leaves a hand-written api_mode alone.
    api_mode: Optional[Literal["", "chat_completions", "codex_responses", "anthropic_messages"]] = None
    context_length: Optional[int] = None
    discover_models: bool = True
    make_default: bool = False
    models: Optional[list[str]] = None
    model_details: Optional[list[CustomEndpointModelDetail]] = None

class MessagingPlatformUpdate(BaseModel):
    enabled: Optional[bool] = None
    env: dict[str, str] = {}
    clear_env: list[str] = []
    # Explicit body profile beats the switcher's query param (same as other scoped writes).
    profile: Optional[str] = None

class MessagingCatalogInstall(BaseModel):
    profile: Optional[str] = None

class TelegramOnboardingStart(BaseModel):
    bot_name: Optional[str] = None

class TelegramOnboardingApply(BaseModel):
    allowed_user_ids: list[str]
    profile: Optional[str] = None

class WhatsAppOnboardingStart(BaseModel):
    mode: Optional[str] = "bot"
    allowed_users: Optional[str] = ""
    profile: Optional[str] = None
    reset_session: bool = False

class WhatsAppOnboardingApply(BaseModel):
    mode: Optional[str] = None
    allowed_users: Optional[str] = None
    profile: Optional[str] = None

class AudioTranscriptionRequest(BaseModel):
    data_url: str
    mime_type: Optional[str] = None

class ManagedFileUpload(BaseModel):
    path: str
    data_url: str
    overwrite: bool = True

class ChatImageUpload(BaseModel):
    data_url: str
    filename: Optional[str] = None

class ManagedDirectoryCreate(BaseModel):
    path: str

class ManagedFileDelete(BaseModel):
    path: str
    recursive: bool = False

class FileTicketRequest(BaseModel):
    """POST /api/files/ticket — the exact query the ticketed download/stream URL carries."""
    route: Literal["download", "stream"]
    path: str
    profile: Optional[str] = None
    session_id: Optional[str] = None

class ModelAssignment(BaseModel):
    """POST /api/model/set — assign a provider/model to a slot.

    scope="main" → model.provider + model.default; scope="auxiliary" → auxiliary.<task>.*
    (task="" = every auxiliary slot, task="__reset__" = reset every slot to provider="auto").
    """
    scope: str
    provider: str
    model: str
    task: str = ""
    # Auxiliary only. Omitted → the task's override is left alone; explicit null → cleared
    # (inherit the main agent's effort); a level → set. ``model_fields_set`` tells the two apart.
    reasoning_effort: Optional[str] = None
    # Custom/local endpoint URL + key, honored on main AND auxiliary slots: the runtime resolvers
    # read model.base_url / auxiliary.<task>.base_url (+ .api_key) and ignore OPENAI_BASE_URL.
    base_url: str = ""
    api_key: str = ""
    confirm_expensive_model: bool = False
    profile: Optional[str] = None

class MoaModelSlot(BaseModel):
    provider: str = ""
    model: str = ""
    # Declared so a GET round-trip doesn't strip and wipe it.
    reasoning_effort: Optional[str] = None
    enabled: bool = True

class _MoaReferenceControls(BaseModel):
    # None = no per-preset override; inherits auxiliary.moa_reference.timeout (900s default).
    reference_timeout: Optional[float] = None
    degraded_reference_policy: Literal["loud", "silent"] = "loud"

    @field_validator("reference_timeout", mode="before")
    @classmethod
    def _validate_reference_timeout(cls, value: Any) -> Optional[float]:
        """Reject JSON booleans/non-finite values before float coercion."""
        if value is None or value == "":
            return None
        try:
            timeout = float(value) if not isinstance(value, bool) else math.nan
        except (TypeError, ValueError) as exc:
            raise ValueError("reference_timeout must be a finite positive number") from exc
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("reference_timeout must be a finite positive number")
        return timeout

class MoaPresetPayload(_MoaReferenceControls):
    reference_models: list[MoaModelSlot] = []
    aggregator: MoaModelSlot = MoaModelSlot()
    # None = temperature omitted from API calls (provider default), as for single-model agents.
    reference_temperature: Optional[float] = None
    aggregator_temperature: Optional[float] = None
    # Newer per-preset knobs (moa_config._normalize_preset): optional for older clients,
    # declared so GET round-trips don't erase them.
    fanout: Optional[str] = None
    enabled: bool = True

class MoaConfigPayload(_MoaReferenceControls):
    default_preset: str = "default"
    active_preset: str = ""
    presets: dict[str, MoaPresetPayload] = {}
    # Backward-compatible flat payload fields for older dashboard/desktop clients.
    reference_models: list[MoaModelSlot] = []
    aggregator: MoaModelSlot = MoaModelSlot()
    reference_temperature: Optional[float] = None
    aggregator_temperature: Optional[float] = None

    fanout: Optional[str] = None
    enabled: bool = True
    profile: Optional[str] = None

class FsWriteText(BaseModel):
    path: str
    content: str
    #: The session the file was read for: its /workspace is that session's sandbox.
    session_id: Optional[str] = None
    #: *content* carries the file's own line endings: write it as is, with no newline translation.
    exact: bool = False


class ReportExportBody(BaseModel):
    """A previewed Markdown report to export: *content* is the exact text the user approved."""
    path: str
    content: str
    formats: list[str] = ["md", "docx", "pdf"]
    session_id: Optional[str] = None


class FsRename(BaseModel):
    path: str
    name: str

class GitPathBody(BaseModel):
    path: str

class GitFileBody(BaseModel):
    path: str
    file: Optional[str] = None

class GitPrListBody(BaseModel):
    path: str
    branches: list[str] = []
    # PRs a session recovered from its transcript — known by number, not branch.
    numbers: list[int] = []

class SessionPrScanBody(BaseModel):
    ids: list[str] = []


class SessionLocateBody(BaseModel):
    # Refused past the caps, never cut short: an id left out would read as looked for.
    ids: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(max_length=200)
    rows: bool = False

class GitCommitBody(BaseModel):
    path: str
    message: str
    push: bool = False

class GitWorktreeAddBody(BaseModel):
    path: str
    name: Optional[str] = None
    branch: Optional[str] = None
    base: Optional[str] = None
    existingBranch: Optional[str] = None
    ignoreDiskSpace: bool = False  # create it even when the disk is below worktree_min_free_gb
    initGit: StrictBool = False  # the user agreed to make a non-empty non-Git folder a repo

class GitWorktreeRemoveBody(BaseModel):
    path: str
    worktreePath: str
    force: bool = False

class GitBranchSwitchBody(BaseModel):
    path: str
    branch: str

class CuratorPause(BaseModel):
    paused: bool

class LearningNodeRef(BaseModel):
    id: str
    profile: Optional[str] = None

class LearningNodeEdit(BaseModel):
    id: str
    content: str
    profile: Optional[str] = None

class DebugShareRequest(BaseModel):
    # Set by the client only after the user confirmed the Nous-private notice (full logs go to
    # Nous-internal storage); missing/false is refused so an empty POST uploads nothing (#94876).
    # A legacy ``consent: true`` agreed to the old public-paste summary, not to sending full logs,
    # so it is not accepted in its place, and an older backend refuses this body for lacking it.
    nous_consent: bool = False
    lines: int = 200  # log lines per file in the report section of the bundle

class TTSSpeakRequest(BaseModel):
    text: str
    # A browser that cannot decode Ogg (Safari on iOS before 18.4 and macOS before 15.4) says so and gets MP3.
    plays_ogg: bool = True

class VoiceLiveSessionRequest(BaseModel):
    """POST /api/audio/voice-live/session: open a session on one live voice engine.

    ``engine`` names the row in ``speech.voice.live_engines.LIVE_ENGINES`` (``gpt-live`` when
    absent: the original GPT-Live-only body). GPT-Live needs the renderer's WebRTC ``sdp`` offer;
    the WebSocket engines mint a token instead. ``history`` seeds the voice model with prior text
    turns; ``model``/``voice``/``resume_handle``/``no_search`` are Gemini Live's reconnect knobs."""
    engine: str = "gpt-live"
    sdp: str = ""
    history: Optional[list[Any]] = None
    model: Optional[str] = None
    voice: Optional[str] = None
    resume_handle: str = ""
    no_search: bool = False
    # None represents omission internally, not a value clients can send.
    expected_auth: Literal["subscription", "api_key"] | SkipJsonSchema[None] = Field(
        default_factory=lambda: None, exclude_if=lambda value: value is None,
    )

    @field_validator("expected_auth")
    @classmethod
    def reject_null_expected_auth(cls, value):
        # Omission keeps legacy routing. Explicit null must not disable an assertion.
        if value is None:
            raise ValueError("expected_auth cannot be null")
        return value

class VoiceLiveReleaseRequest(BaseModel):
    """POST /api/audio/voice-live/release: the call on ``engine`` hung up; end the session the
    backend opened for it (``release_id`` from the session answer: GPT-Live on Nous credits)."""
    engine: str = "gpt-live"
    release_id: str = ""

class TTSLeaseRequest(BaseModel):
    """POST /api/audio/tts-lease: ``lease`` names the toggle/surface holding the lease
    (``desktop:read-aloud``, ``desktop:conversation``); ``active`` True acquires + warms, False releases."""
    lease: str
    active: bool = True

class STTLeaseRequest(BaseModel):
    """POST /api/audio/stt-lease: ``lease`` names the voice-input session
    (``desktop:voice-input:<renderer>``); ``active`` True pre-loads the local STT model,
    False is a no-op. Unlike TTS, nothing unloads (shared engine)."""
    lease: str
    active: bool = True

class OAuthSubmitBody(BaseModel):
    session_id: str
    code: str

class OAuthStartBody(BaseModel):
    # An external CLI's sign-in only: "primary" (the profile's own login, the default), "new" (another
    # account joining the pool) or a pool row id (sign that account in again).
    account: Optional[str] = None

class BulkDeleteSessions(BaseModel):
    ids: list[str]
    profile: Optional[str] = None

class SessionImport(BaseModel):
    request_id: Optional[str] = None
    expected_revision: Optional[StrictInt] = Field(None, ge=0)
    sessions: list[dict[str, Any]]
    profile: Optional[str] = None

class ProjectMembershipEdit(BaseModel):
    """Explicit tri-state project membership update on ``PATCH /api/sessions/{id}``."""
    model_config = ConfigDict(extra="forbid")
    state: Literal["assigned", "detached", "auto"]
    project_id: Optional[str] = None

class SessionRename(BaseModel):
    request_id: Optional[str] = None
    expected_revision: Optional[StrictInt] = Field(None, ge=0)
    expected_generation: Optional[StrictInt] = Field(None, ge=0)
    title: Optional[str] = None
    archived: Optional[StrictBool] = None
    hidden: Optional[StrictBool] = None  # also used by cross-profile reconciliation
    pinned: Optional[StrictBool] = None  # durable "keep" (Desktop pins); exempt from auto_archive
    # Read-state watermark (sessions.last_read_at): True = unread, False = read now, None = leave.
    unread: Optional[StrictBool] = None
    project_membership: Optional[ProjectMembershipEdit] = None
    profile: Optional[str] = None  # session owned by another profile (opens its state.db)

class SessionOwnerBackfill(BaseModel):
    """POST /api/sessions/owner-backfill (legacy migration). ``profile`` scopes WHICH state.db is
    stamped; the stamped value is always that store's own serving-profile identity — the caller
    cannot inject an arbitrary owner."""
    profile: Optional[str] = None

class SessionPrune(BaseModel):
    older_than_days: Optional[float] = 90
    source: Optional[str] = None
    profile: Optional[str] = None
    # Extended filters (all optional, ANDed — mirrors the CLI flags); *_before/after = epoch s
    started_before: Optional[float] = None
    started_after: Optional[float] = None
    title_like: Optional[str] = None
    end_reason: Optional[str] = None
    cwd_prefix: Optional[str] = None
    min_messages: Optional[int] = None
    max_messages: Optional[int] = None
    model_like: Optional[str] = None
    provider: Optional[str] = None
    user_id: Optional[str] = None
    chat_id: Optional[str] = None
    chat_type: Optional[str] = None
    branch_like: Optional[str] = None
    min_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    min_tool_calls: Optional[int] = None
    max_tool_calls: Optional[int] = None
    include_archived: bool = False
    dry_run: bool = False

    @model_validator(mode="before")
    @classmethod
    def _refuse_removed_cost_filters(cls, data):
        """Unknown fields are ignored by default; ignoring these would widen what gets deleted."""
        from hermes_cli.session_filters import REMOVED_COST_FILTERS, removed_cost_filter_error
        for name in REMOVED_COST_FILTERS:
            if isinstance(data, dict) and data.get(name) is not None:
                raise ValueError(removed_cost_filter_error(name))
        return data

class CronJobCreate(BaseModel):
    paused: StrictBool = False
    paused_reason: Optional[str] = None
    prompt: str = ""
    schedule: str
    name: str = ""
    deliver: str = "local"
    # Finite repeat count (runs N times then completes); None = unlimited. Accepts the
    # same user-facing strings the CLI accepts ('forever'/'once'/'3'). Normalization and
    # validation happen in cron.jobs.create_job via normalize_repeat_value — the shared
    # chokepoint with the CLI and update paths — so an unparseable value 400s there.
    repeat: Optional[int | str] = None
    skills: Optional[list[str]] = None
    model: Optional[str] = None
    provider: Optional[str] = None
    base_url: Optional[str] = None
    script: Optional[str] = None
    context_from: Optional[Any] = None
    enabled_toolsets: Optional[list[str]] = None
    workdir: Optional[str] = None
    no_agent: bool = False
    # Validated in cron.jobs.create_job (unknown IANA zone / out-of-range grace -> 400).
    timezone: Optional[str] = None
    grace_minutes: Optional[int | str] = None
    # Missed-run policy: true runs one catch-up, false skips; omitted follows the default.
    catch_up: Optional[StrictBool] = None
    # Header/footer wrapping: None inherits cron.wrap_response; a bool overrides it per job.
    wrap_response: Optional[StrictBool] = None

class CronJobUpdate(BaseModel):
    updates: dict

class AutomationBlueprintInstantiate(BaseModel):
    blueprint: str  # blueprint key, e.g. "morning-brief"
    values: dict[str, Any] = {}  # filled slot values from the form

class MCPServerCreate(BaseModel):
    name: str
    url: Optional[str] = None
    command: Optional[str] = None
    args: list[str] = []
    env: dict[str, str] = {}  # KEY=VALUE for stdio servers (API keys, etc.)
    auth: Optional[str] = None  # "none" | "oauth" | "header" | None
    # One-time provisioning input; persisted only to the profile's .env.
    bearer_token: Optional[SecretStr] = None
    enabled: bool = True  # False saves the entry without starting it until the user turns it on
    sampling: bool = True  # False saves the entry without the server's use of the user's model
    profile: Optional[str] = None

class MCPServersReplace(BaseModel):
    # Whole-map replace (name → raw config) for the GUI mcp.json editor.
    servers: dict[str, dict[str, Any]] = {}
    profile: Optional[str] = None

class MCPEnabledToggle(BaseModel):
    enabled: bool
    profile: Optional[str] = None

class MCPServerToolsUpdate(BaseModel):
    include: Optional[list[str]] = None
    exclude: Optional[list[str]] = None
    profile: Optional[str] = None

class PairingApprove(BaseModel):
    platform: str
    code: str = ""
    request_id: str = ""
    profile: Optional[str] = None

class PairingRevoke(BaseModel):
    platform: str
    user_id: str
    profile: Optional[str] = None

class WebhookCreate(BaseModel):
    name: str
    description: Optional[str] = None
    events: list[str] = []
    prompt: Optional[str] = None
    script: Optional[str] = None
    skills: list[str] = []
    deliver: str = "log"
    deliver_only: bool = False
    deliver_chat_id: Optional[str] = None
    secret: Optional[str] = None  # omit to auto-generate
    # Omitted: new routes are pinned to generic, an edit keeps the stored pin.
    signature: Optional[Literal["generic", "github", "gitlab", "linear"]] = None

class WebhookEnabledToggle(BaseModel):
    enabled: bool

class CredentialPoolAdd(BaseModel):
    provider: str
    api_key: str  # OAuth pooling stays CLI-only (needs an interactive browser flow)
    label: Optional[str] = None

class MemoryProviderSelect(BaseModel):
    provider: str  # "" or "built-in" disables the external provider

class MemoryReset(BaseModel):
    target: str = "all"  # "all" | "memory" | "user"

class BackupRequest(BaseModel):
    output: Optional[str] = None  # defaults to a timestamped zip in the home dir
    # `hermes backup --routines-paused`: the archive's jobs arrive paused on any receiver (a transfer).
    routines_paused: bool = False

class ImportRequest(BaseModel):
    archive: str
    # --force: the spawned `hermes import` has stdin=DEVNULL, so its "Continue? [y/N]" prompt would
    # hit EOF and abort; the dashboard confirms in its own modal.
    force: bool = False
    # --keep-host: replace the agent but keep what its host provisioned (Hermes Cloud transfer/undo).
    keep_host: bool = False
    # The same key again answers with the import it started (web_routers/import_ops.py).
    request_key: Optional[str] = None

class HookCreate(BaseModel):
    event: str
    command: str
    matcher: Optional[str] = None
    timeout: Optional[int] = None
    # Also write the consent allowlist entry; without it the hook won't fire until approved.
    approve: bool = True

class HookDelete(BaseModel):
    event: str
    command: str

class SkillInstallRequest(BaseModel):
    identifier: str
    profile: Optional[str] = None

class SkillUninstallRequest(BaseModel):
    name: str
    profile: Optional[str] = None

class SkillUpdateOneRequest(BaseModel):
    name: str
    profile: Optional[str] = None

class SkillsUpdateRequest(BaseModel):
    profile: Optional[str] = None

class ProfileCreate(BaseModel):
    name: str
    soul: Optional[str] = None
    clone_from: Optional[str] = None
    clone_from_default: bool = False  # legacy clients; new ones send clone_from explicitly
    clone_all: bool = False
    # Opt-in: also copy the source's messaging channels (bot tokens, allowlists, platform sections).
    # Default False — a copied bot credential makes two profiles collide over one bot.
    clone_channels: bool = False
    no_skills: bool = False
    description: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    # Profile-builder additions, applied best-effort AFTER the profile dir exists (a hiccup never 500s).
    mcp_servers: list[MCPServerCreate] = []
    keep_skills: list[str] = []  # skills to KEEP: non-empty = replace semantics (unlisted seeded ones disabled)
    # The Desktop bot page's "Share keys & accounts" defaults (hermes_cli.profile_provision).
    mirror_credentials: bool = True
    share_auth: bool = True
    # Installed async via `hermes -p <name> skills install` (skills_hub.SKILLS_DIR is import-time-bound,
    # so HERMES_HOME can't redirect it); PIDs go back for the UI to poll.
    hub_skills: list[str] = []

class ProfileCatalogInstall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    display_name: Optional[str] = None
    expected_version: Optional[str] = None
    expected_sha: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    use_model_key: bool = False  # copy the selected model's key to this one agent

    @field_validator("use_model_key", mode="before")
    @classmethod
    def _only_true(cls, value: Any) -> bool:
        return value is True  # never read a copy of a key into "true" or 1

    @field_validator("display_name")
    @classmethod
    def _display_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        title = value.strip()
        if not value.isprintable() or not 1 <= len(title) <= 64:
            raise ValueError("Use 1 to 64 printable characters on one line for the display name.")
        return title


class ProfileCatalogSetup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    plugin: str = Field(min_length=1)
    ref: str = Field(pattern=r"^[0-9a-f]{40}$")
    phase: Literal["prepare", "verify", "approve"]
    outcome: Literal["done", "declined", "failed", "uncertain", "restart_required"] = "done"
    expected_token: Optional[str] = Field(default=None, pattern=r"\S")
    capabilities: Optional[list[str]] = None
    installed_ref: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{40}$")


class ProfileCatalogUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    name: str
    expected_token: str = Field(pattern=r"\S")
    keep_running: list[str] = []  # changed routines the user chose to leave on
    accept_source: bool = False  # a yes to the repository the agent now comes from


class ProfileRename(BaseModel):
    new_name: str

class ProfileExport(BaseModel):
    extra_files: dict[str, str] = {}  # extra root-level files, filename → text
    output: str = ""  # archive path; empty → a staging path under HERMES_HOME

class ProfileImport(BaseModel):
    archive: str  # profile .tar.gz on the backend's filesystem
    name: Optional[str] = None  # overrides the name inferred from the archive root

class ProfileSoulUpdate(BaseModel):
    content: str

class ProfileActiveUpdate(BaseModel):
    name: str

class ProfileDescriptionUpdate(BaseModel):
    description: str = ""

class ProfileModelUpdate(BaseModel):
    provider: str
    model: str

class ProfileDescribeAuto(BaseModel):
    overwrite: bool = False

class SkillToggle(BaseModel):
    name: str
    enabled: bool
    profile: Optional[str] = None
    path: Optional[str] = None

class SkillLock(BaseModel):
    name: str
    locked: bool
    profile: Optional[str] = None
    path: Optional[str] = None

class SkillCreate(BaseModel):
    name: str
    content: str
    category: Optional[str] = None
    profile: Optional[str] = None

class SkillContentUpdate(BaseModel):
    name: str
    content: str
    profile: Optional[str] = None
    path: Optional[str] = None

class ToolsetToggle(BaseModel):
    enabled: bool
    profile: Optional[str] = None

class ToolsetProviderSelect(BaseModel):
    provider: str
    # Web-only scope 'search' | 'extract'; omitted → whole-provider (legacy web.backend path).
    capability: Optional[str] = None
    profile: Optional[str] = None

class ToolsetModelSelect(BaseModel):
    model: str
    provider: Optional[str] = None
    profile: Optional[str] = None

class ToolsetEnvUpdate(BaseModel):
    env: dict[str, str]
    profile: Optional[str] = None

class ToolsetPostSetup(BaseModel):
    key: str
    profile: Optional[str] = None

class TerminalBackendSelect(BaseModel):
    backend: str
    profile: Optional[str] = None

class DelegationBackendSelect(BaseModel):
    backend: str
    profile: Optional[str] = None

class DelegationModelMapUpdate(BaseModel):
    options: list[dict[str, Any]]
    default: Optional[str] = None
    profile: Optional[str] = None

class DelegationProfileRoutesUpdate(BaseModel):
    profiles: list[dict[str, Any]]
    default: Optional[str] = None
    profile: Optional[str] = None

class RawConfigUpdate(BaseModel):
    yaml_text: str
    profile: Optional[str] = None

class ThemeSetBody(BaseModel):
    name: str

class FontSetBody(BaseModel):
    font: str

class _PluginCapabilityConsentBody(BaseModel):
    sha: str
    hash: str


class _AgentPluginInstallBody(BaseModel):
    identifier: str
    force: bool = False
    enable: bool = True
    # Install by curated-catalog name (resolves repo + pinned SHA server-side).
    catalog_name: Optional[str] = None
    # Pin a custom source to one full 40-hex commit SHA (same contract as ``--ref``).
    ref: Optional[str] = None
    inspected_sha: Optional[str] = None
    capability_consent: Optional[_PluginCapabilityConsentBody] = None

class _PluginProvidersPutBody(BaseModel):
    memory_provider: Optional[str] = None
    context_engine: Optional[str] = None

class _PluginVisibilityBody(BaseModel):
    hidden: bool

class _PluginAutoUpdateBody(BaseModel):
    enabled: bool



class CloudMachinesRefresh(BaseModel):
    """``POST /api/cloud/machines/refresh``: one account, or every account when omitted."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    accountId: Optional[str] = Field(None, min_length=1, max_length=512)


class CloudAgentTokenRequest(BaseModel):
    """``POST /api/cloud/agents/{id}/token``: ``rejectedToken`` names the pass the machine just
    answered 401 to, so the answer is never that pass again."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    rejectedToken: Optional[str] = Field(None, max_length=16384)
