"""Contracts for ``methods_profiles``, ``methods_vault``, ``methods_complete``,
``methods_session_foreign`` and ``methods_subagents``.

Profiles are the ws twin of the dashboard's ``/api/profiles``; the vault handlers are the
Desktop's Settings → Credential Vault door (metadata only — a secret never appears in a result);
completions feed the composer popovers; ``session.foreign.*`` browses Claude Code / Codex
histories on the serving backend; ``subagent.*`` is the session-scoped roster of live children.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from hermes_cli.profile_provision import ProfileCreateReceipt

from .base import JsonValue, Params, Result, WireEnum
from .common import OpenModel, ProfileParams, SessionParams, SubagentStatus
from .config_free_tier_control import ModelOptionProvider
from .registry import method

# ── completions / paste / model keys (methods_complete) ───────────────────────────────────────


class CompletionItem(Result):
    """One popover row; ``kind`` rides only on slash completions (command vs skill)."""

    text: str
    display: str = ""
    meta: str = ""
    kind: str | None = None


class CompletionItemsResult(Result):
    items: list[CompletionItem] = Field(default_factory=list)


class CompletePathParams(ProfileParams):
    """``word`` is the token under the cursor (``@`` prefix = context reference); ``cwd`` /
    ``session_id`` pick the directory the listing resolves against. ``draft`` marks an unsent chat: its
    ``cwd`` / ``cwd_explicit`` are the ones its ``session.create`` will carry, so both use one folder."""

    word: str | None = None
    cwd: str | None = None
    session_id: str | None = None
    draft: bool | None = None
    cwd_explicit: bool | None = None


method("complete.path", params=CompletePathParams, result=CompletionItemsResult,
       doc="Path / @-reference completions for the composer (files, folders, profiles, plugin providers).")


class CompleteSlashParams(Params):
    """``session_id`` binds skill completions to that session's profile and workspace (project skills);
    ``profile`` scopes a session-less request (a new-chat draft)."""

    text: str | None = None
    session_id: str | None = None
    profile: str | None = None


class CompleteSlashResult(Result):
    """``replace_from`` is the column the accepted item replaces from."""

    items: list[CompletionItem] = Field(default_factory=list)
    replace_from: int | None = None


method("complete.slash", params=CompleteSlashParams, result=CompleteSlashResult,
       doc="Ranked slash-command / skill completions for a ``/`` token.")


class PasteCollapseParams(Params):
    text: str | None = None


class PasteCollapseResult(Result):
    placeholder: str
    path: str
    lines: int


method("paste.collapse", params=PasteCollapseParams, result=PasteCollapseResult,
       doc="Spill a large paste to a file and hand back the inline placeholder.")


class ModelSaveKeyParams(Params):
    slug: str
    api_key: str
    session_id: str | None = None


class ModelSaveKeyResult(Result):
    provider: ModelOptionProvider


method("model.save_key", params=ModelSaveKeyParams, result=ModelSaveKeyResult,
       doc="Save an API key for a provider and return its refreshed inventory row.")


class ModelDisconnectParams(Params):
    slug: str
    session_id: str | None = None


class ModelDisconnectResult(Result):
    slug: str
    name: str
    disconnected: bool


method("model.disconnect", params=ModelDisconnectParams, result=ModelDisconnectResult,
       doc="Remove every credential (env keys and OAuth state) for a provider.")


# ── profiles (methods_profiles) ───────────────────────────────────────────────────────────────


class ProfileSessionPreview(Result):
    """Newest human-facing session of a profile (``_latest_profile_session_rows``)."""

    id: str
    title: str = ""
    preview: str = ""
    started_at: float | int = 0
    last_active: float | int = 0
    message_count: int = 0
    live_message_count: int | None = None


class ProfileWorkerSession(Result):
    """Newest kanban/tool worker row, so rosters can show a profile as working."""

    id: str
    source: str = ""
    title: str = ""
    last_active: float | int = 0


class ProfileCanonicalSession(Result):
    """The profile's "Bot Chat" registry row; ``resolved_id`` is the live compression tip and
    ``earlier_ids`` every other id the chat was stored under (absent on older gateways)."""

    id: str
    resolved_id: str
    root_title: str = ""
    title: str = ""
    preview: str = ""
    started_at: float | int = 0
    last_active: float | int = 0
    message_count: int = 0
    live_message_count: int | None = None
    earlier_ids: list[str] = []
    # The tip's shared read state (absent on older gateways): its watermark and the listing's unread rule.
    unread: bool = False
    last_read_at: float | None = None


class ProfileRow(Result):
    """One roster row; the session fields are present only with ``include_sessions``."""

    name: str
    path: str
    is_default: bool = False
    model: str | None = None
    provider: str | None = None
    description: str = ""
    display_name: str = ""
    display_name_from_machine: bool = False
    skill_count: int = 0
    previous_names: list[str] = Field(default_factory=list)
    last_session: ProfileSessionPreview | None = None
    worker_session: ProfileWorkerSession | None = None
    canonical_session: ProfileCanonicalSession | None = None
    ui_meta_revisions: dict[str, int] = Field(default_factory=dict)
    ui_meta: dict[str, JsonValue] | None = None
    has_avatar: bool = False


class ProfilesListParams(ProfileParams):
    include_sessions: bool | str | None = None


class ProfilesListResult(Result):
    """``bot_mode_protocol`` tells clients this backend injects the teammate protocol itself;
    ``install_id`` (as on ``/api/status``) names the machine that answered."""

    profiles: list[ProfileRow] = Field(default_factory=list)
    bot_mode_protocol: bool = True
    install_id: str = ""


method("profiles.list", params=ProfilesListParams, result=ProfilesListResult,
       doc="Roster of profiles with previews so a client paints without N follow-up calls.")


class ProfilesCreateParams(ProfileParams):
    """``clone_from`` omitted = fresh profile + bundled skills (with ``clone_all``: a full copy of the
    active profile, no bundled skills); ``mirror_credentials`` and
    ``share_auth`` default on (the bot page's defaults) so a headless bot has a provider."""

    name: str
    description: str | None = None
    clone_from: str | None = None
    clone_all: bool | str | None = None
    clone_channels: bool | str | None = None
    no_skills: bool | str | None = None
    no_alias: bool | str | None = None
    soul: str | None = None
    model: str | None = None
    provider: str | None = None
    share_auth: bool | str | None = None
    mirror_credentials: bool | str | None = None
    # ``hermes profile create`` through the gateway: ``--clone`` (copy the caller's profile),
    # ``--sync-imports``, and ``report`` (return the receipt the CLI prints).
    clone_config: bool | str | None = None
    sync_imports: bool | str | None = None
    report: bool | str | None = None


class ProfileMirrored(Result):
    """What was copied from the launch profile; ``auth`` is ``"shared"`` when the new profile has no
    auth.json of its own and reads the default root's."""

    env: bool = False
    auth: bool | Literal["shared"] = False
    model_inherited: bool = False
    voice: bool = False


class ProfilesCreateResult(Result):
    ok: bool = True
    name: str
    path: str
    soul_written: bool = False
    model_set: bool = False
    mirrored: ProfileMirrored
    warnings: list[str] = []  # best-effort steps that did not fully apply (create still succeeded)
    # With ``report``: what ``hermes profile create`` prints. One definition, shared with the CLI that reads it.
    receipt: ProfileCreateReceipt | None = None


method("profiles.create", params=ProfilesCreateParams, result=ProfilesCreateResult,
       doc="Create a profile (ws twin of POST /api/profiles), mirroring launch credentials by default.")


class ProfileNameParams(ProfileParams):
    name: str | None = None


class CapabilityEntry(Result):
    name: str
    enabled: bool = True


class ToolsetEntry(CapabilityEntry):
    label: str = ""
    description: str = ""
    tool_count: int = 0


class McpServerEntry(CapabilityEntry):
    transport: str = "stdio"


class ProfileModelPin(Result):
    provider: str = ""
    default: str = ""


class ProfilesDescribeResult(Result):
    """Editor snapshot; ``toolsets_pinned`` says whether ``tools.enabled_toolsets`` is explicit."""

    name: str
    description: str = ""
    soul: str = ""
    model: ProfileModelPin
    skills: list[CapabilityEntry] = Field(default_factory=list)
    toolsets: list[ToolsetEntry] = Field(default_factory=list)
    toolsets_pinned: bool = False
    # Whether profiles.configure takes ``offered_toolsets`` (params forbid unknown keys on older gateways).
    takes_offered_toolsets: bool = False
    mcp_servers: list[McpServerEntry] = Field(default_factory=list)


method("profiles.describe", params=ProfileNameParams, result=ProfilesDescribeResult,
       doc="Everything the profile editor shows: soul, model pin, skills, toolsets, MCP servers.")


class ProfilesConfigureParams(ProfileParams):
    """Sections are independent; ``ui_meta_expected_revisions`` is a per-key compare-and-swap."""

    name: str | None = None
    ui_meta: dict[str, JsonValue] | None = None
    ui_meta_expected_revisions: dict[str, int] | None = None
    soul: str | None = None
    description: str | None = None
    model: str | None = None
    provider: str | None = None
    confirm_expensive_model: bool | str | None = None
    disabled_skills: list[str] | None = None
    enabled_toolsets: list[str] | None = None
    # The toolset rows the editor displayed: an unchecked one is an opt-out, an unseen plugin is not.
    offered_toolsets: list[str] | None = None
    enabled_mcp_servers: list[str] | None = None


class UiMetaConflict(Result):
    expected: JsonValue = None
    actual: int = 0


class ProfilesConfigureApplied(Result):
    """Per-section outcome; only the sections the request carried are present."""

    ui_meta: bool | None = None
    ui_meta_revisions: dict[str, int] | None = None
    ui_meta_conflicts: dict[str, UiMetaConflict] | None = None
    soul: bool | None = None
    description: bool | None = None
    model: bool | None = None
    skills: bool | None = None
    toolsets: bool | None = None
    mcp_servers: bool | None = None


class ProfilesConfigureResult(Result):
    """``confirm_required`` mirrors ``config.set``: a guarded model pick wrote nothing yet."""

    ok: bool
    applied: ProfilesConfigureApplied
    confirm_required: bool | None = None
    confirm_message: str | None = None


method("profiles.configure", params=ProfilesConfigureParams, result=ProfilesConfigureResult,
       doc="Editor Save: apply any subset of a profile's sections and report each one.")


class ProfilesSetAssetParams(ProfileParams):
    """``data`` is a data URL or bare base64 (PNG/JPEG/WebP, sniffed); ``clear`` deletes instead."""

    name: str | None = None
    asset: str | None = None
    data: str | None = None
    clear: bool | str | None = None


class ProfilesSetAssetResult(Result):
    ok: bool = True
    asset: str
    size: int = 0
    removed: int | None = None


method("profiles.set_asset", params=ProfilesSetAssetParams, result=ProfilesSetAssetResult,
       doc="Store or clear a profile asset (avatar) atomically.")


class ProfilesGetAssetParams(ProfileParams):
    name: str | None = None
    asset: str | None = None


class ProfilesGetAssetResult(Result):
    """Absent is ``found: false``, not an error."""

    found: bool
    mime: str | None = None
    size: int | None = None
    data: str | None = None


method("profiles.get_asset", params=ProfilesGetAssetParams, result=ProfilesGetAssetResult,
       doc="A profile asset as a data URL.")


# ── onboarding (methods_onboarding) ───────────────────────────────────────────────────────────


class OnboardingStateParams(ProfileParams):
    """``assume_fresh``: the unpackaged desktop's ``--fresh-install`` launch; the backend treats this
    machine as one that never used Hermes. Packaged builds never send it."""

    assume_fresh: bool = False
    sessionless: bool = False


class OnboardingRunStateResult(Result):
    """``run``: onboarding opens on this launch (root config ``onboarding.run``, else a machine that
    never used Hermes). ``eligible``: this is the desktop's local backend and the welcome trial or a
    configured provider can carry the first chat.
    ``session_id``: the stored id of the onboarding chat still in progress, so a relaunch reopens it;
    ``run_id``: that run's id, which ``onboarding.ended`` names."""

    run: bool
    eligible: bool
    session_id: str | None = None
    run_id: str | None = None
    step: Literal["preferences", "model"] = "preferences"
    started: bool = False


method("onboarding.state", params=OnboardingStateParams, result=OnboardingRunStateResult,
       doc="Whether desktop first-run onboarding is due, and the chat in progress; reads the root profile's config.")


class OnboardingSetRunParams(ProfileParams):
    """``mark_profile_offered`` also latches ``onboarding.seen.profile_build_offered`` in the root config,
    so the first chat after onboarding gets the plain intro instead of the profile offer."""

    run: bool
    mark_profile_offered: bool = False
    sessionless: bool = False
    step: Literal["preferences", "model"] | None = None
    restart: bool = False


method("onboarding.set_run", params=OnboardingSetRunParams, result=OnboardingRunStateResult,
       doc="Write onboarding.run in the root profile's config.yaml; answers the new state.")


class OnboardingFactsSource(WireEnum):
    local = "local"
    remote = "remote"


class OnboardingStartParams(Params):
    """``rerun``: start a new onboarding chat even when one is in progress (Settings, Run onboarding
    again; it never claims the welcome trial). ``fresh_launch``: the app's once-per-launch start; a run
    the app was closed on does not count, so its chat is deleted and the run starts over.
    ``facts_source``: whether the backend runs on the user's own computer. ``locale``: the desktop's UI
    language, preferred over the backend OS locale. ``assume_fresh``: as on ``onboarding.state``. A new
    run on a first install claims the welcome trial before its chat exists; a failed claim is error
    5079 and leaves no guest and no chat. A claim that is blocked (another install took the trial) with
    no trial or provider to run on is error 5080 and opens no chat."""

    rerun: bool = False
    fresh_launch: bool = False
    assume_fresh: bool = False
    facts_source: OnboardingFactsSource = OnboardingFactsSource.local
    locale: str | None = None


class OnboardingStartResult(Result):
    """``session_id`` is the runtime id the client attaches to; ``resumed`` is true when an onboarding
    chat already in progress was reopened instead of a new one started. ``run_id`` names the run in
    ``onboarding.ended``."""

    session_id: str
    stored_session_id: str
    resumed: bool
    run_id: str


method("onboarding.start", params=OnboardingStartParams, result=OnboardingStartResult,
       doc="Open the onboarding chat in the default profile: create it, write its run record and play the opening.")


class OnboardingSkipParams(SessionParams):
    pass


class OnboardingSkipResult(Result):
    skipped: bool


method("onboarding.skip", params=OnboardingSkipParams, result=OnboardingSkipResult,
       doc="Skip setup: end the session's onboarding run and close the card that waits.")


# ── vault (methods_vault) ─────────────────────────────────────────────────────────────────────


class VaultKind(WireEnum):
    login = "login"
    payment = "payment"
    address = "address"


class VaultItem(Result):
    """Metadata-only view (``VaultItemMeta.to_dict`` + ``backend``); never a secret."""

    id: str
    kind: str
    label: str
    origin: str | None = None
    created_at: str = ""
    identifier: str | None = None
    identifier_type: str | None = None
    has_otp: bool | None = None
    allowed_origins: list[str] | None = None
    revision: int | None = None
    backend: str


class VaultListResult(Result):
    items: list[VaultItem] = Field(default_factory=list)


method("vault.list", params=ProfileParams, result=VaultListResult,
       doc="Metadata-only listing across the local vault and every unlocked password manager.")


class VaultSource(Result):
    name: str
    display_name: str
    enabled: bool
    needs_unlock: bool
    unlocked: bool
    installed: bool


class VaultSourcesResult(Result):
    sources: list[VaultSource] = Field(default_factory=list)


method("vault.sources", params=ProfileParams, result=VaultSourcesResult,
       doc="Status of every login source (local vault + detected password managers).")


class VaultSourceSetParams(ProfileParams):
    name: str | None = None
    enabled: bool | None = None


class VaultSourceSetResult(Result):
    name: str
    enabled: bool


method("vault.source.set", params=VaultSourceSetParams, result=VaultSourceSetResult,
       doc="Enable or disable an external password manager (disabling also locks it).")


class VaultUnlockParams(ProfileParams):
    """The master password is consumed by the manager CLI and never stored or logged."""

    name: str | None = None
    password: str | None = None


class VaultUnlockResult(Result):
    name: str
    unlocked: bool = True


method("vault.unlock", params=VaultUnlockParams, result=VaultUnlockResult,
       doc="Unlock a password manager for this session with its master password.")


class VaultPreviewFillParams(ProfileParams):
    """``target`` is the opaque binding the renderer minted for one in-app browser tab."""

    handle: str
    target: str


class VaultPreviewFillResult(Result):
    """Counts and the page origin only: never a secret."""

    success: bool
    filled_fields: int | None = None
    origin: str | None = None
    error: str | None = None
    error_type: str | None = None


method("vault.preview.fill", params=VaultPreviewFillParams, result=VaultPreviewFillResult,
       doc="Fill a saved login into the in-app browser tab the renderer pinned (never submits).")


class VaultLockParams(ProfileParams):
    name: str | None = None


class VaultLockResult(Result):
    locked: bool = True


method("vault.lock", params=VaultLockParams, result=VaultLockResult,
       doc="Forget a manager's session token (every manager when no name is given).")


class VaultAddParams(ProfileParams):
    """``secret`` goes straight into the encrypted store; the result carries only the new id."""

    kind: VaultKind | None = None
    label: str | None = None
    origin: str | None = None
    secret: dict[str, JsonValue] | None = None


class VaultAddResult(Result):
    id: str


method("vault.add", params=VaultAddParams, result=VaultAddResult,
       doc="Add a login / payment / address item to the local vault.")


class VaultUpdateParams(ProfileParams):
    """A field left out keeps its stored value; ``secret`` is partial: omit ``password`` to keep the
    saved one (an empty ``password`` is rejected, a login needs one), and an empty optional field
    (``otp_secret``, ``address_line2``, ...) removes it. ``kind`` is fixed at creation. The result
    carries only the id. Pass ``revision`` from ``vault.list`` as ``expected_revision`` to
    reject outdated edits (5195)."""

    id: str | None = None
    expected_revision: int | None = None
    label: str | None = None
    origin: str | None = None
    secret: dict[str, JsonValue] | None = None


class VaultUpdateResult(Result):
    id: str


method("vault.update", params=VaultUpdateParams, result=VaultUpdateResult,
       doc="Edit a local vault item in place (fields left out keep their stored values).")


class VaultRemoveParams(ProfileParams):
    id: str | None = None


class VaultRemoveResult(Result):
    removed: bool


method("vault.remove", params=VaultRemoveParams, result=VaultRemoveResult,
       doc="Remove a local vault item by id.")


# ── foreign histories (methods_session_foreign) ───────────────────────────────────────────────


class ForeignSource(WireEnum):
    claude = "claude"
    codex = "codex"


class ForeignSessionRow(Result):
    """``hermes_cli/foreign_sessions_browser.py::list_foreign_sessions`` — ``id`` is an opaque
    handle, never a path."""

    id: str
    source: ForeignSource
    label: str
    title: str = ""
    cwd: str | None = None
    mtime: float
    turn_count: int = 0
    excerpt: str = ""


class SessionForeignListParams(ProfileParams):
    source: ForeignSource | None = None
    offset: int | None = None
    limit: int | None = None


class SessionForeignListResult(Result):
    """``unreadable`` counts logs on this page that failed to parse."""

    sessions: list[ForeignSessionRow] = Field(default_factory=list)
    next_offset: int | None = None
    host: str
    unreadable: int = 0


method("session.foreign.list", params=SessionForeignListParams, result=SessionForeignListResult,
       doc="One page of Claude Code / Codex sessions found on the serving backend.")


class ForeignTurn(Result):
    role: str
    content: str


class SessionForeignIdParams(ProfileParams):
    id: str | None = None


class SessionForeignPreviewResult(Result):
    """Bounded to the last 40 turns / 8000 chars each; ``already_imported`` is the local id."""

    messages: list[ForeignTurn] = Field(default_factory=list)
    total: int = 0
    truncated: bool = False
    already_imported: str | None = None
    cwd: str | None = None


method("session.foreign.preview", params=SessionForeignIdParams, result=SessionForeignPreviewResult,
       doc="Preview a foreign session's tail before importing it.")


class SessionForeignImportResult(Result):
    session_id: str
    already_imported: bool = False


method("session.foreign.import", params=SessionForeignIdParams, result=SessionForeignImportResult,
       doc="Import a foreign session into this profile's history (idempotent per origin).")


# ── subagents (methods_subagents) ─────────────────────────────────────────────────────────────


class SubagentSnapshot(Result):
    """``methods_subagents._SUBAGENT_SNAPSHOT_FIELDS`` projection of one live child record."""

    subagent_id: str
    parent_id: str | None = None
    depth: int | None = None
    goal: str | None = None
    delegation_id: str | None = None
    task_index: int | None = None
    model: str | None = None
    started_at: float | None = None
    status: SubagentStatus | None = None
    tool_count: int | None = None
    last_tool: str | None = None
    accepting_steer: bool | None = None
    #: The child's own stored session (``session.transcript`` reads it by ``subagent_id``); None until it has one.
    child_session_id: str | None = None


class FailedDelegation(Result):
    """``agent.subagents.background.failed_delegations_for_session`` row: one failed task of an async delegation."""

    delegation_id: str
    task_index: int = 0
    status: str
    goal: str = ""
    error: str | None = None
    dispatched_at: float | None = None
    completed_at: float | None = None


class DelegationOutcome(Result):
    """``agent.subagents.background.delegation_outcomes_for_session`` row: one finished task of an async delegation."""

    delegation_id: str
    task_index: int
    status: str


class SubagentListResult(Result):
    """``delegations``: recently failed async delegation tasks for the session (durable store), newest first.
    ``outcomes``: every finished task of the session's recent calls (whole calls only), so a fan-out card
    settles after a process reload; absent from older backends."""

    subagents: list[SubagentSnapshot] = Field(default_factory=list)
    delegations: list[FailedDelegation] = Field(default_factory=list)
    outcomes: list[DelegationOutcome] = Field(default_factory=list)


method("subagent.list", params=SessionParams, result=SubagentListResult,
       doc="Live children owned by this session (other sessions' children never leak).")


class SubagentRosterTask(Result):
    """One live top-level child on ``subagent.roster`` (sidebar hover/focus popover)."""

    subagent_id: str
    goal: str
    status: SubagentStatus
    started_at: float | None


class SubagentRosterEntry(Result):
    session_id: str
    subagents: int = 0
    background: int = 0
    tasks: list[SubagentRosterTask] = Field(default_factory=list)
    loop: bool | None = None  # true: an active /loop, whether or not a run is in progress; absent otherwise


class SubagentRosterResult(Result):
    sessions: list[SubagentRosterEntry] = Field(default_factory=list)
    loops: bool = False  # the loops were read: only then does a row without ``loop`` mean it has none


method("subagent.roster", params=ProfileParams, result=SubagentRosterResult,
       doc="Per-conversation counts of live delegated children and running background processes, plus the "
           "conversations with an active /loop, limited to "
           "conversations stored in the named profile (launch profile when omitted). Needs no attached session.")


class SubagentIdParams(SessionParams):
    subagent_id: str


class SubagentInterruptResult(Result):
    found: bool
    subagent_id: str


method("subagent.interrupt", params=SubagentIdParams, result=SubagentInterruptResult,
       doc="Hard-interrupt one owned child; ``found`` is false when it already finished.")


class SubagentTailResult(Result):
    """``available`` is false while the child has no live transcript yet (or it was cleaned up)."""

    subagent_id: str
    available: bool = False
    text: str = ""
    truncated: bool = False


method("subagent.tail", params=SubagentIdParams, result=SubagentTailResult,
       doc="Last 16KB of an owned child's live transcript.")
