"""The Connect card: apps to sign in to, MCP servers to set up, catalog plugins and skills to install, and the
browsable list of apps.

One card is one connection operation (``tools/connectors/operation.py``), which owns every row's state. A row is
answered by its own actions, so one app never waits for another.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from hermes_cli.plugin_install_phase import InstallPhase
from tools.cards.model import CardAction, CardFact, CardField, CardLink, CardModel, CardView, card_type


class ConnectionTargetKind(StrEnum):
    connector = "connector"
    mcp = "mcp"
    # ``manage_catalog`` rows: a catalog plugin (may bring MCP tools and/or skills) or a skill.
    plugin = "plugin"
    skill = "skill"


class ConnectionTargetAction(StrEnum):
    authorize = "authorize"
    connect = "connect"
    disable = "disable"
    enable = "enable"
    install = "install"
    reconnect = "reconnect"
    remove = "remove"


class ConnectionTargetState(StrEnum):
    """``tools/connectors/contract.py::TargetState``."""

    pending = "pending"
    initiated = "initiated"
    connected = "connected"
    skipped = "skipped"
    failed = "failed"
    expired = "expired"
    not_connected = "not_connected"


class ConnectionTargetEnvField(CardModel):
    """One credential an MCP install still needs; the card renders a field per entry and sends the
    values back with the approval."""

    name: str
    required: bool
    secret: bool
    default: str
    prompt: str | None = None


class CatalogTier(StrEnum):
    official = "official"
    verified = "verified"
    community = "community"


class CatalogAppState(StrEnum):
    """The desktop app a catalog plugin drives, from its ``hermes_platform`` declaration."""

    present = "present"
    missing_app = "missing_app"
    app_not_running = "app_not_running"
    unknown = "unknown"


class CatalogScanStatus(StrEnum):
    passed = "passed"
    warnings = "warnings"
    failed = "failed"


class CatalogScan(CardModel):
    """The catalog's security scan of the pinned commit; read-only on the card."""

    status: CatalogScanStatus
    summary: str


class CatalogApproved(CardModel):
    """The non-secret Advanced choices the user approved on a catalog row; a Try again after the
    operation settled repeats them."""

    force: bool
    enable: bool
    ref: str | None = None


class CatalogServerError(CardModel):
    """An MCP server an installed plugin brought that did not connect, with the raw reason."""

    name: str
    error: str


class ConnectionTargetLaunchKind(StrEnum):
    remote = "remote"
    stdio = "stdio"


class ConnectionTargetLaunch(CardModel):
    """What an MCP row will run (``stdio`` command line) or contact (``remote`` URL); scrubbed
    display text, never env values or headers."""

    kind: ConnectionTargetLaunchKind
    target: str
    # stdio only: the names of the env vars the entry adds to the child (values never ride here).
    env: list[str] | None = None
    # stdio only: the configured working directory, when one is set.
    cwd: str | None = None
    # MCP update only: the previous scrubbed target so the card shows an old -> new diff.
    previous_target: str | None = None


class ConnectionOperationTarget(CardModel):
    """``Target.snapshot``: the link minted up front rides here, never in the model result. ``extra``
    keys a leg records (``tools``, ``hint``) are typed here as they appear."""

    name: str
    kind: ConnectionTargetKind
    action: ConnectionTargetAction
    state: ConnectionTargetState
    # ``Target.resolved``: the row needs nothing more from the user (a failed catalog row counts).
    resolved: bool | None = None
    detail: str | None = None
    instructions: str | None = None
    discovery_error: str | None = None
    connect_url: str | None = None
    # The vendor account a managed mint created or observed; never the desktop transport's id.
    connection_id: str | None = None
    # The name of the one hosted account this row connects or repairs.
    alias: str | None = None
    attempt: str | None = None
    # Present only on an MCP install that is waiting for credentials.
    required_env: list[ConnectionTargetEnvField] | None = None
    # MCP rows only: shown on the card before the user approves.
    launch: ConnectionTargetLaunch | None = None
    tools: list[str] | None = None
    tool_count: int | None = None
    tools_listing: str | None = None
    server_instructions: str | None = None
    update: bool | None = None
    disabled: bool | None = None
    removed: bool | None = None
    hint: str | None = None
    # Catalog rows (kind ``plugin`` / ``skill``) only; field set agreed in CATALOG-ROW-CONTRACT.md.
    display: str | None = None
    description: str | None = None
    tier: CatalogTier | None = None
    platforms: list[str] | None = None
    repo: str | None = None
    sha: str | None = None
    subdir: str | None = None
    scan: CatalogScan | None = None
    # The Hermes version range the plugin needs; its env vars ride in ``required_env``.
    requires_hermes: str | None = None
    has_desktop_half: bool | None = None
    # The profile the row installs into; absent when the chat's home is no named profile.
    target_profile: str | None = None
    app_state: CatalogAppState | None = None
    # On an installed skill row: the qualified skill name the model can now load.
    skill: str | None = None
    phase: InstallPhase | None = None
    approved: CatalogApproved | None = None
    # Facts on an installed row, drawn by the card (``detail`` words them for the model).
    enabled: bool | None = None
    missing_env: list[str] | None = None
    server_errors: list[CatalogServerError] | None = None
    already_installed: bool | None = None
    # Installed skill row from an optional-skill stub that pulls a third-party repo live: that repo.
    upstream_repo: str | None = None


class ConnectionDisplay(CardModel):
    """``manage_connections`` action ``display``: the list of apps, with these slugs pinned as Suggested."""

    suggested: list[str]


class ConnectData(CardModel):
    op_id: str
    # Empty on a display card.
    targets: list[ConnectionOperationTarget]
    # The rows whose run is being carried out; they take no second press meanwhile.
    working: list[str] = Field(default_factory=list)
    display: ConnectionDisplay | None = None


# Row actions are ``<verb>:<target name>``; the rest act on the whole card.
RUN, SKIP = "run", "skip"
SKIP_REST, CONTINUE, SAY = "skip_rest", "continue", "say"

SAID = "said"

# The Advanced choices of a catalog row (CATALOG-ROW-CONTRACT.md), beside its credentials.
_CATALOG_SWITCHES = {"enable": True, "force": False, "agent_half": True, "desktop_half": True}
_CATALOG_TEXTS = ("ref", "target_profile")

_ENDED = frozenset({ConnectionTargetState.connected, ConnectionTargetState.skipped, ConnectionTargetState.not_connected})
_FAILED = frozenset({ConnectionTargetState.failed, ConnectionTargetState.expired})


def field_id(name: str, target: str) -> str:
    return f"{name}:{target}"


def is_catalog(target: ConnectionOperationTarget) -> bool:
    return target.kind in (ConnectionTargetKind.plugin, ConnectionTargetKind.skill)


def _can_run(target: ConnectionOperationTarget, working: list[str]) -> bool:
    """Whether a press on the row starts something: consent to a waiting one, or Try again on a failed one."""
    if target.name in working:
        return False
    if target.state != ConnectionTargetState.pending:
        return target.state in _FAILED
    # A hosted app, and a sign-in to a saved MCP server, have their link made without a press.
    signs_in = target.kind == ConnectionTargetKind.connector or (
        target.action == ConnectionTargetAction.authorize and not target.required_env)
    return not signs_in


def _fields(target: ConnectionOperationTarget) -> list[CardField]:
    fields = [CardField(id=field_id(env.name, target.name), label=env.prompt or env.name,
                        kind="secret" if env.secret else "text", required=env.required,
                        value=None if env.secret else env.default)
              for env in target.required_env or ()]
    if is_catalog(target):
        fields += [CardField(id=field_id(name, target.name), label=name.replace("_", " "), kind="toggle", value=value)
                   for name, value in _CATALOG_SWITCHES.items()]
        fields += [CardField(id=field_id(name, target.name), label=name.replace("_", " "), kind="text")
                   for name in _CATALOG_TEXTS]
    return fields


def _title(targets: list[ConnectionOperationTarget]) -> str:
    verb = "update" if all(t.update for t in targets) else targets[0].action.value
    return f"{verb.capitalize()} {', '.join(t.display or t.name for t in targets)}"


def _view(data: ConnectData) -> CardView:
    if data.display is not None:
        return CardView(
            title="Connect your apps",
            fields=[CardField(id=SAID, label="Or say what you need", kind="text", required=True)],
            actions=[CardAction(id=SAY, label="Send", role="secondary"),
                     CardAction(id=CONTINUE, label="Continue", role="decline", fields=[])])
    fields: list[CardField] = []
    actions: list[CardAction] = []
    for target in data.targets:
        if _can_run(target, data.working):
            mine = _fields(target)
            fields += mine
            verb = "Try again" if target.state in _FAILED else target.action.value.capitalize()
            actions.append(CardAction(id=f"{RUN}:{target.name}", label=f"{verb}: {target.name}", role="secondary",
                                      fields=[field.id for field in mine]))
        if target.state not in _ENDED:
            actions.append(CardAction(id=f"{SKIP}:{target.name}", label=f"Skip: {target.name}", role="secondary", fields=[]))
    links = [target.connect_url for target in data.targets if target.connect_url]
    return CardView(
        title=_title(data.targets),
        facts=[CardFact(label=target.name, value=target.detail or target.state.value) for target in data.targets],
        fields=fields,
        actions=[*actions, CardAction(id=SKIP_REST, label="Not now", role="secondary", fields=[]),
                 CardAction(id=CONTINUE, label="Continue", role="decline", fields=[])],
        link=CardLink(label="Open in browser", url=links[0]) if len(links) == 1 else None)


CONNECT = card_type("connect", data=ConnectData, view=_view)
