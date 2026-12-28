"""Public event bridge for plugin backends (``plugin_api.py``, slash commands).

A plugin's backend runs inside the gateway process. To push an update to its
OWN desktop half it emits on the app's global event stream — the same stream
``host.onEvent`` subscribes to in the renderer::

    from hermes_cli.plugin_events import broadcast_plugin_event

    broadcast_plugin_event("rss-reader", "feed.updated", {"count": 3})
    # event "plugin.rss-reader.feed.updated" reaches every connected desktop client

The desktop half filters for its own name::

    host.onEvent('plugin.rss-reader.feed.updated', ({ payload }) => …)

This module is the sanctioned door for that: plugin backends must never import
``tui_gateway.server`` privates (``_broadcast_global_event``), whose signature
is core-internal. The ``plugin.`` prefix keeps plugin traffic out of core's own
event names (``skin.changed``, ``session.reclaimed``, …).

Delivery is per process: the frame goes to the clients of the gateway the
caller runs in. Under ``hermes serve`` (the Desktop backend, where plugin
routers, slash commands and the agent turn's tools/hooks run) that is every
connected window; a call from the ``dashboard.turn_isolation`` compute-host
child or a ``plugins.isolation: host`` plugin-host child rides the host channel
to ``hermes serve`` and fans out there. A process with no Desktop client at all
(``hermes gateway run``, ``hermes chat``, cron) has nobody to deliver to: the
call is a logged no-op.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol

if TYPE_CHECKING:
    from fastapi import APIRouter
    from hermes_cli.plugin_sdk.dashboard import DashboardHost
    from hermes_cli.plugins import PluginManager
    from hermes_sdk import Services

logger = logging.getLogger(__name__)

#: Every plugin event name starts with this — core owns all other names.
PLUGIN_EVENT_PREFIX = "plugin."

# Plugin ids are the catalog names (``plugin_catalog._NAME_RE``): lowercase, digits, ``_``/``-``.
# No dot: ``plugin.<id>.`` must be an unambiguous prefix, so an id can never spell a neighbour's
# namespace (``other.x`` would read as plugin ``other``).
_PLUGIN_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
# Dotted hierarchy like core's own names (``display.install.done``): non-empty segments of
# [A-Za-z0-9_-], so ``../x``, ``a..b``, a leading/trailing dot, slashes and whitespace are refused.
_EVENT_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*$")

# Set only inside a ``plugins.isolation: host`` process (``hermes_cli/plugin_host_child.py``):
# client transports and sessions live in the gateway process, so plugin events cross the host channel.
_session_event_forwarder: Optional[Callable[[str, str, str, dict], bool]] = None
_broadcast_event_forwarder: Optional[Callable[[str, str, dict], None]] = None


@dataclass(frozen=True, slots=True)
class SessionSummary:
    session_id: str
    title: str | None
    source: str
    message_count: int


@dataclass(frozen=True, slots=True)
class DashboardServices:
    plugin_id: str
    _host: DashboardHost | None = field(default=None, repr=False, compare=False)

    def _require_host(self) -> DashboardHost:
        if self._host is None:
            raise RuntimeError("Only a mounted dashboard backend has plugin services")
        return self._host

    @property
    def services(self) -> Services:
        """This plugin's own ``Services``, for the profile of the current request.

        Read it inside a request handler. The result stays bound to that profile, so a background task or
        thread may keep using it after the response. Like any plugin's services it stops working, with
        ``RuntimeError``, once the plugin is reloaded or disabled there. Raises ``RuntimeError`` when the
        plugin is not active in the requesting profile. A ``plugin.json`` package may read the secrets its
        ``config_schema`` declares and save the ones marked ``required``."""
        return self._require_host().services()

    def reconcile_platforms(self) -> None:
        """Start, restart or stop this plugin's own gateway platforms after their settings changed.

        Applies to the current request's profile and leaves every other platform alone. Waits for the gateway
        for a few seconds; called on an event loop (an ``async def`` handler) it returns at once and the change
        is applied in the background. Does nothing when no gateway serves the profile. Raises ``RuntimeError``
        when the plugin is not active in the requesting profile."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            wait = True
        else:
            wait = False  # the gateway may need this very loop to answer
        self._require_host().reconcile_platforms(wait=wait)

    def recent_sessions(self, limit: int = 20) -> tuple[SessionSummary, ...]:
        """List visible sessions under the request's profile, not the profile that imported the router."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Session limit must be between 1 and 100")
        from persistence.conversation.sessions import (
            INTERNAL_LISTING_SOURCES,
            SessionOrder,
            SessionQuery,
            SessionWindow,
        )
        from persistence_assembly import open_persistence_reader, profile_scope, store_exists

        scope = profile_scope()
        if not store_exists(scope):
            return ()
        with open_persistence_reader(scope.profile_dir) as reader:
            entries = reader.sessions.list_sessions(
                SessionQuery(exclude_sources=INTERNAL_LISTING_SOURCES, order=SessionOrder.LAST_ACTIVE),
                SessionWindow(limit),
                compact_rows=True,
                include_preview=False,
            )
            return tuple(SessionSummary(str(e.session.session_id), e.session.title, e.session.source,
                                        e.session.message_count) for e in entries)


class DashboardBackend(Protocol):
    def build_router(self, services: DashboardServices) -> APIRouter: ...


def dashboard_router(module: ModuleType, plugin_id: str, host: DashboardHost | None = None) -> APIRouter:
    """Accept a backend factory or a legacy router, never both."""
    from fastapi import APIRouter

    backend: DashboardBackend | None = vars(module).get("dashboard_backend")
    router = vars(module).get("router")
    if backend is not None:
        if router is not None:
            raise ValueError("Export either dashboard_backend or router")
        router = backend.build_router(DashboardServices(plugin_id, host))
    if not isinstance(router, APIRouter):
        raise TypeError("Expected a dashboard APIRouter")
    return router


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """One registered tool and its toolset."""

    name: str
    toolset: str
    description: str


@dataclass(frozen=True, slots=True)
class RegisteredPlugin:
    """One discovered plugin and whether it is enabled."""

    key: str
    name: str
    version: str
    kind: str
    enabled: bool


@dataclass(frozen=True, slots=True)
class RegisteredPlatform:
    """One gateway platform and the plugin that registered it, empty for Hermes' own."""

    name: str
    plugin_name: str = ""


@dataclass(frozen=True, slots=True)
class PluginInventory:
    """A point-in-time listing, not permission to invoke a tool."""

    plugins: tuple[RegisteredPlugin, ...]
    tools: tuple[RegisteredTool, ...]
    platforms: tuple[RegisteredPlatform, ...] = ()


def _platforms(manager: PluginManager) -> tuple[RegisteredPlatform, ...]:
    """Loaded platforms and those a lookup would still load, without importing one."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.plugins_loader import _plugin_home_scope

    with _plugin_home_scope(manager.owner_home):
        pending = set(platform_registry.pending_names())
        loaded = platform_registry.loaded_entries()
    owners = {**dict.fromkeys(pending, ""), **{entry.name: entry.plugin_name for entry in loaded}}
    for plugin in list(manager._plugins.values()):
        name = manager._platform_name_from_manifest(plugin.manifest) if plugin.deferred else ""
        if name in pending:
            owners[name] = plugin.manifest.name
    return tuple(RegisteredPlatform(name, owners[name]) for name in sorted(owners))


def _inventory(manager: PluginManager) -> PluginInventory:
    from tools.registry import registry

    plugins = sorted(manager._plugins.copy().items())
    tools = registry.get_all_entries(scope=manager.scope_key)
    return PluginInventory(
        tuple(RegisteredPlugin(key, p.manifest.name, p.manifest.version, p.manifest.kind, p.enabled) for key, p in plugins),
        tuple(RegisteredTool(t.name, t.toolset, t.description) for t in sorted(tools, key=lambda t: t.name)),
        _platforms(manager),
    )


@dataclass(frozen=True, slots=True)
class SubagentEvent:
    phase: Literal["start", "stop"]
    parent_session_id: str | None
    parent_turn_id: str
    child_session_id: str | None
    child_role: str | None
    status: str | None = None
    duration_ms: int | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _Observer:
    notify: Callable[[SubagentEvent], None]

    def attach(self, register: Callable[[str, Callable[..., None]], object]) -> None:
        register("subagent_start", self.start)
        register("subagent_stop", self.stop)

    def start(self, *, parent_session_id: str | None, child_session_id: str | None,
              parent_turn_id: str = "", child_role: str | None = None) -> None:
        self.notify(SubagentEvent("start", parent_session_id, parent_turn_id, child_session_id, child_role))

    def stop(self, *, parent_session_id: str | None, child_session_id: str | None, parent_turn_id: str = "",
             child_role: str | None = None, child_status: str | None = None, duration_ms: int | None = None) -> None:
        self.notify(SubagentEvent("stop", parent_session_id, parent_turn_id, child_session_id, child_role,
                                  child_status, duration_ms))


def plugin_event_name(plugin_id: str, event: str, *, kind: str = "event") -> str:
    """The wire name for one plugin event (or RPC method, ``kind``): ``plugin.<plugin_id>.<event>``.

    Raises ``ValueError`` for an id or event that cannot form one — a silently
    mangled name would strand the desktop half waiting on a name nobody emits.
    """
    if not isinstance(plugin_id, str) or not _PLUGIN_ID_RE.match(plugin_id):
        raise ValueError(f"invalid plugin id {plugin_id!r}: expected [a-z0-9_-]{{1,64}}")
    if not isinstance(event, str) or len(event) > 128 or not _EVENT_RE.match(event):
        raise ValueError(
            f"invalid plugin {kind} {event!r}: expected dot-separated segments of [A-Za-z0-9_-] "
            "(the plugin id already namespaces the name)"
        )
    return f"{PLUGIN_EVENT_PREFIX}{plugin_id}.{event}"


def broadcast_plugin_event(plugin_id: str, event: str, payload: Optional[dict[str, Any]] = None) -> None:
    """Emit ``plugin.<plugin_id>.<event>`` to every connected client.

    Fire-and-forget and safe to call from any request handler: delivery fans out
    over the gateway's live transports, and a wedged peer is skipped rather than
    stalling the caller. ``payload`` must be a dict (or ``None`` for ``{}``).
    """
    if payload is not None and not isinstance(payload, dict):
        raise TypeError(f"plugin event payload must be a dict or None, got {type(payload).__name__}")
    name = plugin_event_name(plugin_id, event)
    if _broadcast_event_forwarder is not None:
        body = json.loads(json.dumps(payload or {}, allow_nan=False))
        _broadcast_event_forwarder(plugin_id, event, body)
        return

    # Late import: plugin backends load before the gateway server is up in some
    # hosts (CLI tooling imports plugin_api modules for route inspection), and
    # tui_gateway.server pulls in the transport stack.
    try:
        from tui_gateway.server import _broadcast_global_event
    except ImportError:
        # A plugin-only process (``hermes plugins validate`` importing the backend, a trimmed
        # install) has no gateway at all: nobody to deliver to, and the handler must not die for it.
        logger.warning("plugin event %s dropped: no tui_gateway in this process", name, exc_info=True)
        return

    _broadcast_global_event(name, dict(payload or {}))


def emit_plugin_session_event(plugin_id: str, session_id: str, event: str,
                              payload: Optional[dict[str, Any]] = None) -> bool:
    """Emit ``plugin.<plugin_id>.<event>`` to the viewers of ``session_id`` only, on that session's
    event stream (so a viewer that reconnects replays it). True when a live viewer took it; False when
    none did, or when this process holds no session authority with that session.

    Under ``plugins.isolation: host`` the call is forwarded to the gateway process and looked up in the
    host's profile, sent as the plugin whose code is running in that host request: False, and nothing
    sent, when ``plugin_id`` is not that loaded plugin's own, when that code is from a load since
    unloaded (a task left running across a reload), and, usually, from a thread the plugin started (it
    carries no request the host can attribute). In-process ``plugin_id`` is taken as given, and the session is looked
    up in the caller's profile scope: from a thread the plugin started (no scope), use
    ``ctx.emit_to_session``, which knows the plugin's profile.
    """
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("plugin session event needs a session_id")
    if payload is not None and not isinstance(payload, dict):
        raise TypeError(f"plugin event payload must be a dict or None, got {type(payload).__name__}")
    name = plugin_event_name(plugin_id, event)
    # Encoded here, at the caller: a frame the viewer's socket cannot encode would end that connection,
    # and NaN/Infinity are not JSON (a client's JSON.parse would drop the frame and its replay).
    body = json.loads(json.dumps(payload or {}, allow_nan=False))
    if _session_event_forwarder is not None:
        return bool(_session_event_forwarder(plugin_id, session_id, event, body))
    from gateway.session_plugin_rpc import publish_session_event
    return publish_session_event(session_id, name, body)
