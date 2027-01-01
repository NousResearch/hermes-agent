"""Late plugin loads re-wire the running adapters (#87770).

A plugin that finishes loading after an adapter connected — a tool-triggered force re-discovery, or
``hermes plugins install/enable`` / the Desktop / ``plugins.manage`` nudging the gateway over the control
socket — used to leave its platform handlers (slash commands, button callbacks, inbound transforms)
silently unwired until a restart. The runner subscribes to ``PluginManager.on_plugin_loaded`` per served
profile and calls every live adapter's idempotent ``rewire_plugin_handlers()`` on the event loop.

Scope is handlers only: a mid-run-loaded plugin's tools and system-prompt sections stay deferred to the
next session (prompt-cache invariant; same as ``/skills install``).
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import logging
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

if TYPE_CHECKING:
    from hermes_cli.plugins import LoadedPlugin

logger = logging.getLogger(__name__)


class GatewayPluginRewireMixin:
    """Subscribe once per plugin manager; re-wire that profile's adapters on every loaded/reloaded event."""

    _plugin_rewire_unsubscribe: Optional[dict[str, Callable[[], None]]] = None

    def _subscribe_plugin_rewire(self, manager: Any, profile_name: Optional[str] = None,
                                 profile_home: Optional[Path] = None) -> None:
        """Idempotent per manager scope: a served-profile rescan re-enters ``_load_secondary_profile_config``
        and must not stack a second listener (two listeners = two re-wire passes, still deduped, but noise)."""
        subs = self._plugin_rewire_unsubscribe
        if subs is None:
            subs = self._plugin_rewire_unsubscribe = {}
        scope = str(getattr(manager, "scope_key", "") or id(manager))
        if scope in subs:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def _schedule_rewire() -> None:
            # Fires on the discovering thread (tool worker, control-socket executor, auto-updater, or the
            # loop itself): adapters own PTB/Bolt handler tables, so always hop onto the gateway loop.
            # Schedule in a fresh Context so a served profile's _profile_runtime_scope on the
            # discovering thread never leaks onto loop callbacks (#164491).
            if loop is None or loop.is_closed():
                return
            loop.call_soon_threadsafe(
                self._rewire_plugin_handlers, profile_name, profile_home,
                context=contextvars.Context(),
            )

        def _on_loaded(_names) -> None:
            _schedule_rewire()
            if loop is None or loop.is_closed():
                return
            # A plugin that registers a platform the profile configures starts its adapter now.
            loop.call_soon_threadsafe(
                self._schedule_platform_reconcile, profile_name, "plugin-loaded",
                context=contextvars.Context(),
            )

        def _on_reloaded(_keys) -> None:
            _schedule_rewire()
            if loop is None or loop.is_closed():
                return
            # A reloaded platform plugin whose code changed (an update) gets its adapter rebuilt from the
            # new module; the build print carries the plugin's code revision, so untouched ones stay up.
            if callable(reconcile := getattr(self, "_schedule_platform_reconcile", None)):
                loop.call_soon_threadsafe(reconcile, profile_name, "plugin-reloaded",
                                          context=contextvars.Context())

        unsub_loaded = manager.on_plugin_loaded(_on_loaded)
        on_reloaded = getattr(manager, "on_plugins_reloaded", None)
        unsub_reloaded = on_reloaded(_on_reloaded) if callable(on_reloaded) else None

        def _unsubscribe() -> None:
            unsub_loaded()
            if callable(unsub_reloaded):
                unsub_reloaded()

        subs[scope] = _unsubscribe

    def _rewire_plugin_handlers(self, profile_name: Optional[str] = None,
                                profile_home: Optional[Path] = None) -> int:
        """Call ``rewire_plugin_handlers()`` on every live adapter of one profile (``None`` = the launch
        profile's ``self.adapters``); a secondary's adapters read their own manager, so bind its scope.
        Returns the number of adapters re-wired."""
        if profile_name is None:
            adapters = dict(getattr(self, "adapters", None) or {})
        else:
            adapters = dict((getattr(self, "_profile_adapters", None) or {}).get(profile_name) or {})
        if not adapters:
            return 0
        from gateway.run import _profile_runtime_scope
        scope = (_profile_runtime_scope(profile_home, hydrate_secrets=False)
                 if profile_home is not None else contextlib.nullcontext())
        count = 0
        with scope:
            for platform, adapter in adapters.items():
                try:
                    adapter.rewire_plugin_handlers()
                    count += 1
                except Exception:
                    logger.warning("[%s] plugin handler re-wire failed", getattr(platform, "value", platform),
                                   exc_info=True)
        logger.info("Re-wired plugin handlers on %d adapter(s)%s", count,
                    f" for profile '{profile_name}'" if profile_name else "")
        return count


def reload_plugins_verb(runner: Any, loop: asyncio.AbstractEventLoop, *,
                        published_only: bool = False) -> Callable[..., dict]:
    """Control-socket ``reload-plugins``: force re-discovery under the requested home's scope so a plugin
    installed/enabled by another process (CLI, Desktop, ``plugins.manage``) loads now; the loaded event
    then re-wires that profile's adapters. Only the gateway home and served profile homes are accepted.
    A platform plugin whose code changed on disk (an update) has its adapter rebuilt from the reloaded
    module before the answer goes out (:func:`_settle_platforms`).
    Answer: ``{"reloaded", "home", "plugins", "activations", "adapters_rewired", "platforms_restarted",
    "platforms_pending"}``. Runs on the socket executor thread (discovery is blocking); the count is read
    on the loop AFTER the re-wire callback (FIFO), so a truthful "active now" reaches the caller."""

    def _handler(params: Optional[dict] = None) -> dict:
        from hermes_constants import get_hermes_home, hermes_home_key
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        from hermes_cli.plugins_activation import activation_summaries, dependency_blocked_summaries
        from gateway.run import _profile_runtime_scope
        params = params or {}
        updated = params.get("updated_plugin")
        if published_only or "updated_plugin" in params:
            if not isinstance(updated, str) or not updated.strip():
                return {"reloaded": False, "error": "Missing plugin name"}
        gateway_home = Path(get_hermes_home())
        requested = Path(str(params.get("home") or gateway_home)).expanduser()
        req_key = hermes_home_key(requested)
        profile_name: Optional[str] = None
        if req_key != hermes_home_key(gateway_home):
            served = (getattr(runner, "_served_profile_homes", None) or {}).items()
            profile_name = next((str(n) for n, h in served if hermes_home_key(h) == req_key), None)
            if profile_name is None:
                return {"reloaded": False, "error": "home is not served by this gateway", "home": str(requested)}
            if profile_name == (getattr(runner, "_primary_profile_name", None) or "default"):
                profile_name = None
        scope = (_profile_runtime_scope(requested, hydrate_secrets=False) if profile_name
                 else contextlib.nullcontext())
        before = _on_loop(loop, _live_adapters(runner, profile_name), 5.0) or {}
        with scope:
            from hermes_cli.plugins_revision import (
                RETAINED_RELEASE, activate_published, publication_versions, retained_release)
            applied = activate_published(get_plugin_manager(), updated) if updated else None
            if updated and applied is None:
                # Non-selective-tool published plugins (platform, dashboard, provider, portable,
                # hosted, and mixed) as well as first installs or re-enables use full discovery
                # so MCP reconciliation and platform settlement run.
                try:
                    if updated not in publication_versions(requested):
                        applied = False
                except (OSError, ValueError):
                    applied = False
            if applied is False:
                retained = bool(updated) and retained_release(get_plugin_manager(), updated)
                return {"reloaded": False, "home": str(requested),
                        "error": RETAINED_RELEASE if retained else "Previous plugin version retained"}
            if applied is None:
                discover_plugins(force=True)
            manager = get_plugin_manager()
            # A plugin that failed on a dependency this gateway booted without rides along, so the
            # enabling caller asks for the restart that loads it.
            names = sorted(manager._plugins)
            activations = activation_summaries(manager) + dependency_blocked_summaries(manager)
        _reconcile_plugin_mcp_servers(runner, requested)
        return {"reloaded": True, "home": str(requested), "plugins": names, "activations": activations,
                **_settle_platforms(runner, loop, profile_name, before)}

    return _handler


_NATIVE_TABLE_SPECS: tuple[tuple[str, Optional[str]], ...] = (
    ("handlers", "remove_handler"),       # PTB Application: dict[int, list[BaseHandler]]
    ("extra_events", "remove_listener"),  # discord.py Bot/Client: dict[str, list[Callable]]
    ("event_handlers", None),             # mautrix Client: dict[EventType, dict[EventHandler, props]]
    ("event_middlewares", None),          # mautrix Client: dict[EventType, list[EventMiddleware]]
)
_NATIVE_LIST_ATTRS: tuple[str, ...] = (
    "error_handlers",         # PTB Application: dict[callback, block]
    "_async_listeners",       # slack_bolt AsyncApp: list[AsyncListener]
    "global_event_handlers",  # mautrix Client: dict[EventHandler, props] (EventType.ALL)
)


def _snapshot_native_handlers(native: Any) -> Optional[tuple[dict[str, dict[Any, set[int]]], dict[str, set[int]]]]:
    """Capture handler object IDs on known native SDK clients before a plugin factory runs."""
    if native is None:
        return None
    tables = {
        attr: {g: {id(h) for h in hs} for g, hs in table.items() if isinstance(hs, (list, dict))}
        for attr, _ in _NATIVE_TABLE_SPECS
        if isinstance(table := getattr(native, attr, None), dict)
    }
    lists = {
        attr: {id(h) for h in items}
        for attr in _NATIVE_LIST_ATTRS
        if isinstance(items := getattr(native, attr, None), (list, dict))
    }
    return (tables, lists) if (tables or lists) else None


def _build_native_handler_cleanup(native: Any, before: Any) -> Optional[Callable[[], None]]:
    """Return a zero-arg cleanup retiring native handlers added since *before*, or None."""
    if before is None:
        return None
    before_tables, before_lists = before
    added_tables: list[tuple[str, Optional[str], Any, list[Any]]] = []
    for attr, remover_name in _NATIVE_TABLE_SPECS:
        if attr not in before_tables or not isinstance(table := getattr(native, attr, None), dict):
            continue
        prev_groups = before_tables[attr]
        for group, hs in table.items():
            if isinstance(hs, (list, dict)) and (added := [h for h in hs if id(h) not in prev_groups.get(group, ())]):
                added_tables.append((attr, remover_name, group, added))
    added_lists: list[tuple[str, list[Any]]] = []
    for attr in _NATIVE_LIST_ATTRS:
        if attr not in before_lists or not isinstance(items := getattr(native, attr, None), (list, dict)):
            continue
        if added := [h for h in items if id(h) not in before_lists[attr]]:
            added_lists.append((attr, added))
    if not added_tables and not added_lists:
        return None

    def _cleanup() -> None:
        for attr, remover_name, group, handlers in added_tables:
            table = getattr(native, attr, None)
            remover = getattr(native, remover_name, None) if remover_name else None
            for h in handlers:
                removed = False
                if callable(remover) and isinstance(table, dict) and group in table:
                    try:
                        remover(h, group)
                        removed = True
                    except (KeyError, ValueError, TypeError) as exc:
                        logger.debug("native %s(%r, %r) fell back to table removal: %s",
                                     remover_name, h, group, exc)
                if not removed and isinstance(table, dict) and isinstance(hs := table.get(group), (list, dict)):
                    _drop_native_entries(hs, {id(h)})
                    if not hs:
                        table.pop(group, None)
        for attr, handlers in added_lists:
            if isinstance(items := getattr(native, attr, None), (list, dict)):
                _drop_native_entries(items, {id(h) for h in handlers})

    return _cleanup


def _drop_native_entries(container: Any, drop_ids: set[int]) -> None:
    """Remove entries by identity from a handler list or a handler-keyed dict (mautrix) in place."""
    if isinstance(container, dict):
        for k in [k for k in container if id(k) in drop_ids]:
            container.pop(k, None)
    else:
        container[:] = [x for x in container if id(x) not in drop_ids]


def _retire_native_handlers(cleanup: Optional[Callable[[], None]], adapter: Any, plugin_name: str) -> None:
    if cleanup is None:
        return
    try:
        cleanup()
    except Exception:
        logger.warning("[%s] Failed retiring prior native handlers for plugin '%s'",
                       adapter.name, plugin_name, exc_info=True)


def snapshot_platform_factories(manager: Any, platform: str) -> list[tuple]:
    """``(factory, plugin_name, owner)`` read under the discovery lock, so a sweep finishing between
    the registry read and the owner lookup cannot pair an old factory with the new activation."""
    with getattr(manager, "_discovery_lock", None) or contextlib.nullcontext():
        return [(factory, name, factory_owner(factory, manager, name))
                for factory, name in manager.get_platform_handler_factories(platform)]


def _undo_factory(adapter: Any, before: dict[str, Any], replaced: dict[str, Any],
                  retire_native: Optional[Callable[[], None]]) -> None:
    """Restore the adapter methods a factory *replaced* (``adapter.send = wrapper``) unless something else has
    replaced them since, then retire its native handlers."""
    for name, value in replaced.items():
        if vars(adapter).get(name) is not value:
            continue
        if name in before:
            setattr(adapter, name, before[name])
        else:
            delattr(adapter, name)
    if retire_native is not None:
        retire_native()


# aiohttp refusing a route: a new path, a sub-application, and the path added last, which it already serves.
_ROUTE_REFUSALS = ("frozen router", "sub application to frozen application", "Added route will never be executed")


def _refused_by_frozen_router(native: Any, exc: Exception) -> bool:
    """Whether *exc* is aiohttp refusing a route because the server already runs."""
    return (isinstance(exc, RuntimeError) and getattr(getattr(native, "router", None), "frozen", False) is True
            and any(text in str(exc) for text in _ROUTE_REFUSALS))


def wire_platform_handlers(adapter: Any, native: Any, factories: list[tuple]) -> None:
    """Wire *factories* onto *native* for *adapter*, first retiring what a reloaded plugin's previous
    generation or a removed factory left there (#166360). All of it goes, newest first, before anything is
    wired: methods several plugins wrapped unwind, and handlers return in registration order."""
    wired = adapter._plugin_handlers_wired
    owners = {(plugin_name, getattr(factory, "__qualname__", None) or repr(factory)): owner
              for factory, plugin_name, owner in factories}
    stale = [key for key, (prev_owner, _cleanup) in wired.items()
             if key not in owners or (owners[key] is not None and (prev_owner is None or prev_owner() is not owners[key]))]
    for key in reversed(stale):
        _retire_native_handlers(wired.pop(key)[1], adapter, key[0])
    for factory, plugin_name, owner in factories:
        key = (plugin_name, getattr(factory, "__qualname__", None) or repr(factory))
        if key in wired:
            continue
        before, methods = _snapshot_native_handlers(native), dict(vars(adapter))
        try:
            factory(native, adapter)
            logger.info("[%s] Wired native handlers from plugin '%s'", adapter.name, plugin_name)
        except Exception as exc:
            if _refused_by_frozen_router(native, exc):
                logger.info("[%s] Native API routes from plugin '%s' take effect after a restart: %s",
                            adapter.name, plugin_name, exc)
            else:
                logger.error("[%s] Plugin '%s' handler factory raised: %s", adapter.name, plugin_name,
                             exc, exc_info=True)
        replaced = {name: value for name, value in vars(adapter).items()
                    if callable(value) and value is not methods.get(name)}
        previous = {name: methods[name] for name in replaced if name in methods}
        cleanup = functools.partial(_undo_factory, adapter, previous, replaced,
                                    _build_native_handler_cleanup(native, before))
        wired[key] = (weakref.ref(owner) if owner is not None else None, cleanup)


def factory_owner(factory: Any, manager: Any, plugin_name: str) -> Optional[LoadedPlugin | types.ModuleType]:
    """Return the activation that registered *factory*: its plugin's ``LoadedPlugin`` record, new on every
    load even when the module is reused or lives in the plugin host, so a reload re-wires the live native
    client while repeated re-wires stay idempotent (#166360). Without a record, the defining module."""
    plugins = getattr(manager, "_plugins", None)
    if isinstance(plugins, dict):
        loaded = plugins.get(plugin_name)
        if loaded is None:
            loaded = next(
                (p for p in list(plugins.values())
                 if getattr(getattr(p, "manifest", None), "name", None) == plugin_name),
                None,
            )
        if loaded is not None:
            return loaded
    target = factory
    seen: set[int] = set()
    while isinstance(target, functools.partial) or (
        isinstance(getattr(target, "__dict__", None), dict) and "__wrapped__" in target.__dict__
    ):
        if id(target) in seen:
            break
        seen.add(id(target))
        target = target.func if isinstance(target, functools.partial) else target.__dict__["__wrapped__"]
    func = getattr(target, "__func__", target)
    mod_name = getattr(func, "__module__", None) or getattr(type(target), "__module__", None)
    mod = sys.modules.get(mod_name) if isinstance(mod_name, str) else None
    return mod if isinstance(mod, types.ModuleType) else None


# Long enough for a local stdio server to connect, short enough to stay well inside the caller's
# 30 s socket timeout: a slow server keeps connecting in the background after the answer goes out.
_MCP_CONNECT_WAIT_S = 10.0


def _reconcile_plugin_mcp_servers(runner: Any, home: Path) -> None:
    """Connect the MCP servers a just-enabled plugin declares (and drop a disabled one's) now, so the
    next session's tool list has them. The forced re-discovery only registers their configs; until
    this, the housekeeping reconcile connected them up to a minute later, and every session started in
    that window came up without the plugin's tools. Runs under the same profile scope that chore binds,
    on its own thread so a slow server delays the answer by at most ``_MCP_CONNECT_WAIT_S``."""
    from gateway.run import _profile_runtime_scope
    from gateway.run_turn import GatewayTurnMixin

    multiplex = bool(getattr(getattr(runner, "config", None), "multiplex_profiles", False))

    def _reconcile() -> None:
        from tools.mcp.auth import suppress_interactive_oauth
        from tools.mcp.manager import reconcile_mcp_servers_with_config
        scope = _profile_runtime_scope(home) if multiplex else GatewayTurnMixin._standalone_launch_scope()
        try:
            with scope, suppress_interactive_oauth():
                result = reconcile_mcp_servers_with_config()
        except Exception:
            logger.warning("MCP reconcile after reload-plugins failed for %s", home, exc_info=True)
            return
        if result["removed"] or result["added"]:
            logger.info("MCP servers reconciled after reload-plugins (%s): removed=%s added=%s",
                        home, result["removed"], result["added"])

    thread = threading.Thread(target=_reconcile, name="reload-plugins-mcp", daemon=True)
    thread.start()
    thread.join(timeout=_MCP_CONNECT_WAIT_S)


# The reload answer waits this long for an updated platform's adapter to be rebuilt; a longer drain (the
# retiring adapter's turns finishing) keeps running and the answer says ``platforms_pending``.
_PLATFORM_SETTLE_WAIT_S = 10.0


def _on_loop(loop: asyncio.AbstractEventLoop, coro: Any, timeout: float) -> Any:
    """``coro``'s result from the gateway loop, None when it raised or did not finish in ``timeout``
    (it is left running: a reconcile is never cancelled halfway)."""
    try:
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=timeout)
    except Exception:
        logger.debug("reload-plugins: the gateway loop did not answer within %.0fs", timeout, exc_info=True)
        return None


def _settle_platforms(runner: Any, loop: asyncio.AbstractEventLoop, profile_name: Optional[str],
                      before: dict) -> dict:
    """After the forced re-discovery: reconcile the profile's platforms so an updated platform
    plugin's adapter is drained and rebuilt from its new code now, and report it. ``adapters_rewired``:
    live adapters (read after the re-wire callback); ``platforms_restarted``: platforms whose adapter
    object was replaced since ``before``, whichever reconcile (this one or the reloaded-event's) did
    it; ``platforms_pending``: the reconcile did not finish within the wait and is still applying."""
    reconcile = getattr(runner, "reconcile_profile_platforms", None)
    pending = False
    if callable(reconcile):
        receipt = _on_loop(loop, reconcile(profile_name, reason="reload-plugins"), _PLATFORM_SETTLE_WAIT_S)
        pending = receipt is None or bool(receipt.get("pending"))
    after = _on_loop(loop, _live_adapters(runner, profile_name), 5.0)
    if after is None:
        return {"adapters_rewired": None, "platforms_restarted": [], "platforms_pending": pending}
    restarted = sorted(str(getattr(platform, "value", platform)) for platform, adapter in after.items()
                       if platform in before and before[platform] is not adapter)
    return {"adapters_rewired": len(after), "platforms_restarted": restarted, "platforms_pending": pending}


async def _live_adapters(runner: Any, profile_name: Optional[str]) -> dict:
    """The profile's live adapters by platform, read on the loop: scheduled after the loaded-event
    callback, so they are re-wired."""
    if profile_name is None:
        return dict(getattr(runner, "adapters", None) or {})
    return dict((getattr(runner, "_profile_adapters", None) or {}).get(profile_name) or {})
