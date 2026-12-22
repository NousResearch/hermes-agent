"""Reload a plugin's dashboard API exactly as a restart loads it, leaving every other plugin's alone.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live` in this process, or the
gateway's ``reload-plugins`` verb when a CLI changed the plugin) the changed plugins get, in the active
profile, what a cold start does: :func:`forget_changed_plugins` drops every module loaded from their own
code, the agent halves are discovered again (a helper both halves import is loaded once, for both), and
:func:`reload_plugin_apis` drops their routes and runs the startup sweep
(``web_server_dashboard._mount_discovered_plugin_apis``), which mounts them through the same trust gates, at
their discovery-order place in the route table. A plugin whose new code does not import then fails as
it would at startup (its routes answer 404, or its plugin host's error) and the outcome says so.
Requests already running finish on the old routes. Every other plugin keeps its routes, its modules and
their state. A router that runs startup code (a FastAPI lifespan, startup handlers) is mounted without
running it: only a restart does, and the outcome says so (``restart: "startup"``).

Which plugin changed is its directory, never a name: a command resolves the name it was given the way
it acted on it (update and install: the directory they changed; enable: the plugin loader's resolver),
and :func:`plugin_dir_identity` turns that directory into the one identity (its real path) that dashboard
listings, mounted routes, loaded modules and the plugin host's caches are matched by. Directory,
``plugin.yaml`` and dashboard names of two plugins may coincide in any way; a route answers for the one
plugin discovery lists under its URL name.

``plugins.isolation: host`` and a secondary profile's plugins run in that profile's plugin host: it is
told to forget the APIs imported from those directories (:meth:`hermes_cli.plugin_host.PluginHost.asgi_reset`),
so their next import is fresh, as in a host that just started. A secondary profile's forwarder also sends
its copy's code revision with each request, so its host imports an API edited on disk on the next request.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

_log = logging.getLogger(__name__)

# Module namespaces Hermes' agent-side loaders own (they replace those modules on their own reload, and
# the plugin's dashboard code shares them): another loader's modules, never a dashboard reload's.
_AGENT_LOADED = ("hermes_plugins.", "plugins.", "_hermes_")
# Installed packages and hidden directories inside a plugin directory are not its code.
_NOT_PLUGIN_CODE = ("venv", "site-packages", "dist-packages")
# One reload at a time: two at once would each report a route table the other was rebuilding.
_reload_lock = threading.Lock()


def plugin_dir_identity(plugin_dir: Any = None, *, name: str = "") -> Optional[str]:
    """THE identity of a plugin for a dashboard reload: the real path of its directory. ``plugin_dir``:
    the directory a command acted on (update's and install's target). Given only ``name``, the directory
    the plugin loader resolves it to (``plugins_cmd._find_plugin_entry``, the resolver enable resolved its
    key with). None when neither leads to a plugin directory."""
    if plugin_dir is None and name:
        try:
            from hermes_cli.plugins_cmd import _find_plugin_entry
            entry = _find_plugin_entry(name)
        except Exception:  # health: allow BLE001 -- an unreadable plugin tree resolves nothing; nothing reloads
            _log.debug("plugin %r did not resolve to a directory", name, exc_info=True)
            entry = None
        plugin_dir = entry[4] if entry and entry[3] != "entrypoint" and entry[4] else None
    if plugin_dir is None or not str(plugin_dir):
        return None
    return os.path.realpath(str(plugin_dir))


def _module_sources(module: Any) -> list[str]:
    """Where ``module``'s code was read from: its spec's origin (else ``__file__``) and, for a package,
    each of its search locations. Read from the module's own namespace: attribute access would run a
    lazily loaded module's import."""
    try:
        namespace = object.__getattribute__(module, "__dict__")
        spec = namespace.get("__spec__")
        sources = [getattr(spec, "origin", None) or namespace.get("__file__")]
        sources += list(getattr(spec, "submodule_search_locations", None) or namespace.get("__path__") or ())
        return [s for s in sources if isinstance(s, str) and s]
    except (Exception, SystemExit):  # health: allow BLE001 -- an arbitrary sys.modules entry; it is not ours
        return []


def _inside(path: str, bases: tuple) -> bool:
    """``path`` (a real path) is plugin code in one of ``bases`` (real plugin directories)."""
    for base in bases:
        if path == base or path.startswith(base + os.sep):
            parts = Path(path[len(base):]).parts[1:]
            return not any(p in _NOT_PLUGIN_CODE or p.startswith(".") for p in parts)
    return False


def _code_modules(plugin_dirs: Iterable[Any]) -> list[tuple[str, Any]]:
    """``(name, module)`` of ``sys.modules`` holding the code of the plugins in ``plugin_dirs``: a module
    belongs to a plugin when the real path of a source it was read from (:func:`_module_sources`) is inside
    the real path of the plugin's directory (installed packages and hidden directories there excepted).

    Both sides of that comparison are real paths. To keep it cheap, only a source whose path as loaded
    starts with a spelling of such a directory is resolved: each directory as given (the caller passes
    every spelling it was listed or mounted by) and real, and each import path entry leading into one (a
    linked ``sys.path`` directory). Resolving every module's source costs syscalls per module."""
    given = [str(d) for d in plugin_dirs]
    bases = tuple({os.path.realpath(d) for d in given})
    if not bases:
        return []
    entries = {str(e) for e in sys.path if e}
    prefixes = tuple({*bases, *given, *(e for e in entries if _inside(os.path.realpath(e), bases))})
    found = []
    for module_name, module in list(sys.modules.items()):  # snapshot: imports run concurrently
        if any(s.startswith(prefixes) and _inside(os.path.realpath(s), bases) for s in _module_sources(module)):
            found.append((module_name, module))
    return found


def plugin_code_modules(plugin_dirs: Iterable[Any]) -> list[str]:
    """The names of the :func:`_code_modules` a cold start imports again; agent-side loaders' modules are
    theirs (``_AGENT_LOADED``)."""
    return [name for name, _module in _code_modules(plugin_dirs) if not name.startswith(_AGENT_LOADED)]


def forget_plugin_code(plugin_dirs: Iterable[Any]) -> None:
    """Drop the :func:`plugin_code_modules` of the plugins in ``plugin_dirs`` from ``sys.modules``. An SDK
    package the agent loader would keep while its files are unchanged is imported again at its next load: kept,
    it would hold the dropped copy of a helper."""
    from hermes_cli.plugins_loader import _PackageSource
    for module_name, module in _code_modules(plugin_dirs):
        loader = object.__getattribute__(module, "__dict__").get("__loader__")
        if not module_name.startswith(_AGENT_LOADED):
            sys.modules.pop(module_name, None)
        elif isinstance(loader, _PackageSource):
            loader.revision = None


def forget_former_plugin(name: str, dashboard_dir: str, mounted: Iterable[tuple[str, str]]) -> None:
    """Before plugin ``name``'s API is first imported from ``dashboard_dir``: when ``mounted`` (``(name,
    dashboard dir)``) has another plugin's from there, that one left the directory, and so does its code."""
    if any(other != name and source == dashboard_dir for other, source in mounted):
        forget_plugin_code([Path(dashboard_dir).parent])


def _plugin_route_name(route: Any) -> str:
    """``<name>`` of a mounted ``/api/plugins/<name>/...`` route, else "" (the hot-mount fallback too)."""
    path = getattr(route, "path", "")
    parts = path.split("/")  # ['', 'api', 'plugins', '<name>', ...]
    return parts[3] if path.startswith("/api/plugins/") and len(parts) > 3 and "{" not in parts[3] else ""


def _lifespan_runs_code(lifespan: Any) -> bool:
    """A router's ``lifespan_context`` runs code of its own. ``include_router`` merges the including and
    the included router's lifespans into one (``fastapi.routing._merge_lifespan_context``), also two
    default ones; it runs code when one of the lifespans it merged does. A default lifespan runs only
    the startup handlers, which ``include_router`` copies onto the including router."""
    if lifespan is None or type(lifespan).__name__ == "_DefaultLifespan":
        return False
    merged = getattr(lifespan, "__wrapped__", None)
    code = getattr(merged, "__code__", None)
    if (getattr(merged, "__module__", "") == "fastapi.routing" and code is not None
            and getattr(merged, "__qualname__", "").startswith("_merge_lifespan_context.")):
        cells = getattr(merged, "__closure__", None) or ()
        constituents = dict(zip(code.co_freevars, (c.cell_contents for c in cells)))
        return any(_lifespan_runs_code(constituents.get(k)) for k in ("original_context", "nested_context"))
    return True


def runs_startup_code(router: Any) -> bool:
    """``router`` declares startup or shutdown code: ``on_startup`` / ``on_shutdown`` handlers (its own and
    those of every router it includes, which FastAPI copies onto it), or a lifespan of its own or of a
    router it includes (:func:`_lifespan_runs_code`). Only an app that starts afterwards runs it, so a
    reload mounts the routes without it."""
    return bool(getattr(router, "on_startup", None) or getattr(router, "on_shutdown", None)
                or _lifespan_runs_code(getattr(router, "lifespan_context", None)))


# The plugin host gets this long to import an API before the reload reports it failed.
_HOSTED_LOAD_TIMEOUT_SECS = 30.0


def _host_load(plugin: dict, revision: str = "") -> tuple[Optional[str], bool]:
    """Have the active profile's plugin host import ``plugin``'s dashboard API now (labelled with the
    ``revision`` its requests will carry): ``(None, runs startup code)`` when it did, else ``(error,
    False)``. Call after the trust gates passed: it runs the code."""
    from hermes_cli.plugin_isolation import requested_plugin_host
    try:
        startup = requested_plugin_host().asgi_load(plugin["name"], str(plugin["_dir"]), str(plugin["_api_file"]),
                                                    revision=revision, timeout=_HOSTED_LOAD_TIMEOUT_SECS)
    except Exception as exc:  # health: allow BLE001 -- the host runs third-party code; reported, not raised
        _log.warning("Plugin %s: its plugin host could not load the dashboard API", plugin["name"], exc_info=True)
        return str(exc) or type(exc).__name__, False
    return None, bool(startup)


def _running_host() -> Any:
    """The active profile's plugin host when it is running, else None."""
    from hermes_cli.plugins import get_plugin_manager
    host = getattr(get_plugin_manager(), "_plugin_host_instance", None)
    return host if host is not None and host.alive else None


def _reset_host(plugin_dirs: set, names: Iterable[str]) -> None:
    """The active profile's plugin host forgets the dashboard APIs it imported from ``plugin_dirs`` or
    under ``names``."""
    if (host := _running_host()) is not None:
        host.asgi_reset(sorted(plugin_dirs), names=sorted(names))


def _touched(requested: set, replaced: Optional[str], mounted: dict, new: list,
             old: list) -> tuple[dict[str, str], set]:
    """``({dashboard name: the plugin directory it belongs to}, {plugin directories to drop})`` for the
    plugins ``requested`` (:func:`plugin_dir_identity` values). A dashboard name is touched when a requested
    plugin is listed under it (``new`` or ``old`` discovery) or its routes were mounted from one
    (``mounted``: name -> dashboard dir, of this app's routes or of what the plugin host was sent). What
    else was listed or mounted under a touched name (the same plugin before it moved, a lower-priority
    copy) is dropped with it: a URL serves one plugin at a time. A name belongs to the plugin listed under
    it now, else to the one it was listed or mounted from.

    ``replaced`` (the directory a renamed plugin left) is no reload target: it only touches the names still
    mounted from it that no plugin there is listed under. A directory's code is the plugin's last mounted
    from it (:func:`forget_former_plugin`), so one that an untouched plugin is mounted from is not dropped.

    The directories to drop carry each one's identity and every spelling it was listed or mounted by:
    its code was imported by those spellings (:func:`plugin_code_modules` matches them first)."""
    spelled = [(p["name"], Path(str(p["_dir"])).parent) for p in (*new, *old) if p.get("name") and p.get("_dir")]
    spelled += [(name, Path(str(source)).parent) for name, source in mounted.items()]
    entries = [(name, plugin_dir_identity(raw), str(raw)) for name, raw in spelled]
    listed = {name: plugin_dir for name, plugin_dir, _raw in reversed(entries[:len(new)])}
    live = {name: plugin_dir for name, plugin_dir, _raw in entries[len(entries) - len(mounted):]}
    names = {name for name, plugin_dir, _raw in entries if plugin_dir in requested}
    names |= {name for name, plugin_dir in live.items() if replaced and plugin_dir == replaced != listed.get(name)}
    owners: dict[str, str] = {}
    for name, plugin_dir, _raw in entries:
        if name in names and plugin_dir:
            owners.setdefault(name, plugin_dir)
    occupied = {plugin_dir for name, plugin_dir in live.items() if name not in names and listed.get(name) == plugin_dir}
    dropped = {spelling for name, plugin_dir, raw in entries
               if plugin_dir and plugin_dir not in occupied and (name in names or plugin_dir == replaced)
               for spelling in (plugin_dir, raw)}
    return owners, set(requested) | dropped | ({replaced} - occupied if replaced else set())


def _changed(plugin_dirs: Iterable[Any], replaced_dir: Any) -> tuple[set, Optional[str]]:
    """``(requested, replaced)`` identities of a reload; nothing in a process without the dashboard app."""
    if "hermes_cli.web_server" not in sys.modules:
        return set(), None
    requested = {identity for d in plugin_dirs if d and (identity := plugin_dir_identity(d))}
    replaced = plugin_dir_identity(replaced_dir) if replaced_dir else None
    return requested, None if replaced in requested else replaced


def forget_changed_plugins(plugin_dirs: Iterable[Any], replaced_dir: Any = None) -> str:
    """Forget the code loaded from the changed plugins (arguments as :func:`reload_plugin_apis`), in this
    process and in the active profile's plugin host. Call it once, before the agent halves are discovered
    again: they and the dashboard APIs then import one new copy of a helper they share. The mounted routes
    keep the modules they were built from until :func:`reload_plugin_apis` swaps them. "" or why it failed,
    to hand to :func:`reload_plugin_apis`. Never raises."""
    requested, replaced = _changed(plugin_dirs, replaced_dir)
    if not (requested or replaced):
        return ""
    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    from hermes_cli.web_server import _get_dashboard_plugins
    from hermes_cli.web_server_plugin_profiles import _scan_profile_plugins, secondary_profile_home
    with _reload_lock:
        try:
            if (home := secondary_profile_home()) is not None:
                if (host := _running_host()) is not None:
                    names, dropped = _touched(requested, replaced, host.api_sources(), _scan_profile_plugins(home),
                                              _get_dashboard_plugins())
                    _reset_host(dropped, names)
                return ""
            with dashboard._launch_profile_scope():
                names, dropped = _touched(requested, replaced, dict(dashboard._plugin_api_sources),
                                          dashboard._discover_dashboard_plugins(), _get_dashboard_plugins())
                with dashboard._plugin_api_mount_lock:
                    forget_plugin_code(dropped)
                if isolation_mode() == ISOLATION_HOST:
                    _reset_host(dropped, names)
        except Exception as exc:  # health: allow BLE001 -- reported by the reload; the update itself succeeded
            _log.warning("Changed plugin code could not be dropped before its reload", exc_info=True)
            return str(exc) or type(exc).__name__
    return ""


def _not_reloaded(requested: set, error: str) -> dict[str, dict[str, str]]:
    """The outcome of a reload that did not happen: the old APIs may still serve until a restart."""
    return {os.path.basename(d): {"status": "failed", "error": error, "restart": "stale", "plugin_dir": d}
            for d in requested if os.path.isdir(os.path.join(d, "dashboard"))}


def _outcomes(owners: dict, before: set, served: set, errors: dict, startup: set) -> dict[str, dict[str, str]]:
    """Each touched dashboard name's outcome; ``plugin_dir`` is the identity of the plugin it belongs to,
    the one a caller asking about its plugin matches. ``restart: "startup"``: reloaded, but its router
    runs startup code."""
    out: dict[str, dict[str, str]] = {name: {"status": "reloaded"} for name in served - set(errors)}
    out.update({name: {"status": "failed", "error": error} for name, error in errors.items()})
    out.update({name: {"status": "removed"} for name in before - served - set(errors)})
    for name, outcome in out.items():
        outcome["plugin_dir"] = owners.get(name, "")
        if name in startup and outcome["status"] == "reloaded":
            outcome["restart"] = "startup"
    return out


def _in_discovery_order(kept: list, fresh: list, order: list, fallback: Any) -> list:
    """``kept`` with each reloaded plugin's ``fresh`` routes where the startup sweep places them: ahead of
    the routes of the first plugin discovered after it (``order``: dashboard names in discovery order),
    else ahead of the hot-mount ``fallback`` (and so of the SPA catch-all)."""
    rank = {name: i for i, name in enumerate(order)}
    routes = list(kept)
    groups: dict[str, list] = {}
    for route in fresh:
        groups.setdefault(_plugin_route_name(route), []).append(route)
    for name, group in sorted(groups.items(), key=lambda g: rank.get(g[0], len(rank))):
        mine = rank.get(name, len(rank))
        at = next((i for i, r in enumerate(routes) if getattr(r, "endpoint", None) is fallback
                   or rank.get(_plugin_route_name(r), -1) > mine), len(routes))
        routes[at:at] = group
    return routes


def _reload_launch_profile(requested: set, replaced: Optional[str]) -> dict[str, dict[str, str]]:
    from fastapi import FastAPI
    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    from hermes_cli.web_server import _get_dashboard_plugins, app
    with dashboard._launch_profile_scope():
        old = _get_dashboard_plugins()
        new = _get_dashboard_plugins(force_rescan=True)
        # What is mounted now, even from a directory the listings no longer have (renamed, removed).
        owners, _dropped = _touched(requested, replaced, dict(dashboard._plugin_api_sources), new, old)
        names = set(owners)
        discovered = {p.get("name", ""): p for p in new if p.get("name") in names}
        hosted = isolation_mode() == ISOLATION_HOST
        with dashboard._plugin_api_mount_lock:
            before = {n for n in map(_plugin_route_name, app.router.routes) if n in names}
            for name in names:
                dashboard._plugin_api_load_errors.pop(name, None)
                dashboard._plugin_api_sources.pop(name, None)
                dashboard._plugin_api_startup.discard(name)
            # Built on a scratch app, so the old routes keep serving while the new code imports.
            scratch = FastAPI()
            dashboard._mount_discovered_plugin_apis(scratch, only=names)
            fresh = [r for r in scratch.router.routes if _plugin_route_name(r) in names]
            kept = [r for r in app.router.routes if _plugin_route_name(r) not in names]
            # A new list, published at once: a request iterating the old one finishes on it, so it
            # sees the old generation of these routes or the new one, never neither.
            app.router.routes = _in_discovery_order(kept, fresh, [p.get("name") for p in new],
                                                    dashboard._plugin_api_hot_mount)
            app.openapi_schema = None
            served = {n for n in map(_plugin_route_name, fresh) if n}
            errors = {n: e for n, e in dashboard._plugin_api_load_errors.items() if n in names}
            startup = dashboard._plugin_api_startup & served
        for name in served if hosted else ():
            plugin = discovered.get(name)
            if plugin is not None and plugin.get("source") == "user":
                error, runs_startup = _host_load(plugin)
                if error:
                    errors[name] = error
                elif runs_startup:
                    startup.add(name)
    return _outcomes(owners, before, served, errors, startup)


def _reload_profile(home: Path, requested: set, replaced: Optional[str]) -> dict[str, dict[str, str]]:
    """A secondary profile's plugins (the active scope): its plugin list is scanned again and its plugin host,
    which forgot the requested plugins' APIs, imports them as a cold host would."""
    from hermes_cli.plugins_revision import source_digest
    from hermes_cli.web_server_dashboard import _plugin_api_mount_skip_reason, _plugin_enable_sets_here
    from hermes_cli.web_server_plugin_profiles import _runs_in_process, profile_dashboard_plugins

    def hosted(plugins: list) -> dict:
        return {p["name"]: p for p in plugins if p.get("name") in owners and p.get("_api_file")
                and not _runs_in_process(p) and not _plugin_api_mount_skip_reason(p, enabled, disabled)}

    enabled, disabled = _plugin_enable_sets_here()
    old = profile_dashboard_plugins(home)
    new = profile_dashboard_plugins(home, force_rescan=True)
    # What its host was sent, even from a directory the listings no longer have (renamed, removed).
    host = _running_host()
    owners, _dropped = _touched(requested, replaced, host.api_sources() if host is not None else {}, new, old)
    before = set(hosted(old))
    served = hosted(new)
    errors: dict[str, str] = {}
    startup: set = set()
    for name, plugin in served.items():
        # Labelled with the revision its forwarder sends (``forward_secondary_plugin_request``): the first
        # request then uses this import instead of importing the same code again.
        error, runs_startup = _host_load(plugin, source_digest(plugin["_dir"]))
        if error:
            errors[name] = error
        elif runs_startup:
            startup.add(name)
    return _outcomes(owners, before, set(served), errors, startup)


def reload_plugin_apis(plugin_dirs: Iterable[Any], replaced_dir: Any = None,
                       not_forgotten: str = "") -> dict[str, dict[str, str]]:
    """Reload the dashboard APIs of the plugins in ``plugin_dirs`` (their directories) in the active
    profile as a restart would (module docstring), after :func:`forget_changed_plugins`, whose answer is
    ``not_forgotten``; every other plugin's API is left as it is.
    ``replaced_dir``: the directory an update moved one of them out of; what that plugin left mounted from
    there is dropped, and a plugin since installed there is another plugin.

    ``{dashboard name: {"status": "reloaded" | "failed" | "removed", "error": str, "plugin_dir": str}}`` for
    each URL name of theirs that served an API before or serves one now: ``failed`` did not load (``error``
    says why) and does not serve, as after a restart; ``removed`` served one and no longer does (its API is
    gone, or it was disabled). A reload that could not run is ``failed`` with ``restart: "stale"``: the old
    API may still serve until a restart. ``plugin_dir`` is the :func:`plugin_dir_identity` of the plugin it
    belongs to.
    Empty in a process that does not host the dashboard app, or for no directories. Never raises.
    Blocking: rescans the plugin directories and imports plugin code."""
    requested, replaced = _changed(plugin_dirs, replaced_dir)
    if not (requested or replaced):
        return {}
    if not_forgotten:
        return _not_reloaded(requested, not_forgotten)
    from hermes_cli.web_server_plugin_profiles import secondary_profile_home
    with _reload_lock:
        home = secondary_profile_home()
        try:
            return (_reload_launch_profile(requested, replaced) if home is None
                    else _reload_profile(home, requested, replaced))
        except Exception as exc:  # health: allow BLE001 -- reported, not raised; the update itself succeeded
            _log.warning("Dashboard plugin API reload failed", exc_info=True)
            return _not_reloaded(requested, str(exc) or type(exc).__name__)
