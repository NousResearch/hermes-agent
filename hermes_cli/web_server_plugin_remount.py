"""Reload a plugin's dashboard API exactly as a restart loads it, leaving every other plugin's alone.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live` in this process, or the
gateway's ``reload-plugins`` verb when a CLI changed the plugin) :func:`reload_plugin_apis` does for the
plugins that change named, in the active profile, what a cold start does: their routes are dropped with
every module loaded from their own code, discovery runs again, and the startup sweep
(``web_server_dashboard._mount_discovered_plugin_apis``) mounts them through the same trust gates. A
plugin whose new code does not import then fails as it would at startup (its routes answer 404, or its
plugin host's error) and the outcome says so. Requests already running finish on the old routes. Every
other plugin keeps its routes, its modules and their state. A plugin is named by its directory (the key
install, update and enable use), never by a name another plugin declares. A router that runs startup
code (a FastAPI lifespan, startup handlers) is mounted without running it: only a restart does, and the
outcome says so (``restart: "startup"``).

``plugins.isolation: host`` and a secondary profile's plugins run in that profile's plugin host: it is
told to forget those plugins' APIs (:meth:`hermes_cli.plugin_host.PluginHost.asgi_reset`), so their next
import is fresh, as in a host that just started. A secondary profile's forwarder also sends its copy's
code revision with each request, so its host imports an API edited on disk on the next request.
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

_log = logging.getLogger(__name__)

_MODULE_PREFIX = "hermes_dashboard_plugin_"
# Module names Hermes' agent-side loaders give plugin code: those loaders replace them on their reload.
_AGENT_LOADED = ("hermes_plugins.", "plugins.", "_hermes_")
# One reload at a time: two at once would each report a route table the other was rebuilding.
_reload_lock = threading.Lock()


def _module_file(module: Any) -> Optional[str]:
    """``__file__`` (or a namespace package's first path) read from the module's own namespace:
    attribute access would run a lazily loaded module's import."""
    try:
        namespace = object.__getattribute__(module, "__dict__")
        return namespace.get("__file__") or next(iter(namespace.get("__path__") or ()), None)
    except (Exception, SystemExit):  # health: allow BLE001 -- an arbitrary sys.modules entry; it is not ours
        return None


def plugin_code_modules(names: Iterable[str], plugin_dirs: Iterable[Any]) -> list[str]:
    """``sys.modules`` names holding the code of plugins ``names`` (living in ``plugin_dirs``), which a
    cold start imports again: each one's dashboard API module, and every module loaded from a file under
    one of those directories that no agent-side loader owns (siblings loaded by path or through
    ``sys.path``, a package-style API's submodules). Installed packages (a ``venv``/``site-packages``
    there) and hidden directories are not plugin code."""
    owns = tuple(f"{_MODULE_PREFIX}{name}" for name in names)
    dirs = [Path(str(plugin_dir)) for plugin_dir in plugin_dirs]
    bases = []
    for plugin_dir in dirs:
        try:
            bases.append(plugin_dir.resolve())
        except (OSError, RuntimeError):
            continue
    # Only a file under one of the directories as given or resolved is resolved: resolving every
    # module's file costs syscalls per module, on every failed import of a plugin.
    prefixes = tuple({str(d) for d in (*dirs, *bases)})
    found = []
    for module_name, module in list(sys.modules.items()):  # snapshot: imports run concurrently
        if module_name in owns or module_name.startswith(tuple(own + "." for own in owns)):
            found.append(module_name)
            continue
        file = _module_file(module) if bases and not module_name.startswith(_AGENT_LOADED) else None
        try:
            path = Path(str(file)).resolve() if file and str(file).startswith(prefixes) else None
        except (OSError, RuntimeError):
            path = None
        parts = next((path.relative_to(base).parts for base in bases if path and path.is_relative_to(base)), None)
        if parts is not None and not any(p in ("venv", "site-packages", "dist-packages") or p.startswith(".")
                                         for p in parts):
            found.append(module_name)
    return found


def forget_plugin_code(names: Iterable[str], plugin_dirs: Iterable[Any]) -> None:
    """Drop the :func:`plugin_code_modules` of plugins ``names`` from ``sys.modules``."""
    for module_name in plugin_code_modules(names, plugin_dirs):
        sys.modules.pop(module_name, None)


def _plugin_route_name(route: Any) -> str:
    """``<name>`` of a mounted ``/api/plugins/<name>/...`` route, else "" (the hot-mount fallback too)."""
    path = getattr(route, "path", "")
    parts = path.split("/")  # ['', 'api', 'plugins', '<name>', ...]
    return parts[3] if path.startswith("/api/plugins/") and len(parts) > 3 and "{" not in parts[3] else ""


def runs_startup_code(router: Any) -> bool:
    """``router`` declares startup or shutdown code (``APIRouter(lifespan=...)``, ``on_startup`` /
    ``on_shutdown`` handlers), read as FastAPI's ``include_router`` merges it: only an app that starts
    afterwards runs it, so a reload mounts the routes without it."""
    lifespan = getattr(router, "lifespan_context", None)
    return bool(getattr(router, "on_startup", None) or getattr(router, "on_shutdown", None)
                or (lifespan is not None and type(lifespan).__name__ != "_DefaultLifespan"))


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


def _reset_host(names: set) -> None:
    """The active profile's plugin host forgets the dashboard APIs of ``names``, when it is running."""
    from hermes_cli.plugins import get_plugin_manager
    host = getattr(get_plugin_manager(), "_plugin_host_instance", None)
    if host is not None and host.alive:
        host.asgi_reset(sorted(names))


def _plugin_dir_name(dashboard_dir: Any) -> str:
    """The plugin's directory name (its key: what install, update and enable name it by)."""
    return Path(str(dashboard_dir)).parent.name


def _touched(requested: set, *listings: list) -> dict[str, str]:
    """``{dashboard name: plugin directory name}`` of the plugins ``requested`` names: those whose
    directory is a requested key (never another plugin that merely declares that name), in either
    listing, plus each requested name as a dashboard name (only that plugin may be named so): a
    plugin whose dashboard name changed has routes under both."""
    found = {name: name for name in requested}
    for plugin in (p for listing in listings for p in listing):
        if plugin.get("name") and (directory := _plugin_dir_name(plugin.get("_dir", ""))) in requested:
            found[plugin["name"]] = directory
    return found


def _outcomes(names: dict, before: set, served: set, errors: dict, startup: set) -> dict[str, dict[str, str]]:
    """Each touched plugin's outcome, keyed by dashboard name; ``plugin`` is its directory name, the
    one the caller asked for. ``restart: "startup"``: reloaded, but its router runs startup code."""
    out: dict[str, dict[str, str]] = {name: {"status": "reloaded"} for name in served - set(errors)}
    out.update({name: {"status": "failed", "error": error} for name, error in errors.items()})
    out.update({name: {"status": "removed"} for name in before - served - set(errors)})
    for name, outcome in out.items():
        outcome["plugin"] = names.get(name, name)
        if name in startup and outcome["status"] == "reloaded":
            outcome["restart"] = "startup"
    return out


def _reload_launch_profile(requested: set) -> dict[str, dict[str, str]]:
    from fastapi import FastAPI
    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    from hermes_cli.web_server import _get_dashboard_plugins, app
    with dashboard._launch_profile_scope():
        old = _get_dashboard_plugins()
        new = _get_dashboard_plugins(force_rescan=True)
        # What is mounted now, even from a directory the listings no longer have (renamed, removed).
        mounted = dict(dashboard._plugin_api_sources)
        names = _touched(requested, old, new)
        names.update({n: _plugin_dir_name(d) for n, d in mounted.items() if _plugin_dir_name(d) in requested})
        discovered = {p.get("name", ""): p for p in new if p.get("name") in names}
        hosted = isolation_mode() == ISOLATION_HOST
        if hosted:
            _reset_host(set(names))
        with dashboard._plugin_api_mount_lock:
            before = {n for n in map(_plugin_route_name, app.router.routes) if n in names}
            # Mounted or not: a failed import leaves the siblings it loaded behind. The live routes
            # keep the modules they were built from until they are swapped out below.
            sources = {Path(p["_dir"]).parent for p in (*old, *new) if p.get("name") in names}
            forget_plugin_code(names, sources | {Path(d).parent for n, d in mounted.items() if n in names})
            for name in names:
                dashboard._plugin_api_load_errors.pop(name, None)
                dashboard._plugin_api_sources.pop(name, None)
                dashboard._plugin_api_startup.discard(name)
            # Built on a scratch app, so the old routes keep serving while the new code imports.
            scratch = FastAPI()
            dashboard._mount_discovered_plugin_apis(scratch, only=set(names))
            fresh = [r for r in scratch.router.routes if _plugin_route_name(r) in names]
            kept = [r for r in app.router.routes if _plugin_route_name(r) not in names]
            at = next((i for i, r in enumerate(kept)
                       if getattr(r, "endpoint", None) is dashboard._plugin_api_hot_mount), len(kept))
            # A new list, published at once: a request iterating the old one finishes on it, so it
            # sees the old generation of these routes or the new one, never neither.
            app.router.routes = kept[:at] + fresh + kept[at:]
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
    return _outcomes(names, before, served, errors, startup)


def _reload_profile(home: Path, requested: set) -> dict[str, dict[str, str]]:
    """A secondary profile's plugins (the active scope): its plugin host forgets the requested plugins'
    APIs and its plugin list is scanned again, so their next request imports as a cold host would."""
    from hermes_cli.plugins_revision import source_digest
    from hermes_cli.web_server_dashboard import _plugin_api_mount_skip_reason, _plugin_enable_sets_here
    from hermes_cli.web_server_plugin_profiles import _runs_in_process, profile_dashboard_plugins

    def hosted(plugins: list) -> dict:
        return {p["name"]: p for p in plugins if p.get("name") in names and p.get("_api_file")
                and not _runs_in_process(p) and not _plugin_api_mount_skip_reason(p, enabled, disabled)}

    enabled, disabled = _plugin_enable_sets_here()
    old = profile_dashboard_plugins(home)
    new = profile_dashboard_plugins(home, force_rescan=True)
    names = _touched(requested, old, new)
    before = set(hosted(old))
    _reset_host(set(names))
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
    return _outcomes(names, before, set(served), errors, startup)


def reload_plugin_apis(names: Iterable[str]) -> dict[str, dict[str, str]]:
    """Reload the dashboard APIs of plugins ``names`` in the active profile as a restart would (module
    docstring); every other plugin's API is left as it is.

    ``{plugin: {"status": "reloaded" | "failed" | "removed", "error": str}}`` for each of them that served
    an API before or serves one now: ``failed`` did not load (``error`` says why) and does not serve, as
    after a restart; ``removed`` served one and no longer does (its API is gone, or it was disabled).
    Empty in a process that does not host the dashboard app, or for no names. Never raises. Blocking:
    rescans the plugin directories and imports plugin code."""
    requested = {str(n) for n in names if n}
    if "hermes_cli.web_server" not in sys.modules or not requested:
        return {}
    from hermes_cli.web_server_plugin_profiles import secondary_profile_home
    with _reload_lock:
        home = secondary_profile_home()
        try:
            return _reload_launch_profile(requested) if home is None else _reload_profile(home, requested)
        except Exception:  # health: allow BLE001 -- best-effort after an update; the update itself succeeded
            _log.warning("Dashboard plugin API reload failed", exc_info=True)
            return {}
