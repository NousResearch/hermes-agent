"""Reload a profile's dashboard plugin APIs exactly as a restart loads them.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live` in this process, or the
gateway's ``reload-plugins`` verb when a CLI changed the plugin) :func:`reload_plugin_apis` does for the
active profile what a cold start does: the launch profile's plugin routes are dropped with every module
loaded from those plugins' own code, discovery runs again, and the startup sweep
(``web_server_dashboard._mount_discovered_plugin_apis``) mounts them through the same trust gates. A
plugin whose new code does not import then fails as it would at startup (its routes answer 404, or its
plugin host's error) and the outcome says so. Requests already running finish on the old routes.

``plugins.isolation: host`` and a secondary profile's plugins run in that profile's plugin host: it is
told to forget every API it imported (:meth:`hermes_cli.plugin_host.PluginHost.asgi_reset`), so the next
import is fresh, as in a host that just started.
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
    bases = []
    for plugin_dir in plugin_dirs:
        try:
            bases.append(Path(str(plugin_dir)).resolve())
        except (OSError, RuntimeError):
            continue
    found = []
    for module_name, module in list(sys.modules.items()):  # snapshot: imports run concurrently
        if module_name in owns or module_name.startswith(tuple(own + "." for own in owns)):
            found.append(module_name)
            continue
        file = _module_file(module) if bases and not module_name.startswith(_AGENT_LOADED) else None
        try:
            path = Path(str(file)).resolve() if file else None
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


# The plugin host gets this long to import an API before the reload reports it failed.
_HOSTED_LOAD_TIMEOUT_SECS = 30.0


def _host_load(plugin: dict) -> Optional[str]:
    """Have the active profile's plugin host import ``plugin``'s dashboard API now: None when it did,
    else the error. Call after the trust gates passed: it runs the code."""
    from hermes_cli.plugin_isolation import requested_plugin_host
    try:
        requested_plugin_host().asgi_load(plugin["name"], str(plugin["_dir"]), str(plugin["_api_file"]),
                                          timeout=_HOSTED_LOAD_TIMEOUT_SECS)
    except Exception as exc:  # health: allow BLE001 -- the host runs third-party code; reported, not raised
        _log.warning("Plugin %s: its plugin host could not load the dashboard API", plugin["name"], exc_info=True)
        return str(exc) or type(exc).__name__
    return None


def _reset_host() -> None:
    """The active profile's plugin host forgets every dashboard API it imported, when it is running."""
    from hermes_cli.plugins import get_plugin_manager
    host = getattr(get_plugin_manager(), "_plugin_host_instance", None)
    if host is not None and host.alive:
        host.asgi_reset()


def _outcomes(before: set, served: set, errors: dict) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {name: {"status": "reloaded"} for name in served - set(errors)}
    out.update({name: {"status": "failed", "error": error} for name, error in errors.items()})
    out.update({name: {"status": "removed"} for name in before - served - set(errors)})
    return out


def _reload_launch_profile() -> dict[str, dict[str, str]]:
    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    from hermes_cli.web_server import _get_dashboard_plugins, app
    with dashboard._launch_profile_scope():
        old_dirs = {p.get("name", ""): Path(p["_dir"]).parent for p in _get_dashboard_plugins()}
        discovered = {p.get("name", ""): p for p in _get_dashboard_plugins(force_rescan=True)}
        hosted = isolation_mode() == ISOLATION_HOST
        if hosted:
            _reset_host()
        with dashboard._plugin_api_mount_lock:
            routes = app.router.routes
            before = {n for n in map(_plugin_route_name, routes) if n}
            # One slice assignment: a request iterating the list on the loop thread never skips a route.
            routes[:] = [r for r in routes if not _plugin_route_name(r)]
            app.openapi_schema = None
            # Every plugin's code, mounted or not: a failed import leaves the siblings it loaded behind.
            forget_plugin_code({*before, *old_dirs, *discovered},
                               {*old_dirs.values(), *(Path(p["_dir"]).parent for p in discovered.values())})
            dashboard._plugin_api_load_errors.clear()
            dashboard._mount_discovered_plugin_apis(app)
            served = {n for n in map(_plugin_route_name, app.router.routes) if n}
            errors = dict(dashboard._plugin_api_load_errors)
        for name in served if hosted else ():
            plugin = discovered.get(name)
            if plugin is not None and plugin.get("source") == "user" and (error := _host_load(plugin)):
                errors[name] = error
    return _outcomes(before, served, errors)


def _reload_profile(home: Path) -> dict[str, dict[str, str]]:
    """A secondary profile's plugins (the active scope): its plugin host forgets every API it imported
    and its plugin list is scanned again, so its next request imports as a cold host would."""
    from hermes_cli.web_server_dashboard import _plugin_api_mount_skip_reason, _plugin_enable_sets_here
    from hermes_cli.web_server_plugin_profiles import _runs_in_process, profile_dashboard_plugins

    def hosted(plugins: list) -> dict:
        return {p["name"]: p for p in plugins if p.get("_api_file") and not _runs_in_process(p)
                and not _plugin_api_mount_skip_reason(p, enabled, disabled)}

    enabled, disabled = _plugin_enable_sets_here()
    before = set(hosted(profile_dashboard_plugins(home)))
    _reset_host()
    served = hosted(profile_dashboard_plugins(home, force_rescan=True))
    errors = {name: error for name, plugin in served.items() if (error := _host_load(plugin))}
    return _outcomes(before, set(served), errors)


def reload_plugin_apis() -> dict[str, dict[str, str]]:
    """Reload the active profile's dashboard plugin APIs as a restart would (module docstring).

    ``{plugin: {"status": "reloaded" | "failed" | "removed", "error": str}}`` for every plugin that served
    an API before or serves one now: ``failed`` did not load (``error`` says why) and does not serve, as
    after a restart; ``removed`` served one and no longer does (its API is gone, or it was disabled).
    Empty in a process that does not host the dashboard app. Never raises. Blocking: rescans the plugin
    directories and imports plugin code."""
    if "hermes_cli.web_server" not in sys.modules:
        return {}
    from hermes_cli.web_server_plugin_profiles import secondary_profile_home
    with _reload_lock:
        home = secondary_profile_home()
        try:
            return _reload_launch_profile() if home is None else _reload_profile(home)
        except Exception:  # health: allow BLE001 -- best-effort after an update; the update itself succeeded
            _log.warning("Dashboard plugin API reload failed", exc_info=True)
            return {}
