"""Remount a dashboard plugin's backend API after the plugin was updated, without a restart.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

Every mount records the :func:`hermes_cli.plugins_revision.source_digest` of the plugin's dashboard
directory. After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live` in this
process, or the gateway's ``reload-plugins`` verb when a CLI changed the plugin and the gateway itself
hosts the dashboard app) :func:`remount_updated_plugin_apis` compares each mounted plugin's directory
with its record and remounts only those that changed, so an untouched plugin keeps its routes and its
module state. The decision is the launch profile's and goes through ``_mount_one_plugin_api``, so the
trust gates are the ones a first mount passes; a plugin they now refuse, or whose new code does not
import, keeps its previous routes and modules. The new routes replace the old ones in one slice
assignment, at the old ones' position.

``plugins.isolation: host``: the route here only forwards; the recorded revision rides along with each
forwarded request and the plugin host re-imports the API when it differs from the one it loaded. A
remount first has the launch profile's plugin host import the new revision, and commits to it (records
it, reports the plugin remounted) only when that import succeeded: a new version that does not import
leaves the recorded revision, so requests keep reaching the version the host has. A secondary
profile's own copy is never mounted here; its forwarder sends that copy's revision as it is on disk.

Code the API imports from elsewhere in the plugin (a package beside ``dashboard/``) is not reloaded: the
plugin's agent half may share it and keep state in it. An update of such a plugin names those modules
(:func:`kept_modules`), so the user learns that a restart loads them.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

from hermes_cli.plugins_revision import source_digest

_log = logging.getLogger(__name__)

_MODULE_PREFIX = "hermes_dashboard_plugin_"
# plugin name -> source digest of its dashboard directory when its API was last mounted.
_mounted_revisions: dict[str, str] = {}
# plugin name -> source digest of the whole plugin when it was last mounted or swept.
_plugin_revisions: dict[str, str] = {}
# plugin name -> the dashboard directory its API was last mounted from.
_mounted_dirs: dict[str, Path] = {}


def note_api_mounted(name: str, dashboard_dir: Any) -> None:
    """Record the code revision plugin ``name``'s API was just mounted from."""
    _mounted_revisions[name] = source_digest(dashboard_dir)
    _mounted_dirs[name] = Path(str(dashboard_dir))
    _plugin_revisions[name] = source_digest(Path(str(dashboard_dir)).parent)


def mounted_api_revision(name: str) -> str:
    """The revision recorded at ``name``'s last mount, "" when it was never mounted."""
    return _mounted_revisions.get(name, "")


# Module names Hermes' own loaders give plugin code (the agent half's); those loaders replace them.
_HERMES_LOADED = (_MODULE_PREFIX, "hermes_plugins.", "plugins.", "_hermes_")


def _module_paths(module: Any) -> list:
    """Its file, or every directory of a package without ``__init__.py``, read from the module's own
    namespace: attribute access would run a lazily loaded module's import."""
    try:
        namespace = object.__getattribute__(module, "__dict__")
        file = namespace.get("__file__")
        return [file] if file else list(namespace.get("__path__") or ())
    except (Exception, SystemExit):  # health: allow BLE001 -- an arbitrary sys.modules entry; it is not ours
        return []


def _in_dashboard_dir(module: Any, base: Path) -> bool:
    """Whether ``module`` was loaded from the plugin's own source under ``base`` (its dashboard
    directory): its file, or every directory of a package without ``__init__.py``. Installed packages
    and hidden directories there are not the plugin's source."""
    try:
        paths = _module_paths(module)
        inside = [Path(str(p)).resolve().relative_to(base) for p in paths]
    except (Exception, SystemExit):  # health: allow BLE001 -- outside base, or a path that no longer resolves
        return False
    return bool(inside) and not any(part in ("venv", "site-packages", "dist-packages") or part.startswith(".")
                                    for rel in inside for part in rel.parts)


def api_module_names(name: str, dashboard_dir: Any) -> list[str]:
    """``sys.modules`` names holding plugin ``name``'s dashboard API: its own module and every module
    loaded from a file inside its dashboard directory, whatever its name (a sibling loaded by path or
    imported through ``sys.path``). They are the API's and are reloaded with it; code elsewhere in the
    plugin is not (:func:`kept_modules`), nor what the agent half's loader imported from ``dashboard/``
    (it shares that module with the API)."""
    own = f"{_MODULE_PREFIX}{name}"
    try:
        base = Path(str(dashboard_dir)).resolve()
    except (OSError, RuntimeError):
        return [own] if own in sys.modules else []
    # A plugin called ``<name>_x`` has its own dashboard directory, so the file check keeps it out.
    return [module_name for module_name, module in list(sys.modules.items())  # snapshot: imports run concurrently
            if module_name == own or (module_name.startswith(own + "_") and _in_dashboard_dir(module, base))
            or (not module_name.startswith(_HERMES_LOADED) and _in_dashboard_dir(module, base))]


def plugin_modules(dashboard_dir: Any) -> dict[str, Any]:
    """The loaded modules of the plugin's own source that no Hermes loader owns (those are replaced on a
    reload): what the plugin imported itself, through ``sys.path`` or by path."""
    dashboard = Path(str(dashboard_dir))
    try:
        roots = {dashboard, dashboard.parent, dashboard.resolve(), dashboard.parent.resolve()}
    except (OSError, RuntimeError):
        return {}
    found = {}
    for name, module in list(sys.modules.items()):  # snapshot: imports run concurrently
        files = _module_paths(module)
        path = Path(str(files[0])) if files else Path()
        root = next((r for r in roots if files and path.is_relative_to(r)), None)
        if root is None or name.startswith(_HERMES_LOADED):
            continue
        parts = path.relative_to(root).parts
        if not any(part in ("venv", "site-packages") or part.startswith(".") for part in parts):
            found[name] = module
    return found


def kept_modules(dashboard_dir: Any, before: dict[str, Any]) -> list[str]:
    """Top-level names of the :func:`plugin_modules` outside the dashboard directory that are still the
    objects they were ``before`` (those inside it are the API's, :func:`api_module_names`)."""
    base = Path(str(dashboard_dir)).resolve()
    return sorted({name.partition(".")[0] for name, module in plugin_modules(dashboard_dir).items()
                   if before.get(name) is module and not _in_dashboard_dir(module, base)})


def _is_plugin_route(route: Any, name: str) -> bool:
    prefix = f"/api/plugins/{name}"
    path = getattr(route, "path", "")
    return path == prefix or path.startswith(prefix + "/")


def _build_routes(plugin: dict, enabled_set: set, disabled_set: set) -> Optional[list]:
    """The routes a fresh mount of ``plugin`` yields, built on a scratch app so the live route table
    is untouched until they exist; None when a gate refuses it or its code does not load. The
    previous modules are back in ``sys.modules`` whenever this returns None."""
    from fastapi import FastAPI
    from hermes_cli.web_server_dashboard import _mount_one_plugin_api
    name, dashboard_dir = plugin["name"], plugin["_dir"]
    previous = {n: sys.modules.pop(n) for n in api_module_names(name, dashboard_dir) if n in sys.modules}
    previous_revision = _mounted_revisions.get(name)
    scratch = FastAPI()
    try:
        mounted = _mount_one_plugin_api(scratch, plugin, enabled_set, disabled_set)
    except (Exception, SystemExit):  # health: allow BLE001 -- third-party plugin code; preserve old routes
        _log.warning("Plugin %s: API remount failed", name, exc_info=True)
        mounted = False
    fresh = [r for r in scratch.router.routes if _is_plugin_route(r, name)] if mounted else []
    if fresh:
        return fresh
    for module_name in api_module_names(name, dashboard_dir):
        sys.modules.pop(module_name, None)  # whatever the failed attempt imported
    sys.modules.update(previous)
    if previous_revision is None:
        _mounted_revisions.pop(name, None)
    else:
        _mounted_revisions[name] = previous_revision
    return None


# The plugin host gets this long to import an updated API before the update counts as failed.
_HOSTED_LOAD_TIMEOUT_SECS = 30.0


def _load_hosted_update(plugin: dict) -> Optional[list[str]]:
    """``plugins.isolation: host``: have the launch profile's plugin host import the plugin's dashboard
    API as it is on disk. The :func:`kept_modules` there, or None when that failed (it stays on the
    version it had). Empty without asking when the plugin runs in this process. Call after the trust
    gates passed: it runs the code."""
    from hermes_cli import plugin_isolation
    if plugin.get("source") in ("bundled", "project") or plugin_isolation.isolation_mode() != plugin_isolation.ISOLATION_HOST:
        return []
    name, dashboard_dir = plugin["name"], str(plugin["_dir"])
    try:
        return plugin_isolation.requested_plugin_host().asgi_load(
            name, dashboard_dir, str(plugin["_api_file"]), source_digest(dashboard_dir),
            timeout=_HOSTED_LOAD_TIMEOUT_SECS)
    except Exception:  # health: allow BLE001 -- the host runs third-party code; any failure keeps the old version
        _log.warning("Plugin %s: its plugin host could not load the updated API", name, exc_info=True)
        return None


def _remount_one(app: Any, plugin: dict, enabled_set: set, disabled_set: set) -> bool:
    """Swap plugin's live routes for freshly built ones. Caller holds ``_plugin_api_mount_lock``."""
    from hermes_cli.web_server_dashboard import _plugin_api_hot_mount
    name = plugin["name"]
    fresh = _build_routes(plugin, enabled_set, disabled_set)
    if fresh is None:
        return False
    routes = app.router.routes
    stale = {id(r) for r in routes
             if _is_plugin_route(r, name) and getattr(r, "endpoint", None) is not _plugin_api_hot_mount}
    at = next((i for i, r in enumerate(routes) if id(r) in stale), len(routes))
    kept = [r for r in routes if id(r) not in stale]
    # One slice assignment: a request iterating the list on the loop thread sees the old table or
    # the new one, never a table with neither generation of this plugin's routes.
    routes[:] = kept[:at] + fresh + kept[at:]
    app.openapi_schema = None
    _log.info("Remounted updated plugin API routes: /api/plugins/%s/", name)
    return True


def _api_gone(name: str, plugin: Optional[dict]) -> bool:
    """Whether a fresh discovery confirms that mounted plugin ``name`` has no dashboard API any more: its
    manifest dropped ``api``, the file it names is gone, or its dashboard directory has no manifest.
    A plugin that is only refused now, or whose new code fails to import, is not gone; nor one whose
    directory is missing (a publication swaps whole plugin directories, so it may be mid-swap)."""
    if plugin is None:
        recorded = _mounted_dirs.get(name)
        return (recorded is not None and recorded.parent.is_dir()
                and not (recorded / "manifest.json").is_file())
    return not plugin.get("_api_file") or not (Path(str(plugin["_dir"])) / plugin["_api_file"]).is_file()


def _unmount_one(app: Any, name: str) -> None:
    """Drop plugin ``name``'s live routes and modules; the next request answers 404. Caller holds
    ``_plugin_api_mount_lock``."""
    from hermes_cli.web_server_dashboard import _plugin_api_hot_mount
    dashboard_dir = _mounted_dirs.pop(name, None)
    routes = app.router.routes
    routes[:] = [r for r in routes
                 if not _is_plugin_route(r, name) or getattr(r, "endpoint", None) is _plugin_api_hot_mount]
    app.openapi_schema = None
    for module_name in api_module_names(name, dashboard_dir) if dashboard_dir is not None else ():
        sys.modules.pop(module_name, None)
    _mounted_revisions.pop(name, None)
    _plugin_revisions.pop(name, None)
    _log.info("Unmounted plugin API routes the update removed: /api/plugins/%s/", name)


def _sweep_one(app: Any, plugin: dict, enabled_set: set, disabled_set: set, result: dict) -> None:
    """Remount one changed plugin's API and record the outcome in ``result``. A change outside its
    dashboard directory remounts nothing; it only reports what stayed loaded."""
    name, dashboard_dir = plugin["name"], plugin["_dir"]
    before = plugin_modules(dashboard_dir)
    kept_in_host = _load_hosted_update(plugin)
    changed = source_digest(dashboard_dir) != _mounted_revisions[name]
    if kept_in_host is None or (changed and not _remount_one(app, plugin, enabled_set, disabled_set)):
        result["failed"].append(name)  # the recorded revisions stay, so the next sweep tries again
        return
    if changed:
        result["remounted"].append(name)
    _plugin_revisions[name] = source_digest(Path(str(dashboard_dir)).parent)
    if kept := {*kept_in_host, *kept_modules(dashboard_dir, before)}:
        result.setdefault("kept", {})[name] = sorted(kept)


def remount_updated_plugin_apis() -> dict[str, Any]:
    """Remount every mounted dashboard plugin API whose directory changed since its mount.

    ``{"remounted": [names], "failed": [names], "removed": [names]}``; ``failed`` keep serving their
    previous version (the new code did not import or has no router); ``removed`` had their API
    confirmed gone by the update (:func:`_api_gone`) and no longer serve. ``"kept": {name: [modules]}`` is there when a
    changed plugin has :func:`kept_modules`. A plugin the gates refuse now is left alone. Never raises. A no-op in a process
    that does not host the dashboard app. Blocking: rescans the plugin directories and imports plugin code."""
    result: dict[str, Any] = {"remounted": [], "failed": [], "removed": []}
    if "hermes_cli.web_server" not in sys.modules or not _mounted_revisions:
        return result
    try:
        from hermes_cli import web_server_dashboard as dashboard
        from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set
        from hermes_cli.web_server import _get_dashboard_plugins, app
        with dashboard._launch_profile_scope(), dashboard._plugin_api_mount_lock:
            enabled_set, disabled_set = _get_enabled_set(), _get_disabled_set()
            discovered = {p.get("name", ""): p for p in _get_dashboard_plugins(force_rescan=True)}
            for name in [n for n in list(_mounted_revisions) if _api_gone(n, discovered.get(n))]:
                if dashboard._plugin_api_mounted(app, name):
                    _unmount_one(app, name)
                    result["removed"].append(name)
            for plugin in discovered.values():
                name = plugin.get("name", "")
                recorded = _mounted_revisions.get(name)
                if (recorded is None or not plugin.get("_api_file")
                        or not dashboard._plugin_api_mounted(app, name)
                        or (source_digest(plugin["_dir"]) == recorded
                            and source_digest(Path(str(plugin["_dir"])).parent) == _plugin_revisions.get(name))
                        # Refused now (disabled since its mount): the runtime gate already answers for it.
                        or dashboard._plugin_api_mount_skip_reason(plugin, enabled_set, disabled_set)):
                    continue
                _sweep_one(app, plugin, enabled_set, disabled_set, result)
    except Exception:  # health: allow BLE001 -- best-effort after an update; the update itself succeeded
        _log.warning("Dashboard plugin API remount sweep failed", exc_info=True)
    return result
