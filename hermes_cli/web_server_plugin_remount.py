"""Remount a dashboard plugin's backend API after the plugin was updated, without a restart.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

One rule decides what serves, in every mode (:func:`slot_action`): per ``(profile, plugin)`` the serving
API is one slot (:data:`_slots`), recording the dashboard directory it came from and that directory's
:func:`hermes_cli.plugins_revision.source_digest`. It is REPLACED only by a new API that imported, and
CLEARED only when the plugin's directory exists and confirms it has no API (:func:`confirmed_no_api`: no
manifest, no ``api`` entry, or no such file). Anything else (an import error, the directory missing
mid-swap while a lower-priority copy shows) keeps the slot serving and is reported failed.

After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live` in this process, or the
gateway's ``reload-plugins`` verb when a CLI changed the plugin and the gateway hosts the dashboard app)
:func:`remount_updated_plugin_apis` applies the rule to each slot whose directory changed, so an
untouched plugin keeps its routes and its module state. The launch profile's mounts go through
``_mount_one_plugin_api``, so the trust gates are the ones a first mount passes; a plugin they now
refuse is left alone. New routes replace the old ones in one slice assignment, at their position.

``plugins.isolation: host`` and a secondary profile's own copies run in that profile's plugin host:
this process only forwards. The host keeps one slot per plugin too, and is sent the revision to serve
plus the one serving now, the only one it may fall back on when the new one does not import. A
remount has the host import the new revision first and records it only when that import succeeded; a
secondary profile's forwarder (``web_server_plugin_profiles``) applies the same rule per request.

Code the API imports from elsewhere in the plugin (a package beside ``dashboard/``) is not reloaded: the
plugin's agent half may share it and keep state in it. An update of such a plugin names those modules
(:func:`kept_modules`), so the user learns that a restart loads them.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Optional

from hermes_cli.plugins_revision import source_digest

_log = logging.getLogger(__name__)

_MODULE_PREFIX = "hermes_dashboard_plugin_"


@dataclass
class _Slot:
    """What serves one profile's ``/api/plugins/<name>/``: the dashboard directory its API came from and
    that directory's revision (:func:`source_digest`) when it was loaded; for the launch profile also the
    whole plugin's revision when it was last mounted or swept (an update outside ``dashboard/``)."""
    dashboard_dir: Path
    revision: str
    plugin_revision: str = ""


# (profile home key, plugin name) -> the slot serving that plugin's dashboard API in that profile. The
# launch profile's slots are this process's mounts; another profile's are what its plugin host serves.
_slots: dict[tuple[str, str], _Slot] = {}

# What :func:`slot_action` decides for a slot.
KEEP, CLEAR, REPLACE = "keep", "clear", "replace"


def _key(home: Any, name: str) -> tuple[str, str]:
    from hermes_constants import get_process_hermes_home, hermes_home_key
    return hermes_home_key(home if home is not None else get_process_hermes_home()), name


def slot(name: str, home: Any = None) -> Optional[_Slot]:
    """The slot serving plugin ``name`` in the profile at ``home`` (default: the launch profile)."""
    return _slots.get(_key(home, name))


def note_slot(name: str, dashboard_dir: Any, revision: str, home: Any = None) -> None:
    """Record that plugin ``name``'s API from ``dashboard_dir`` at ``revision`` serves the profile at
    ``home`` (default: the launch profile) now."""
    dashboard = Path(str(dashboard_dir))
    _slots[_key(home, name)] = _Slot(dashboard, revision, source_digest(dashboard.parent))


def forget_slot(name: str, home: Any = None) -> Optional[_Slot]:
    return _slots.pop(_key(home, name), None)


def note_api_mounted(name: str, dashboard_dir: Any) -> None:
    """Record the code revision plugin ``name``'s API was just mounted from (the launch profile's)."""
    note_slot(name, dashboard_dir, source_digest(dashboard_dir))


def mounted_api_revision(name: str) -> str:
    """The revision recorded at ``name``'s last mount, "" when it was never mounted."""
    return (slot(name) or _Slot(Path(), "")).revision


def confirmed_no_api(dashboard_dir: Any) -> bool:
    """Whether the plugin owning ``dashboard_dir`` confirms it has no dashboard API: its directory exists
    and ``dashboard/`` has no manifest, a manifest without a (safe) ``api`` entry, or one naming a file
    that does not exist. A missing plugin directory (a publication swaps whole directories) or a
    manifest that does not parse (mid-write) confirms nothing."""
    from hermes_cli.web_server_dashboard import _safe_plugin_api_relpath
    dashboard = Path(str(dashboard_dir))
    if not dashboard.parent.is_dir():
        return False
    try:
        data = json.loads((dashboard / "manifest.json").read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    api = _safe_plugin_api_relpath(data.get("api") if isinstance(data, dict) else None, dashboard_dir=dashboard)
    return not api or not (dashboard / api).is_file()


def slot_action(recorded: Optional[_Slot], candidate: Optional[dict]) -> str:
    """The one rule for a plugin's serving dashboard API in one profile, given what serves it now
    (``recorded``) and that profile's fresh discovery entry for the plugin (``candidate``):

    * ``KEEP`` while the recorded plugin directory is missing (mid-swap: a lower-priority copy found
      meanwhile is not an update), or when discovery found nothing that confirms anything;
    * ``CLEAR`` when the directory discovery names (else the recorded one) exists and confirms no API
      (:func:`confirmed_no_api`), or nothing serves and nothing was found;
    * ``REPLACE`` otherwise: try the candidate. Only an API that imported takes the slot; a failure
      keeps the recorded one serving and is reported failed.
    """
    if recorded is not None and not recorded.dashboard_dir.parent.is_dir():
        return KEEP
    target = Path(str(candidate["_dir"])) if candidate else (recorded.dashboard_dir if recorded else None)
    if target is None or confirmed_no_api(target):
        return CLEAR
    return REPLACE if candidate else KEEP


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
    imported through ``sys.path``, or a submodule of a package-style API). They are the API's and are reloaded with it; code elsewhere in the
    plugin is not (:func:`kept_modules`), nor what the agent half's loader imported from ``dashboard/``
    (it shares that module with the API)."""
    own = f"{_MODULE_PREFIX}{name}"
    try:
        base = Path(str(dashboard_dir)).resolve()
    except (OSError, RuntimeError):
        return [own] if own in sys.modules else []
    # A plugin called ``<name>_x`` has its own dashboard directory, so the file check keeps it out.
    return [module_name for module_name, module in list(sys.modules.items())  # snapshot: imports run concurrently
            if module_name == own or (module_name.startswith((own + "_", own + ".")) and _in_dashboard_dir(module, base))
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
    previous modules and slot are back whenever this returns None."""
    from fastapi import FastAPI
    from hermes_cli.web_server_dashboard import _mount_one_plugin_api
    name, dashboard_dir = plugin["name"], plugin["_dir"]
    previous = {n: sys.modules.pop(n) for n in api_module_names(name, dashboard_dir) if n in sys.modules}
    previous_slot = slot(name)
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
    if previous_slot is None:
        forget_slot(name)
    else:
        _slots[_key(None, name)] = previous_slot
    return None


# The plugin host gets this long to import an updated API before the update counts as failed.
_HOSTED_LOAD_TIMEOUT_SECS = 30.0


def _host_load(plugin: dict) -> Optional[list[str]]:
    """Have the active profile's plugin host import ``plugin``'s dashboard API as it is on disk: the
    :func:`kept_modules` there, or None when that failed (the host keeps the version it serves). Call
    after the trust gates passed: it runs the code."""
    from hermes_cli import plugin_isolation
    name, dashboard_dir = plugin["name"], str(plugin["_dir"])
    try:
        return plugin_isolation.requested_plugin_host().asgi_load(
            name, dashboard_dir, str(plugin["_api_file"]), source_digest(dashboard_dir),
            timeout=_HOSTED_LOAD_TIMEOUT_SECS)
    except Exception:  # health: allow BLE001 -- the host runs third-party code; any failure keeps the old version
        _log.warning("Plugin %s: its plugin host could not load the updated API", name, exc_info=True)
        return None


def _load_hosted_update(plugin: dict) -> Optional[list[str]]:
    """``plugins.isolation: host``: :func:`_host_load` in the launch profile's plugin host; empty
    without asking when the plugin runs in this process."""
    from hermes_cli import plugin_isolation
    if plugin.get("source") in ("bundled", "project") or plugin_isolation.isolation_mode() != plugin_isolation.ISOLATION_HOST:
        return []
    return _host_load(plugin)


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


def _unmount_one(app: Any, name: str) -> None:
    """Drop plugin ``name``'s live routes and modules; the next request answers 404. Caller holds
    ``_plugin_api_mount_lock``."""
    from hermes_cli.web_server_dashboard import _plugin_api_hot_mount
    recorded = forget_slot(name)
    routes = app.router.routes
    routes[:] = [r for r in routes
                 if not _is_plugin_route(r, name) or getattr(r, "endpoint", None) is _plugin_api_hot_mount]
    app.openapi_schema = None
    for module_name in api_module_names(name, recorded.dashboard_dir) if recorded is not None else ():
        sys.modules.pop(module_name, None)
    _log.info("Unmounted plugin API routes the update removed: /api/plugins/%s/", name)


def _unchanged(recorded: _Slot, plugin: dict) -> bool:
    dashboard = Path(str(plugin["_dir"]))
    return (dashboard == recorded.dashboard_dir and source_digest(dashboard) == recorded.revision
            and source_digest(dashboard.parent) == recorded.plugin_revision)


def _sweep_one(app: Any, plugin: dict, enabled_set: set, disabled_set: set, result: dict) -> None:
    """Remount one changed plugin's API and record the outcome in ``result``. A change outside its
    dashboard directory remounts nothing; it only reports what stayed loaded."""
    name, dashboard_dir = plugin["name"], plugin["_dir"]
    before = plugin_modules(dashboard_dir)
    kept_in_host = _load_hosted_update(plugin)
    recorded = slot(name) or _Slot(Path(), "")
    changed = Path(str(dashboard_dir)) != recorded.dashboard_dir or source_digest(dashboard_dir) != recorded.revision
    if kept_in_host is None or (changed and not _remount_one(app, plugin, enabled_set, disabled_set)):
        result["failed"].append(name)  # the recorded slot stays, so the next sweep tries again
        return
    if changed:
        result["remounted"].append(name)
    if (current := slot(name)) is not None:
        current.plugin_revision = source_digest(Path(str(dashboard_dir)).parent)
    if kept := {*kept_in_host, *kept_modules(dashboard_dir, before)}:
        result.setdefault("kept", {})[name] = sorted(kept)


def _keep(name: str, recorded: _Slot, result: dict) -> None:
    _log.warning("Plugin %s: no update to load from %s (missing, or its manifest unreadable); the version "
                 "serving keeps serving", name, recorded.dashboard_dir.parent)
    result["failed"].append(name)


def _slot_names(home: Any) -> list[str]:
    key = _key(home, "")[0]
    return [name for (profile, name) in list(_slots) if profile == key]


def _sweep_launch_profile(result: dict) -> None:
    """:func:`slot_action` for every API this process mounted for the launch profile."""
    from hermes_cli import web_server_dashboard as dashboard
    from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set
    from hermes_cli.web_server import _get_dashboard_plugins, app
    if not _slot_names(None):
        return
    with dashboard._launch_profile_scope(), dashboard._plugin_api_mount_lock:
        enabled_set, disabled_set = _get_enabled_set(), _get_disabled_set()
        discovered = {p.get("name", ""): p for p in _get_dashboard_plugins(force_rescan=True)}
        for name in _slot_names(None):
            recorded, plugin = slot(name), discovered.get(name)
            if recorded is None or not dashboard._plugin_api_mounted(app, name):
                continue
            action = slot_action(recorded, plugin)
            if action == CLEAR:
                _unmount_one(app, name)
                result["removed"].append(name)
            elif action == KEEP or plugin is None:
                _keep(name, recorded, result)
            # Refused now (disabled since its mount): the runtime gate already answers for it.
            elif not _unchanged(recorded, plugin) and not dashboard._plugin_api_mount_skip_reason(
                    plugin, enabled_set, disabled_set):
                _sweep_one(app, plugin, enabled_set, disabled_set, result)


def _sweep_profile(home: Path, result: dict) -> None:
    """:func:`slot_action` for every API the plugin host of the profile at ``home`` (the active scope, a
    secondary profile) serves through this process: an update it imports is recorded, so the next
    request is served by it; one that does not import leaves the version the host serves."""
    from hermes_cli.web_server_dashboard import _plugin_api_mount_skip_reason, _plugin_enable_sets_here
    from hermes_cli.web_server_plugin_profiles import profile_dashboard_plugins, runs_in_process
    names = _slot_names(home)
    if not names:
        return
    discovered = {p.get("name", ""): p for p in profile_dashboard_plugins(home, force_rescan=True)}
    enabled_set, disabled_set = _plugin_enable_sets_here()
    for name in names:
        recorded, plugin = slot(name, home), discovered.get(name)
        if recorded is None:
            continue
        action = slot_action(recorded, plugin)
        if action == CLEAR:
            forget_slot(name, home)
            result["removed"].append(name)
        elif action == KEEP or plugin is None:
            _keep(name, recorded, result)
        elif runs_in_process(plugin):
            forget_slot(name, home)  # this process's router serves that copy now
        elif _unchanged(recorded, plugin) or _plugin_api_mount_skip_reason(plugin, enabled_set, disabled_set):
            continue
        elif (kept := _host_load(plugin)) is None:
            result["failed"].append(name)
        else:
            note_slot(name, plugin["_dir"], source_digest(plugin["_dir"]), home)
            result["remounted"].append(name)
            if kept:
                result.setdefault("kept", {})[name] = sorted(kept)


def remount_updated_plugin_apis() -> dict[str, Any]:
    """Apply :func:`slot_action` to every dashboard plugin API this process serves for the launch
    profile, and, in a secondary profile's scope, to those its plugin host serves through this process.

    ``{"remounted": [names], "failed": [names], "removed": [names]}``; ``failed`` keep serving their
    previous version (the new code did not import, or the plugin's directory is missing mid-swap);
    ``removed`` had their API confirmed gone (:func:`confirmed_no_api`) and no longer serve.
    ``"kept": {name: [modules]}`` is there when a changed plugin has :func:`kept_modules`. A plugin the
    gates refuse now is left alone. Never raises. A no-op in a process that does not host the dashboard
    app. Blocking: rescans the plugin directories and imports plugin code."""
    result: dict[str, Any] = {"remounted": [], "failed": [], "removed": []}
    if "hermes_cli.web_server" not in sys.modules or not _slots:
        return result
    from hermes_cli.web_server_plugin_profiles import secondary_profile_home
    home = secondary_profile_home()
    for sweep in (_sweep_launch_profile, None if home is None else partial(_sweep_profile, home)):
        try:
            if sweep is not None:
                sweep(result)
        except Exception:  # health: allow BLE001 -- best-effort after an update; the update itself succeeded
            _log.warning("Dashboard plugin API remount sweep failed", exc_info=True)
    return result
