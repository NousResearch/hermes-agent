"""Remount a dashboard plugin's backend API after the plugin was updated, without a restart.

A plugin's ``dashboard/plugin_api.py`` is imported once and its router mounted under
``/api/plugins/<name>/``; the module (and the sibling modules it loads itself) then stay in
``sys.modules``, so an updated plugin kept serving its old routes until the server restarted.

Every mount records the :func:`hermes_cli.plugins_revision.source_digest` of the plugin's dashboard
directory. After a plugin change (:func:`hermes_cli.plugins_activation.load_and_go_live`, which every
update surface reaches) :func:`remount_updated_plugin_apis` compares each mounted plugin's directory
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


def note_api_mounted(name: str, dashboard_dir: Any) -> None:
    """Record the code revision plugin ``name``'s API was just mounted from."""
    _mounted_revisions[name] = source_digest(dashboard_dir)


def mounted_api_revision(name: str) -> str:
    """The revision recorded at ``name``'s last mount, "" when it was never mounted."""
    return _mounted_revisions.get(name, "")


def api_module_names(name: str, dashboard_dir: Any) -> list[str]:
    """``sys.modules`` names holding plugin ``name``'s dashboard API: its own module, and every
    ``hermes_dashboard_plugin_<name>_*`` module loaded from a file inside its dashboard directory (the
    siblings a ``plugin_api.py`` loads by path). The file check keeps a plugin called ``<name>_x`` out."""
    own = f"{_MODULE_PREFIX}{name}"
    try:
        base = Path(str(dashboard_dir)).resolve()
    except (OSError, RuntimeError):
        return [own] if own in sys.modules else []
    names = []
    for module_name, module in list(sys.modules.items()):  # snapshot: imports run concurrently
        if module_name != own and not module_name.startswith(own + "_"):
            continue
        origin = getattr(module, "__file__", None)
        try:
            inside = bool(origin) and Path(str(origin)).resolve().is_relative_to(base)
        except (OSError, RuntimeError, ValueError):
            inside = False
        if inside or module_name == own:
            names.append(module_name)
    return names


# Set on every route-table entry Hermes adds for a plugin; the value is the plugin's name.
_OWNER_ATTR = "hermes_plugin_api"


def claim_plugin_routes(entries: list, name: str) -> bool:
    """Mark route-table ``entries`` just added for plugin ``name``; whether there were any."""
    for entry in entries:
        setattr(entry, _OWNER_ATTR, name)
    return bool(entries)


def plugin_route_owner(entry: Any) -> Optional[str]:
    """The plugin whose API route-table ``entry`` belongs to, None for every other entry.

    The mark lives on the entry, not in a registry, so a rebuilt or restored route table cannot leave
    a stale record. An entry's ``path`` cannot answer this: since FastAPI 0.137 ``include_router`` adds
    one entry for the whole router, and that entry has no path."""
    return getattr(entry, _OWNER_ATTR, None)


def include_plugin_router(app: Any, name: str, router: Any, dependencies: list) -> bool:
    """``app.include_router`` for plugin ``name``; whether it now has routes. A router without any, or
    one that fails to include or to be marked, leaves the route table as it was, whatever the FastAPI
    version adds."""
    routes = app.router.routes
    before = len(routes)
    try:
        app.include_router(router, prefix=f"/api/plugins/{name}", dependencies=dependencies)
        if not router.routes:
            del routes[before:]
        return claim_plugin_routes(routes[before:], name)
    except Exception:
        del routes[before:]
        raise


def _build_routes(plugin: dict, enabled_set: set, disabled_set: set) -> Optional[list]:
    """The routes a fresh mount of ``plugin`` yields, built on a scratch app so the live route table
    is untouched until they exist; None when a gate refuses it or its code does not load. The
    previous modules are back in ``sys.modules`` whenever this returns None."""
    from fastapi import FastAPI
    from hermes_cli.web_server_dashboard import _mount_one_plugin_api
    name, dashboard_dir = plugin["name"], plugin["_dir"]
    if not _hosted_update_loads(plugin):
        return None
    previous = {n: sys.modules.pop(n) for n in api_module_names(name, dashboard_dir) if n in sys.modules}
    previous_revision = _mounted_revisions.get(name)
    scratch = FastAPI()
    try:
        mounted = _mount_one_plugin_api(scratch, plugin, enabled_set, disabled_set)
    except (Exception, SystemExit):  # health: allow BLE001 -- third-party plugin code; preserve old routes
        _log.warning("Plugin %s: API remount failed", name, exc_info=True)
        mounted = False
    fresh = [r for r in scratch.router.routes if plugin_route_owner(r) == name] if mounted else []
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


def _hosted_update_loads(plugin: dict, *, promote: bool = False) -> bool:
    """``plugins.isolation: host``: whether the launch profile's plugin host imported the plugin's
    updated dashboard API (it then serves it; a failure leaves it on the version it had). True without
    asking when the plugin runs in this process. Call after the trust gates passed: it runs the code.
    ``promote``: the new routes are live, so the version it had is over."""
    from hermes_cli import plugin_isolation
    if plugin.get("source") in ("bundled", "project") or plugin_isolation.isolation_mode() != plugin_isolation.ISOLATION_HOST:
        return True
    name, dashboard_dir = plugin["name"], str(plugin["_dir"])
    try:
        plugin_isolation.requested_plugin_host().asgi_load(
            name, dashboard_dir, str(plugin["_api_file"]), source_digest(dashboard_dir),
            timeout=_HOSTED_LOAD_TIMEOUT_SECS, **({"promote": True} if promote else {}))
    except Exception:  # health: allow BLE001 -- the host runs third-party code; any failure keeps the old version
        _log.warning("Plugin %s: its plugin host could not load the updated API", name, exc_info=True)
        return False
    return True


def _remount_one(app: Any, plugin: dict, enabled_set: set, disabled_set: set) -> bool:
    """Swap plugin's live routes for freshly built ones. Caller holds ``_plugin_api_mount_lock``."""
    name = plugin["name"]
    fresh = _build_routes(plugin, enabled_set, disabled_set)
    if fresh is None:
        return False
    routes = app.router.routes
    stale = {id(r) for r in routes if plugin_route_owner(r) == name}
    at = next((i for i, r in enumerate(routes) if id(r) in stale), len(routes))
    kept = [r for r in routes if id(r) not in stale]
    # One slice assignment: a request iterating the list on the loop thread sees the old table or
    # the new one, never a table with neither generation of this plugin's routes.
    routes[:] = kept[:at] + fresh + kept[at:]
    app.openapi_schema = None
    _hosted_update_loads(plugin, promote=True)  # when it fails, the next request replaces the old version
    _log.info("Remounted updated plugin API routes: /api/plugins/%s/", name)
    return True


def remount_updated_plugin_apis() -> dict[str, list[str]]:
    """Remount every mounted dashboard plugin API whose directory changed since its mount.

    ``{"remounted": [names], "failed": [names]}``; ``failed`` keep serving their previous version
    (the new code did not import or has no router). A plugin the gates refuse now is left alone. Never raises. A no-op in a process that
    does not host the dashboard app. Blocking: rescans the plugin directories and imports plugin code."""
    result: dict[str, list[str]] = {"remounted": [], "failed": []}
    if "hermes_cli.web_server" not in sys.modules or not _mounted_revisions:
        return result
    try:
        from hermes_cli import web_server_dashboard as dashboard
        from hermes_cli.plugins_cmd import _get_disabled_set, _get_enabled_set
        from hermes_cli.web_server import _get_dashboard_plugins, app
        with dashboard._launch_profile_scope(), dashboard._plugin_api_mount_lock:
            enabled_set, disabled_set = _get_enabled_set(), _get_disabled_set()
            for plugin in _get_dashboard_plugins(force_rescan=True):
                name = plugin.get("name", "")
                recorded = _mounted_revisions.get(name)
                if (recorded is None or not plugin.get("_api_file")
                        or not dashboard._plugin_api_mounted(app, name)
                        or source_digest(plugin["_dir"]) == recorded
                        # Refused now (disabled since its mount): the runtime gate already answers for it.
                        or dashboard._plugin_api_mount_skip_reason(plugin, enabled_set, disabled_set)):
                    continue
                done = _remount_one(app, plugin, enabled_set, disabled_set)
                result["remounted" if done else "failed"].append(name)
    except Exception:  # health: allow BLE001 -- best-effort after an update; the update itself succeeded
        _log.warning("Dashboard plugin API remount sweep failed", exc_info=True)
    return result
