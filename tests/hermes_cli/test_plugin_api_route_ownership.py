"""Hermes recognizes the route-table entries of a mounted plugin API without reading their paths.

``FastAPI.include_router`` used to add one route per path. Since FastAPI 0.137 it adds a single entry for
the whole router, and that entry has no ``path``: a mounted plugin then looked unmounted, so an update was
skipped and one request to an unknown path below the plugin mounted it again without end.

Each ``route_table`` test runs with the installed FastAPI (``installed``) and with ``_RouterEntry``, a
stand-in that gives the pinned FastAPI the newer table shape (``one_entry_per_router``).
"""
from __future__ import annotations

import json
import shutil
import sys

import pytest
from fastapi import APIRouter, FastAPI
from starlette.routing import BaseRoute, Match

from hermes_cli import web_server, web_server_dashboard, web_server_plugin_remount
from hermes_cli.web_server_plugin_remount import plugin_route_owner, remount_updated_plugin_apis
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon  # the dashboard app as a gateway serves it, on a disposable home
_INCLUDE_ROUTER = FastAPI.include_router

_API = '''
from fastapi import APIRouter, WebSocket

router = APIRouter()
nested = APIRouter(prefix="/nested")
calls = []


@nested.get("/version")
async def nested_version():
    return {{"version": "{version}"}}


@router.get("/version")
async def version():
    calls.append(1)
    return {{"version": "{version}", "calls": len(calls)}}


@router.get("/only-{version}")
async def only():
    return {{}}


@router.websocket("/events")
async def events(ws: WebSocket):
    await ws.accept()
    await ws.send_text("{version}")
    await ws.close()


router.include_router(nested)
'''


class _RouterEntry(BaseRoute):
    """One pathless table entry serving every route of an included router."""

    def __init__(self, router, **options):
        scratch = FastAPI(openapi_url=None)
        _INCLUDE_ROUTER(scratch, router, **options)
        self.served = scratch.router.routes

    def matches(self, scope):
        for route in self.served:
            match, child_scope = route.matches(scope)
            if match is Match.FULL:
                return match, {**child_scope, "test.route": route}
        return Match.NONE, {}

    async def handle(self, scope, receive, send):
        await scope["test.route"].handle(scope, receive, send)


@pytest.fixture(params=["installed", "one_entry_per_router"])
def route_table(request, monkeypatch):
    if request.param == "one_entry_per_router":
        monkeypatch.setattr(FastAPI, "include_router",
                            lambda app, router, **options: app.router.routes.append(_RouterEntry(router, **options)))


@pytest.fixture
def mounts(monkeypatch):
    """The names passed to each hot-mount attempt; a request that keeps mounting fails the test."""
    attempts = []
    hot_mount = web_server_dashboard._try_hot_mount_plugin_api

    def counted(name):
        attempts.append(name)
        assert len(attempts) < 6, f"one request keeps mounting: {attempts}"
        return hot_mount(name)

    monkeypatch.setattr(web_server_dashboard, "_try_hot_mount_plugin_api", counted)
    monkeypatch.setattr(web_server_plugin_remount, "_mounted_revisions", {})
    return attempts


def _write(home, name, source):
    dashboard = home / "plugins" / name / "dashboard"
    dashboard.mkdir(parents=True, exist_ok=True)
    (dashboard / "manifest.json").write_text(json.dumps({"name": name, "api": "plugin_api.py"}), encoding="utf-8")
    (dashboard / "plugin_api.py").write_text(source, encoding="utf-8")
    shutil.rmtree(dashboard / "__pycache__", ignore_errors=True)  # a rewrite can keep size and mtime


def _get(daemon, path):
    return daemon.client.get(f"/api/plugins/{path}", headers=daemon.owner)


def _owners():
    return [plugin_route_owner(entry) for entry in web_server.app.router.routes]


def test_an_update_replaces_the_plugins_entries_and_no_other(daemon, route_table, mounts):
    # ``probe`` is a prefix of the other plugin's name.
    for name in ("probe", "probe-two"):
        _write(daemon.launch, name, _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe", "probe-two"])
    assert _get(daemon, "probe/version").json() == {"version": "v1", "calls": 1}
    assert _get(daemon, "probe-two/version").json() == {"version": "v1", "calls": 1}
    table = list(web_server.app.router.routes)

    _write(daemon.launch, "probe", _API.format(version="v2"))
    assert remount_updated_plugin_apis() == {"remounted": ["probe"], "failed": []}

    assert _get(daemon, "probe/version").json() == {"version": "v2", "calls": 1}
    assert _get(daemon, "probe/nested/version").json() == {"version": "v2"}
    assert _get(daemon, "probe/only-v2").status_code == 200
    assert _get(daemon, "probe/only-v1").status_code == 404
    socket = f"/api/plugins/probe/events?token={web_server._SESSION_TOKEN}"
    with daemon.client.websocket_connect(socket) as ws:
        assert ws.receive_text() == "v2"
    assert _get(daemon, "probe-two/version").json() == {"version": "v1", "calls": 2}

    # Same positions, so both stay ahead of the hot-mount fallback and the SPA catch-all, and every
    # entry that is not the updated plugin's is the object it was.
    updated = web_server.app.router.routes
    assert _owners() == [plugin_route_owner(entry) for entry in table]
    assert all((old is new) == (plugin_route_owner(old) != "probe") for old, new in zip(table, updated, strict=True))


def test_a_failed_update_keeps_the_previous_entries(daemon, route_table, mounts):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    assert _get(daemon, "probe/version").status_code == 200
    table = list(web_server.app.router.routes)
    for broken in ("raise RuntimeError('broken update')\n", "from fastapi import APIRouter\nrouter = APIRouter()\n"):
        _write(daemon.launch, "probe", broken)
        assert remount_updated_plugin_apis() == {"remounted": [], "failed": ["probe"]}
        assert [id(entry) for entry in web_server.app.router.routes] == [id(entry) for entry in table]
        assert _get(daemon, "probe/version").json()["version"] == "v1"


def test_an_unknown_path_mounts_the_plugin_once(daemon, route_table, mounts):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    assert _get(daemon, "probe/no-such-route").status_code == 404
    assert mounts == ["probe"]
    module, owners = sys.modules["hermes_dashboard_plugin_probe"], _owners()
    assert "probe" in owners

    assert _get(daemon, "probe/no-such-route").status_code == 404
    assert sys.modules["hermes_dashboard_plugin_probe"] is module
    assert _owners() == owners


def test_a_mounted_plugin_is_not_mounted_again(daemon, route_table, mounts):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    assert _get(daemon, "probe/version").status_code == 200
    plugin = next(p for p in web_server._get_dashboard_plugins() if p["name"] == "probe")
    table = list(web_server.app.router.routes)
    assert web_server_dashboard._mount_one_plugin_api(web_server.app, plugin, {"probe"}, set()) is False
    assert web_server.app.router.routes == table


def test_a_restored_route_table_decides_whether_the_plugin_is_mounted(daemon, route_table, mounts):
    """Nothing beside the table remembers a mount: the plugin mounts again after its entries went, and
    entries that come back are recognized."""
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    routes = web_server.app.router.routes
    without = list(routes)
    assert _get(daemon, "probe/version").json()["calls"] == 1
    mounted = list(routes)

    routes[:] = without
    assert not web_server_dashboard._plugin_api_mounted(web_server.app, "probe")
    assert _get(daemon, "probe/version").json()["calls"] == 1  # imported afresh
    routes[:] = mounted
    assert web_server_dashboard._plugin_api_mounted(web_server.app, "probe")
    assert _get(daemon, "probe/version").json()["calls"] == 2


def test_one_request_mounts_at_most_once_whatever_the_table_says(daemon, mounts, monkeypatch):
    """The bound is the request's own, not a consequence of recognizing the mounted plugin."""
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    monkeypatch.setattr(web_server_dashboard, "_plugin_api_mounted", lambda *_: False)
    assert _get(daemon, "probe/no-such-route").status_code == 404
    assert mounts == ["probe"]


def test_a_router_without_routes_adds_nothing(daemon, route_table, mounts):
    _write(daemon.launch, "probe", "from fastapi import APIRouter\nrouter = APIRouter()\n")
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    table = list(web_server.app.router.routes)
    assert _get(daemon, "probe/anything").status_code == 404
    assert mounts == ["probe"]
    assert web_server_dashboard._try_hot_mount_plugin_api("probe") is False  # nothing went live
    assert web_server.app.router.routes == table


def test_a_router_that_fails_to_include_leaves_the_table_as_it_was(daemon, mounts, monkeypatch):
    def include_partly(app, router, **options):
        _INCLUDE_ROUTER(app, router, **options)
        raise RuntimeError("second route is invalid")

    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    table = list(web_server.app.router.routes)
    monkeypatch.setattr(FastAPI, "include_router", include_partly)
    assert _get(daemon, "probe/version").status_code == 404
    assert web_server.app.router.routes == table


class _UnmarkableEntry(BaseRoute):
    """A table entry that refuses new attributes, so it cannot be marked as the plugin's."""

    def __setattr__(self, name, value):
        raise AttributeError(f"cannot set {name}")

    def matches(self, scope):
        return Match.NONE, {}


def _add_an_unmarkable_entry(monkeypatch, method):
    """Make the app's ``method`` add its entries and then one that cannot be marked."""
    add = getattr(FastAPI, method)

    def with_unmarkable(app, *args, **options):
        add(app, *args, **options)
        app.router.routes.append(_UnmarkableEntry())

    monkeypatch.setattr(FastAPI, method, with_unmarkable)


def test_a_mount_whose_entries_cannot_be_marked_leaves_the_table_as_it_was(daemon, route_table, mounts, monkeypatch):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    plugin = next(p for p in web_server._get_dashboard_plugins(force_rescan=True) if p["name"] == "probe")
    table = list(web_server.app.router.routes)
    _add_an_unmarkable_entry(monkeypatch, "include_router")

    router = APIRouter()
    router.add_api_route("/version", _write)
    with pytest.raises(AttributeError, match="cannot set"):
        web_server_plugin_remount.include_plugin_router(web_server.app, "probe", router, [])
    assert web_server.app.router.routes == table

    assert web_server_dashboard._mount_one_plugin_api(web_server.app, plugin, {"probe"}, set()) is False
    assert web_server.app.router.routes == table


def test_an_update_whose_entries_cannot_be_marked_keeps_the_previous_version(daemon, route_table, mounts, monkeypatch):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    assert _get(daemon, "probe/version").json() == {"version": "v1", "calls": 1}
    table = list(web_server.app.router.routes)

    _write(daemon.launch, "probe", _API.format(version="v2"))
    _add_an_unmarkable_entry(monkeypatch, "include_router")
    assert remount_updated_plugin_apis() == {"remounted": [], "failed": ["probe"]}
    assert web_server.app.router.routes == table
    assert _get(daemon, "probe/version").json() == {"version": "v1", "calls": 2}


def test_a_hosted_route_that_cannot_be_marked_is_not_left_behind(daemon, mounts, monkeypatch):
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"], isolation="host")
    plugin = next(p for p in web_server._get_dashboard_plugins(force_rescan=True) if p["name"] == "probe")
    table = list(web_server.app.router.routes)
    _add_an_unmarkable_entry(monkeypatch, "add_api_route")
    with pytest.raises(AttributeError, match="cannot set"):
        web_server_dashboard._mount_one_plugin_api(web_server.app, plugin, {"probe"}, set())
    assert web_server.app.router.routes == table


def test_a_hosted_plugins_forwarding_route_is_recognized(daemon, mounts):
    """``plugins.isolation: host`` adds its route without ``include_router``; the host is a recorder."""
    _write(daemon.launch, "probe", _API.format(version="v1"))
    consent_gate._plugins(daemon.launch, enabled=["probe"], isolation="host")
    assert _get(daemon, "probe/version").json() == {"hosted": True}
    assert _owners().count("probe") == 1
    assert web_server_dashboard._plugin_api_mounted(web_server.app, "probe")


def test_a_secondary_profile_never_reaches_the_launch_profiles_mounted_copy(daemon, route_table, mounts, monkeypatch, tmp_path):
    """The launch profile's own plugin replaced a bundled one of that name and was removed after it was
    mounted. Its router is still in the table, so a secondary profile's bundled copy must not be served by it."""
    from hermes_cli import plugins

    _write(tmp_path / "bundled-home", "probe", _API.format(version="bundled"))
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "bundled-home" / "plugins")
    _write(daemon.launch, "probe", _API.format(version="launch"))
    consent_gate._plugins(daemon.launch, enabled=["probe"])
    consent_gate._plugins(daemon.beta)
    assert _get(daemon, "probe/version").json()["version"] == "launch"

    shutil.rmtree(daemon.launch / "plugins" / "probe")
    web_server._get_dashboard_plugins(force_rescan=True)
    assert _get(daemon, "probe/version?profile=beta").json() == {"hosted": True}
