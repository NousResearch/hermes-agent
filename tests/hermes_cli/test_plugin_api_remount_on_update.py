"""An updated plugin's dashboard API serves its new code without a server restart.

``dashboard/plugin_api.py`` used to be imported once per process: a mounted plugin was never mounted
again, and its module (with the sibling modules it loads by path, as the mobile connector's does)
stayed in ``sys.modules``. After an update the routes kept answering from the old code until restart.

Every update surface now remounts the plugin whose dashboard code changed, and only that one:
the dashboard's update endpoint, the Desktop / TUI ``plugins.manage`` update, and the ``activate``
endpoint ``hermes plugins update`` calls from another process.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from hermes_cli import plugins, plugins_activation, web_server, web_server_plugin_remount
from hermes_cli.plugin_host import PluginHost
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon  # the multiplexed daemon stand-in fixture (its plugin host is a recorder)
_REAL_ASGI_REQUEST = PluginHost.asgi_request

ACTIVATE = "/api/dashboard/agent-plugins/activate"

# The mobile connector's shape: plugin_api.py loads its sibling modules by path and merges their routers.
_PLUGIN_API = '''
import importlib.util
import sys
from pathlib import Path

from fastapi import APIRouter


def _load_sibling(suffix, filename):
    mod_name = f"{__name__}_{suffix}"
    spec = importlib.util.spec_from_file_location(mod_name, Path(__file__).resolve().with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


push_api = _load_sibling("push", "push_api.py")
router = APIRouter()
router.routes.extend(push_api.router.routes)
'''

_PUSH_API = '''
from fastapi import APIRouter

router = APIRouter()


@router.get("/push/version")
async def version():
    return {{"version": "{version}"}}
{extra}
'''

_NEW_ROUTE = '''

@router.get("/push/devices")
async def devices():
    return {"devices": []}
'''

_STEADY_API = '''
from fastapi import APIRouter

router = APIRouter()
calls = []


@router.get("/count")
async def count():
    calls.append(1)
    return {"calls": len(calls)}
'''


def _write_plugin(home: Path, name: str, files: dict) -> Path:
    plugin = home / "plugins" / name
    dashboard = plugin / "dashboard"
    dashboard.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\ndescription: t\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (dashboard / "manifest.json").write_text(json.dumps({"name": name, "api": "plugin_api.py"}), encoding="utf-8")
    for filename, body in files.items():
        (dashboard / filename).write_text(body, encoding="utf-8")
    # As an update's housekeeping does: bytecode is matched by size and whole-second mtime, and these
    # rewrites keep both.
    shutil.rmtree(dashboard / "__pycache__", ignore_errors=True)
    return plugin


def _write_connector(home: Path, version: str, extra: str = "") -> Path:
    return _write_plugin(home, "connector", {
        "plugin_api.py": _PLUGIN_API, "push_api.py": _PUSH_API.format(version=version, extra=extra)})


def _enable(*names: str, disabled: tuple = ()) -> None:
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {}).update(enabled=list(names), disabled=list(disabled))
    save_config(cfg)


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """The real dashboard app on a disposable home with two enabled user plugins, both mounted."""
    from starlette.testclient import TestClient

    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins._reset_plugin_managers_for_tests()
    original_routes = list(web_server.app.router.routes)
    revisions = dict(web_server_plugin_remount._mounted_revisions)
    web_server._dashboard_plugins_cache = None
    _write_connector(home, "v1")
    _write_plugin(home, "steady", {"plugin_api.py": _STEADY_API})
    _enable("connector", "steady")
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v1"}
    assert client.get("/api/plugins/steady/count").json() == {"calls": 1}
    try:
        yield client, home
    finally:
        client.close()
        web_server.app.router.routes[:] = original_routes
        web_server._dashboard_plugins_cache = None
        web_server_plugin_remount._mounted_revisions.clear()
        web_server_plugin_remount._mounted_revisions.update(revisions)
        for name in [n for n in sys.modules if n.startswith(("hermes_dashboard_plugin_connector",
                                                             "hermes_dashboard_plugin_steady"))]:
            sys.modules.pop(name, None)
        plugins._reset_plugin_managers_for_tests()


def _update_through_the_dashboard(client, home, monkeypatch) -> dict:
    """``POST /api/dashboard/agent-plugins/<name>/update``: the pull is played by a file rewrite."""
    from hermes_cli import plugins_cmd_update

    def pull(target, *_args, **_kwargs):
        _write_connector(home, "v2", _NEW_ROUTE)
        return "Updated connector"

    monkeypatch.setattr(plugins_cmd_update, "_pull_plugin_update", pull)
    response = client.post("/api/dashboard/agent-plugins/connector/update", json={})
    assert response.status_code == 200, response.text
    return response.json()


def _update_through_plugins_manage(client, home, monkeypatch) -> dict:
    """The Desktop / TUI ``plugins.manage`` ``update`` action, in the process hosting the dashboard."""
    from hermes_cli import plugins_cmd_update
    from tui_gateway import server

    def pull(target, *_args, **_kwargs):
        _write_connector(home, "v2", _NEW_ROUTE)
        return "Updated connector"

    monkeypatch.setattr(plugins_cmd_update, "_pull_plugin_update", pull)
    response = server.handle_request({"id": "1", "method": "plugins.manage",
                                      "params": {"action": "update", "name": "connector"}})
    assert response.get("error") is None, response
    return response["result"]


def _update_through_the_cli(client, home, monkeypatch) -> dict:
    """``hermes plugins update`` in another process: it changed the files, then asks this backend to
    go live (``notify_serve_backend`` posts to the activate endpoint)."""
    _write_connector(home, "v2", _NEW_ROUTE)
    response = client.post(ACTIVATE, json={"name": "connector", "home": str(home)})
    assert response.status_code == 200 and response.json()["ok"] is True, response.text
    return response.json()


@pytest.mark.parametrize("update", [_update_through_the_dashboard, _update_through_plugins_manage,
                                    _update_through_the_cli])
def test_an_updated_plugin_serves_its_new_dashboard_api_without_a_restart(backend, monkeypatch, update):
    client, home = backend
    # A gateway that reloaded its plugins and rebuilt the plugin's platform adapter answers the nudge.
    monkeypatch.setattr(plugins_activation, "reload_running_gateway", lambda: {
        "reloaded": True, "activations": [], "platforms_restarted": ["push"]})
    steady_module = sys.modules["hermes_dashboard_plugin_steady"]
    steady_routes = [r for r in web_server.app.router.routes if getattr(r, "path", "").startswith("/api/plugins/steady")]
    old_sibling = sys.modules["hermes_dashboard_plugin_connector_push"]
    assert client.get("/api/plugins/connector/push/devices").status_code == 404

    result = update(client, home, monkeypatch)

    # The sibling module's new code answers, and the route the update added exists.
    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v2"}
    assert client.get("/api/plugins/connector/push/devices").json() == {"devices": []}
    assert sys.modules["hermes_dashboard_plugin_connector_push"] is not old_sibling
    assert result["activation"]["live_now"]["dashboard_apis"] == ["connector"], result
    # The plugin nobody updated keeps its routes, its module and that module's state.
    assert sys.modules["hermes_dashboard_plugin_steady"] is steady_module
    assert [r for r in web_server.app.router.routes
            if getattr(r, "path", "").startswith("/api/plugins/steady")] == steady_routes
    assert client.get("/api/plugins/steady/count").json() == {"calls": 2}
    # One generation of the updated plugin's routes, still ahead of the SPA catch-all.
    paths = [getattr(r, "path", "") for r in web_server.app.router.routes]
    assert paths.count("/api/plugins/connector/push/version") == 1
    if update is not _update_through_the_cli:
        # Hooks reloaded, the adapter rebuilt, the routes remounted: nothing is left for a restart.
        assert result["restart_required"] is False and result["gateway_reloaded"] is True, result
        assert result["platforms_restarted"] == ["push"], result


def test_no_gateway_answering_still_asks_for_a_restart(backend, monkeypatch):
    client, home = backend
    monkeypatch.setattr(plugins_activation, "reload_running_gateway", lambda: None)
    result = _update_through_the_dashboard(client, home, monkeypatch)
    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v2"}
    assert result["restart_required"] is True and "platforms_restarted" not in result, result


def test_an_activation_with_no_code_change_remounts_nothing(backend):
    client, home = backend
    module = sys.modules["hermes_dashboard_plugin_connector"]
    routes = list(web_server.app.router.routes)

    response = client.post(ACTIVATE, json={"name": "steady", "home": str(home)})

    assert response.json()["ok"] is True
    assert "dashboard_apis" not in response.json()["activation"]["live_now"]
    assert sys.modules["hermes_dashboard_plugin_connector"] is module
    assert web_server.app.router.routes == routes


def test_an_update_that_does_not_import_keeps_the_previous_version_serving(backend):
    client, home = backend
    modules = {name: sys.modules[name] for name in ("hermes_dashboard_plugin_connector",
                                                    "hermes_dashboard_plugin_connector_push")}
    routes = list(web_server.app.router.routes)
    _write_connector(home, "v2", "\nraise RuntimeError('broken update')\n")

    response = client.post(ACTIVATE, json={"name": "connector", "home": str(home)})

    activation = response.json()["activation"]
    assert activation["dashboard_api_failed"] == ["connector"], activation
    assert "dashboard_apis" not in activation["live_now"]
    assert web_server.app.router.routes == routes
    assert {name: sys.modules.get(name) for name in modules} == modules
    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v1"}
    assert client.get("/api/plugins/steady/count").json() == {"calls": 2}
    assert "failed to load" in plugins_activation.activation_hint(
        {"gateway_reloaded": True, "activation": activation})


def test_an_updated_plugin_that_is_now_disabled_is_not_imported_again(backend):
    client, home = backend
    module = sys.modules["hermes_dashboard_plugin_connector"]
    _write_connector(home, "v2", "\nraise SystemExit('imported a disabled plugin')\n")
    _enable("steady", disabled=("connector",))

    response = client.post(ACTIVATE, json={"name": "steady", "home": str(home)})

    assert response.json()["ok"] is True
    assert "dashboard_api_failed" not in response.json()["activation"]
    assert sys.modules["hermes_dashboard_plugin_connector"] is module
    assert client.get("/api/plugins/connector/push/version").status_code == 404  # the runtime gate


def test_a_plugin_named_like_another_ones_sibling_module_is_not_evicted(backend):
    """``connector_push`` is a plugin of its own: its module name is also what ``connector``'s
    ``push`` sibling is called, and only the file it was loaded from tells them apart."""
    client, home = backend
    _write_plugin(home, "connector_x", {"plugin_api.py": _STEADY_API})
    _enable("connector", "steady", "connector_x")
    assert client.get("/api/plugins/connector_x/count").json() == {"calls": 1}
    other = sys.modules["hermes_dashboard_plugin_connector_x"]

    _write_connector(home, "v2")
    assert client.post(ACTIVATE, json={"name": "connector", "home": str(home)}).json()["ok"] is True

    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v2"}
    assert sys.modules["hermes_dashboard_plugin_connector_x"] is other
    assert client.get("/api/plugins/connector_x/count").json() == {"calls": 2}


def test_the_plugin_host_reloads_a_hosted_api_when_its_revision_changes(tmp_path):
    """``plugins.isolation: host``: the dashboard sends the mounted revision with each request, and
    the host re-imports the API (siblings included) when it differs from the one it loaded."""
    from hermes_cli.plugin_host_child import HostRuntime
    from hermes_cli.plugins_revision import source_digest

    dashboard = _write_connector(tmp_path, "v1") / "dashboard"
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    params = {"plugin": "hosted-connector", "dashboard_dir": str(dashboard), "api_file": "plugin_api.py"}

    def paths(app) -> list:
        return sorted(getattr(r, "path", "") for r in app.router.routes if "/push/" in getattr(r, "path", ""))

    try:
        first = runtime._asgi_app({**params, "revision": source_digest(dashboard)})
        assert runtime._asgi_app({**params, "revision": source_digest(dashboard)}) is first
        assert paths(first) == ["/push/version"]

        _write_connector(tmp_path, "v2", _NEW_ROUTE)
        second = runtime._asgi_app({**params, "revision": source_digest(dashboard)})
        assert second is not first and paths(second) == ["/push/devices", "/push/version"]

        # A caller that sends no revision (an older dashboard) keeps the app already loaded.
        assert runtime._asgi_app(params) is second

        _write_connector(tmp_path, "v3", "\nraise RuntimeError('broken update')\n")
        assert runtime._asgi_app({**params, "revision": source_digest(dashboard)}) is second
    finally:
        for name in [n for n in sys.modules if n.startswith("hermes_dashboard_plugin_hosted-connector")]:
            sys.modules.pop(name, None)


def _shutdown_hosts() -> None:
    for manager in list(plugins._plugin_managers_by_home.values()):
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


_VERSION = "/api/plugins/connector/push/version"


@pytest.mark.platforms("posix")  # the host is a real child process
def test_a_hosted_update_is_live_only_once_the_plugin_host_loaded_it(daemon, monkeypatch):
    """``plugins.isolation: host``: this process only forwards, so the remount asks the plugin host to
    import the new revision first. A version that does not import is reported failed and the host
    keeps serving the one it has; a good one is served by the next request, with no host restart."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    monkeypatch.setattr(web_server_plugin_remount, "_mounted_revisions", {})
    _write_connector(daemon.launch, "v1")
    consent_gate._plugins(daemon.launch, enabled=["connector"], isolation="host")
    version = lambda: daemon.client.get(_VERSION, headers=daemon.owner).json()
    try:
        assert version() == {"version": "v1"}
        mounted = web_server_plugin_remount.mounted_api_revision("connector")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": [], "failed": []}

        _write_connector(daemon.launch, "v2", "\nraise RuntimeError('broken update')\n")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": [], "failed": ["connector"]}
        assert web_server_plugin_remount.mounted_api_revision("connector") == mounted
        assert version() == {"version": "v1"}

        _write_connector(daemon.launch, "v3")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": ["connector"], "failed": []}
        assert web_server_plugin_remount.mounted_api_revision("connector") != mounted
        assert version() == {"version": "v3"}
        assert "hermes_dashboard_plugin_connector" not in sys.modules  # never imported in this process
    finally:
        _shutdown_hosts()


@pytest.mark.platforms("posix")  # the host is a real child process
def test_a_secondary_profiles_updated_copy_is_served_by_its_next_request(daemon, monkeypatch):
    """A secondary profile's own copy is forwarded to that profile's plugin host and never mounted
    here, so no remount covers it: the forwarder sends the copy's revision with each request."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    _write_connector(daemon.beta, "v1")
    consent_gate._plugins(daemon.beta, enabled=["connector"])
    consent_gate._plugins(daemon.launch)
    version = lambda: daemon.client.get(_VERSION, headers=daemon.beta_ticket())
    try:
        assert version().json() == {"version": "v1"}
        _write_connector(daemon.beta, "v2", _NEW_ROUTE)
        assert version().json() == {"version": "v2"}
        devices = daemon.client.get("/api/plugins/connector/push/devices", headers=daemon.beta_ticket())
        assert devices.json() == {"devices": []}

        # A broken update: the host keeps the version it loaded.
        _write_connector(daemon.beta, "v3", "\nraise RuntimeError('broken update')\n")
        assert version().json() == {"version": "v2"}
        assert "hermes_dashboard_plugin_connector" not in sys.modules
    finally:
        _shutdown_hosts()


def test_the_secondary_forwarder_sends_its_copys_revision(daemon, monkeypatch):
    from hermes_cli.plugins_revision import source_digest

    sent = []

    def record(host, plugin, dashboard_dir, api_file, *args, **kwargs):
        sent.append(kwargs.get("revision"))
        return {"status": 200, "headers": [], "body": b"{}"}

    monkeypatch.setattr(PluginHost, "asgi_request", record)
    dashboard = _write_connector(daemon.beta, "v1") / "dashboard"
    consent_gate._plugins(daemon.beta, enabled=["connector"])
    consent_gate._plugins(daemon.launch)
    assert daemon.client.get(_VERSION, headers=daemon.beta_ticket()).status_code == 200
    _write_connector(daemon.beta, "v2")
    assert daemon.client.get(_VERSION, headers=daemon.beta_ticket()).status_code == 200
    first, second = sent
    assert first and second == source_digest(dashboard) and first != second


_COUNTING_API = '''
import builtins

from fastapi import APIRouter

builtins.remount_test_imports.append(1)
builtins.remount_test_gate.wait(10)
router = APIRouter()
count = 0


@router.get("/count")
async def count_calls():
    global count
    count += 1
    return count
'''


def test_concurrent_requests_for_a_new_revision_share_one_app(tmp_path):
    """Two requests arriving for a revision the host has not loaded used to import it twice and
    publish two apps, each with its own module state. The check, the import and the publication are
    one step now: the second request waits and gets the first one's app."""
    import builtins
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from starlette.testclient import TestClient

    from hermes_cli.plugin_host_child import HostRuntime
    from tests.waiting import wait_until

    dashboard = _write_plugin(tmp_path, "counting", {"plugin_api.py": _COUNTING_API}) / "dashboard"
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    params = {"plugin": "counting", "dashboard_dir": str(dashboard), "api_file": "plugin_api.py", "revision": "r1"}
    builtins.remount_test_imports, builtins.remount_test_gate = [], threading.Event()
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(runtime._asgi_app, dict(params)) for _ in range(2)]
            wait_until(lambda: builtins.remount_test_imports, timeout=10, what="the first import to start")
            assert not builtins.remount_test_gate.wait(0.3)  # time for a second import to start, were it allowed
            builtins.remount_test_gate.set()
            first, second = [job.result(timeout=20) for job in jobs]
        assert builtins.remount_test_imports == [1]
        assert first is second
        assert [TestClient(app).get("/count").json() for app in (first, second)] == [1, 2]
    finally:
        del builtins.remount_test_imports, builtins.remount_test_gate
        sys.modules.pop("hermes_dashboard_plugin_counting", None)


def test_a_validating_load_raises_and_leaves_the_loaded_app_published(tmp_path):
    from hermes_cli.plugin_host_child import HostRuntime

    dashboard = _write_connector(tmp_path, "v1") / "dashboard"
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    params = {"plugin": "validated-connector", "dashboard_dir": str(dashboard), "api_file": "plugin_api.py"}
    try:
        runtime.op_asgi_load({**params, "revision": "r1"})
        loaded = runtime._asgi_app({**params, "revision": "r1"})
        modules = {n: m for n, m in sys.modules.items() if n.startswith("hermes_dashboard_plugin_validated-connector")}

        _write_connector(tmp_path, "v2", "\nraise RuntimeError('broken update')\n")
        with pytest.raises(RuntimeError, match="broken update"):
            runtime.op_asgi_load({**params, "revision": "r2"})
        assert runtime._asgi_app({**params, "revision": "r1"}) is loaded
        assert {n: sys.modules.get(n) for n in modules} == modules
    finally:
        for name in [n for n in sys.modules if n.startswith("hermes_dashboard_plugin_validated-connector")]:
            sys.modules.pop(name, None)


def test_a_failed_non_strict_load_does_not_cache_the_failed_revision(tmp_path):
    """A transient import error on a request falls back to the previous app without caching it under
    the failed revision, so a later request or strict validating load still imports the new version."""
    from hermes_cli.plugin_host_child import HostRuntime

    dashboard = tmp_path / "dashboard"
    dashboard.mkdir()
    api = dashboard / "plugin_api.py"
    flag = dashboard / "ready"
    api.write_text("from fastapi import APIRouter\nrouter = APIRouter()\nversion = 1\n", encoding="utf-8")
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    params = {"plugin": "transient-connector", "dashboard_dir": str(dashboard), "api_file": "plugin_api.py"}
    try:
        old = runtime._asgi_app({**params, "revision": "r1"})
        api.write_text(
            "from pathlib import Path\nfrom fastapi import APIRouter\n"
            "if not Path(__file__).with_name('ready').exists(): raise RuntimeError('not ready')\n"
            "router = APIRouter()\nversion = 2\n",
            encoding="utf-8",
        )
        # Non-strict request falls back to v1, and must NOT publish v1 under r2.
        assert runtime._asgi_app({**params, "revision": "r2"}) is old
        # Once the transient failure clears, strict load imports v2 rather than hitting a poisoned cache.
        flag.touch()
        assert runtime.op_asgi_load({**params, "revision": "r2"}) is True
        assert sys.modules["hermes_dashboard_plugin_transient-connector"].version == 2
    finally:
        sys.modules.pop("hermes_dashboard_plugin_transient-connector", None)


def test_the_revision_reads_only_the_plugins_own_files(tmp_path):
    """A link inside the plugin names a file outside it: that file is not read, so an edit to it is
    not this plugin's update; re-pointing the link is. The plugin directory itself may be a link."""
    from hermes_cli.plugins_revision import source_digest

    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "api.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "shared.py").write_text("label = 1\n", encoding="utf-8")
    (outside / "other.py").write_text("label = 1\n", encoding="utf-8")
    plain = source_digest(plugin)

    (plugin / "linked.py").symlink_to(outside / "shared.py")
    (plugin / "vendored").symlink_to(outside, target_is_directory=True)
    linked = source_digest(plugin)
    assert linked != plain  # the link itself is part of the plugin
    (outside / "shared.py").write_text("label = 2\n", encoding="utf-8")
    assert source_digest(plugin) == linked

    (plugin / "linked.py").unlink()
    (plugin / "linked.py").symlink_to(outside / "other.py")
    assert source_digest(plugin) != linked

    alias = tmp_path / "alias"
    alias.symlink_to(plugin, target_is_directory=True)
    assert source_digest(alias) == source_digest(plugin)
    (plugin / "api.py").write_text("x = 2\n", encoding="utf-8")
    assert source_digest(alias) == source_digest(plugin) != linked
