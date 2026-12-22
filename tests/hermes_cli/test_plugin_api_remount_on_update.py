"""An updated plugin's dashboard API serves its new code without a server restart.

``dashboard/plugin_api.py`` used to be imported once per process: a mounted plugin was never mounted
again, and its module (with the sibling modules it loads by path, as the mobile connector's does)
stayed in ``sys.modules``. After an update the routes kept answering from the old code until restart.

Every update surface now remounts the plugin whose dashboard code changed, and only that one:
the dashboard's update endpoint, the Desktop / TUI ``plugins.manage`` update, and the ``activate``
endpoint ``hermes plugins update`` calls from another process.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import shutil
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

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


_ROOTED_API = """
import sys
from pathlib import Path
from fastapi import APIRouter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hosted_rootpkg_probe
router = APIRouter()


@router.get("/v")
async def v():
    return hosted_rootpkg_probe.V
"""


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
    slots = dict(web_server_plugin_remount._slots)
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
        web_server_plugin_remount._slots.clear()
        web_server_plugin_remount._slots.update(slots)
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


def test_an_update_to_a_module_outside_the_dashboard_directory_asks_for_a_restart(backend):
    """The API imports ``rootpkg_probe`` from the plugin's root, where the agent half may keep state: it
    stays loaded, whether or not the API itself is remounted, and the user is told."""
    client, home = backend
    api = ("import sys\nfrom pathlib import Path\nfrom fastapi import APIRouter\n"
           "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nimport rootpkg_probe.impl\n"
           "router = APIRouter()\n\n\n@router.get('/v')\nasync def v():\n"
           "    return ['API', rootpkg_probe.impl.VERSION, rootpkg_probe.STATE]\n")
    path = list(sys.path)

    def update(api_label: str, version: str) -> list:
        root = _write_plugin(home, "rooted", {"plugin_api.py": api.replace("API'", f"{api_label}'")})
        (root / "rootpkg_probe").mkdir(exist_ok=True)
        (root / "rootpkg_probe" / "__init__.py").write_text("STATE = []\n", encoding="utf-8")
        (root / "rootpkg_probe" / "impl.py").write_text(f"VERSION = '{version}'\n", encoding="utf-8")
        _enable("connector", "steady", "rooted")
        activation = client.post(ACTIVATE, json={"name": "rooted", "home": str(home)}).json()["activation"]
        served = client.get("/api/plugins/rooted/v").json()
        return [served, plugins_activation.activation_hint({"gateway_reloaded": True, "activation": activation})]

    try:
        assert update("a1", "v1")[0] == ["a1", "v1", []]
        sys.modules["rootpkg_probe"].STATE.append("live")
        for label, version in (("a1", "v2"), ("a2", "v3")):  # the module alone, then the API as well
            served, hint = update(label, version)
            assert served == [label, "v1", ["live"]]
            assert "Modules of rooted still loaded from before: rootpkg_probe." in hint, hint
        assert "still loaded" not in update("a2", "v3")[1]  # nothing changed: nothing to say
    finally:
        sys.path[:] = path
        for name in [n for n in sys.modules if n.startswith(("rootpkg_probe", "hermes_dashboard_plugin_rooted"))]:
            sys.modules.pop(name, None)


def _gateway_verb(monkeypatch, runner=None):
    """Route the CLI's ``reload-plugins`` call to the gateway's real verb on a private loop; returns the
    verb and a stop function."""
    from gateway.run_plugin_rewire import reload_plugins_verb
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    verb = reload_plugins_verb(runner or SimpleNamespace(adapters={}), loop)
    monkeypatch.setattr("gateway.control_socket.reload_gateway_plugins",
                        lambda home, *_args, **kwargs: verb({"home": str(kwargs.get("profile_home") or home)}))
    monkeypatch.setattr(plugins_activation, "notify_serve_backend", lambda name, home: None)

    def stop():
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()
    return verb, stop


def test_install_force_without_enable_of_an_active_plugin_serves_the_new_api(backend, monkeypatch):
    """``hermes plugins install <src> --force`` with no ``--enable``, through the real CLI dispatcher: the
    replaced plugin was live, so its new dashboard API is. Only the clone and publication are played."""
    from hermes_cli import plugins_cmd, plugins_cmd_install
    from hermes_cli._parser import build_top_level_parser
    from hermes_cli.subcommands.plugins import build_plugins_parser

    client, home = backend

    def place(identifier, **_kwargs):  # the published tree of the source's newest commit
        plugin = _write_connector(home, "v2")
        return plugin, {"name": "connector"}, "connector"

    monkeypatch.setattr(plugins_cmd, "_install_plugin_core", place)
    monkeypatch.setattr(plugins_cmd_install, "recorded_install", lambda install, **_kwargs: install())
    monkeypatch.setattr("pm.workspace.enabled_plugin_dirs",
                        lambda **_kwargs: [(home / "plugins" / n).resolve() for n in ("connector", "steady")])
    parser, subparsers, _chat = build_top_level_parser()
    build_plugins_parser(subparsers, cmd_plugins=plugins_cmd.plugins_command)
    args = parser.parse_args(["plugins", "install", f"file://{home}/src#connector", "--force", "--yes-deps"])
    _verb, stop = _gateway_verb(monkeypatch)
    try:
        args.func(args)
    finally:
        stop()

    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v2"}


def test_a_module_inside_the_dashboard_directory_is_reloaded_with_the_api(backend):
    """``plugin_api.py`` imports a sibling by plain name through ``sys.path``: it is the API's code."""
    client, home = backend
    api = ("import sys\nfrom pathlib import Path\nfrom fastapi import APIRouter\n"
           "sys.path.insert(0, str(Path(__file__).resolve().parent))\nimport inside_helper_probe\n"
           "router = APIRouter()\n\n\n@router.get('/v')\nasync def v():\n    return inside_helper_probe.V\n")
    path = list(sys.path)
    try:
        _write_plugin(home, "inner", {"plugin_api.py": api, "inside_helper_probe.py": "V = 'v1'\n"})
        _enable("connector", "steady", "inner")
        assert client.get("/api/plugins/inner/v").json() == "v1"
        _write_plugin(home, "inner", {"plugin_api.py": api, "inside_helper_probe.py": "V = 'v2'\n"})
        # The agent half's loader imported a store from dashboard/: it stays shared. An unrelated lazily
        # loaded module that fails on access stays unloaded and stops nothing.
        store = types.ModuleType("hermes_plugins.inner.dashboard.store")
        store.__file__ = str(home / "plugins" / "inner" / "dashboard" / "store.py")
        lazy = importlib.util._LazyModule("lazy_broken_probe")
        lazy.__spec__ = SimpleNamespace(loader_state={"__dict__": {}, "__class__": types.ModuleType},
                                        loader=SimpleNamespace(exec_module=lambda m: (_ for _ in ()).throw(ImportError("x"))),
                                        name="lazy_broken_probe")
        sys.modules.update({store.__name__: store, "lazy_broken_probe": lazy})
        assert sorted(web_server_plugin_remount.api_module_names("inner", home / "plugins" / "inner" / "dashboard")) == [
            "hermes_dashboard_plugin_inner", "inside_helper_probe"]

        activation = client.post(ACTIVATE, json={"name": "inner", "home": str(home)}).json()["activation"]

        assert client.get("/api/plugins/inner/v").json() == "v2"
        assert "inner" not in (activation.get("dashboard_api_kept_modules") or {}), activation
    finally:
        sys.modules.pop("hermes_plugins.inner.dashboard.store", None)
        sys.modules.pop("lazy_broken_probe", None)
        sys.path[:] = path
        for name in [n for n in sys.modules if n.startswith(("inside_helper_probe", "hermes_dashboard_plugin_inner"))]:
            sys.modules.pop(name, None)


def test_a_package_style_api_reloads_its_own_submodules(backend):
    """``api: "__init__.py"`` makes the API a package: ``from . import helper`` is its submodule."""
    client, home = backend
    api = ("from fastapi import APIRouter\nfrom . import helper\nrouter = APIRouter()\n\n\n"
           "@router.get('/v')\nasync def v():\n    return helper.V\n")

    def write(version: str) -> None:
        plugin = _write_plugin(home, "pkg", {"__init__.py": api, "helper.py": f"V = '{version}'\n"})
        (plugin / "dashboard" / "manifest.json").write_text(json.dumps({"name": "pkg", "api": "__init__.py"}), encoding="utf-8")

    try:
        write("v1")
        _enable("connector", "steady", "pkg")
        assert client.get("/api/plugins/pkg/v").json() == "v1"
        write("v2")
        assert client.post(ACTIVATE, json={"name": "pkg", "home": str(home)}).json()["ok"] is True
        assert client.get("/api/plugins/pkg/v").json() == "v2"
    finally:
        for name in [n for n in sys.modules if n.startswith("hermes_dashboard_plugin_pkg")]:
            sys.modules.pop(name, None)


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


@pytest.mark.parametrize("error", ["RuntimeError", "SystemExit"])
def test_an_update_that_does_not_import_keeps_the_previous_version_serving(backend, error):
    client, home = backend
    modules = {name: sys.modules[name] for name in ("hermes_dashboard_plugin_connector",
                                                    "hermes_dashboard_plugin_connector_push")}
    routes = list(web_server.app.router.routes)
    revision = web_server_plugin_remount.mounted_api_revision("connector")
    _write_connector(home, "v2", f"\nraise {error}('broken update')\n")

    response = client.post(ACTIVATE, json={"name": "connector", "home": str(home)})

    activation = response.json()["activation"]
    assert activation["dashboard_api_failed"] == ["connector"], activation
    assert "dashboard_apis" not in activation["live_now"]
    assert web_server.app.router.routes == routes
    assert web_server_plugin_remount.mounted_api_revision("connector") == revision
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
    monkeypatch.setattr(web_server_plugin_remount, "_slots", {})
    _write_connector(daemon.launch, "v1")
    consent_gate._plugins(daemon.launch, enabled=["connector"], isolation="host")
    version = lambda: daemon.client.get(_VERSION, headers=daemon.owner).json()
    try:
        assert version() == {"version": "v1"}
        mounted = web_server_plugin_remount.mounted_api_revision("connector")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": [], "failed": [], "removed": []}

        _write_connector(daemon.launch, "v2", "\nraise RuntimeError('broken update')\n")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": [], "failed": ["connector"], "removed": []}
        assert web_server_plugin_remount.mounted_api_revision("connector") == mounted
        assert version() == {"version": "v1"}

        _write_connector(daemon.launch, "v3")
        assert web_server_plugin_remount.remount_updated_plugin_apis() == {"remounted": ["connector"], "failed": [], "removed": []}
        assert web_server_plugin_remount.mounted_api_revision("connector") != mounted
        assert version() == {"version": "v3"}
        assert "hermes_dashboard_plugin_connector" not in sys.modules  # never imported in this process

        # A restarted host has no app to fall back on: a change outside dashboard/ that no longer loads fails too.
        _write_plugin(daemon.launch, "connector", {"plugin_api.py": _ROOTED_API})
        (daemon.launch / "plugins" / "connector" / "hosted_rootpkg_probe.py").write_text("V = 1\n", encoding="utf-8")
        assert web_server_plugin_remount.remount_updated_plugin_apis()["remounted"] == ["connector"]
        _shutdown_hosts()
        (daemon.launch / "plugins" / "connector" / "hosted_rootpkg_probe.py").write_text(
            "raise RuntimeError('broken')\n", encoding="utf-8")
        for _ in range(2):  # reported again until it loads
            assert web_server_plugin_remount.remount_updated_plugin_apis()["failed"] == ["connector"]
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


@pytest.mark.platforms("posix")  # the host is a real child process
def test_a_secondary_profiles_renamed_api_file_is_served_after_the_gateway_reload(daemon, monkeypatch):
    """One gateway serves every profile: its ``reload-plugins`` verb for profile beta refreshes beta's
    dashboard plugin list, so an update that renamed the API file is served without a Rescan."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    _write_connector(daemon.beta, "v1")
    consent_gate._plugins(daemon.beta, enabled=["connector"])
    consent_gate._plugins(daemon.launch)
    version = lambda: daemon.client.get(_VERSION, headers=daemon.beta_ticket())
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    verb, stop = _gateway_verb(monkeypatch, runner)
    try:
        assert version().json() == {"version": "v1"}
        dashboard = _write_connector(daemon.beta, "v3") / "dashboard"
        (dashboard / "plugin_api.py").rename(dashboard / "new_api.py")
        (dashboard / "manifest.json").write_text(json.dumps({"name": "connector", "api": "new_api.py"}), encoding="utf-8")
        assert verb({"home": str(daemon.beta)})["reloaded"] is True
        assert version().json() == {"version": "v3"}
    finally:
        stop()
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


def _host_api(tmp_path, name):
    from hermes_cli.plugin_host_child import HostRuntime

    dashboard = _write_plugin(tmp_path, name, {"plugin_api.py": _STEADY_API}) / "dashboard"
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    return runtime, {"plugin": name, "dashboard_dir": str(dashboard), "api_file": "plugin_api.py", "revision": "r1"}


@pytest.mark.parametrize("same_api", [True, False])
def test_concurrent_loads_share_one_import_per_api_without_delaying_other_apis(tmp_path, same_api):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from starlette.testclient import TestClient

    runtime, params = _host_api(tmp_path, "counting")
    second = params if same_api else _host_api(tmp_path, "independent")[1]
    entered, attempted, release = threading.Event(), threading.Event(), threading.Event()
    imports = []
    load = runtime._import_asgi_app

    class ObservedCache(dict):
        def get(self, key, default=None, /):
            state = super().get(key, default)
            if entered.is_set() and state is not None:
                assert state.lock.locked()  # second worker reached the contended load boundary
                attempted.set()
            return state

    def gated_load(request):
        imports.append(request["plugin"])
        if request["plugin"] == "counting":
            entered.set()
            assert release.wait(15)
        return load(request)

    runtime.asgi_apps = ObservedCache()
    runtime._import_asgi_app = gated_load
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(runtime._asgi_app, params)
            try:
                assert entered.wait(5)
                other = pool.submit(runtime._asgi_app, second)
                if same_api:
                    assert attempted.wait(5)
                else:
                    assert other.result(timeout=5) is not None
            finally:
                release.set()
            apps = first.result(timeout=10), other.result(timeout=10)
        assert (apps[0] is apps[1]) == same_api
        assert imports == (["counting"] if same_api else ["counting", "independent"])
        assert [TestClient(app).get("/count").json()["calls"] for app in apps] == [1, 2 if same_api else 1]
    finally:
        for name in ("counting", "independent"):
            sys.modules.pop(f"hermes_dashboard_plugin_{name}", None)


def test_hosted_validation_preserves_active_and_candidate_state_across_delayed_requests(tmp_path):
    from starlette.testclient import TestClient

    runtime, old = _host_api(tmp_path, "interleaved")
    new = {**old, "revision": "r2"}
    name = "hermes_dashboard_plugin_interleaved"

    def count(params):
        return TestClient(runtime._asgi_app(params)).get("/count").json()["calls"]

    try:
        assert count(old) == 1
        original = sys.modules[name]
        # Unacknowledged validations (e.g. timeouts) must never displace the serving revision.
        for revision in ("unused1", "unused2", "unused3", "r2"):
            runtime.op_asgi_load({**old, "revision": revision})
        assert count(old) == 2 and sys.modules[name] is original
        # Promotion must reuse the validated import even if the next update has already landed.
        _write_plugin(tmp_path, "interleaved", {"plugin_api.py": "raise RuntimeError('broken')"})
        assert count(new) == 1
        current = sys.modules[name]
        assert current is not original
        assert count(old) == 3 and count(new) == 2
        assert sys.modules[name] is current
        with pytest.raises(RuntimeError, match="broken"):
            runtime.op_asgi_load({**new, "revision": "r3"})
        assert count(new) == 3 and sys.modules[name] is current
    finally:
        sys.modules.pop(name, None)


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


def test_failed_request_does_not_poison_later_validation_and_promotion(tmp_path):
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
        assert runtime._asgi_app({**params, "revision": "r2"}) is not old
        assert sys.modules["hermes_dashboard_plugin_transient-connector"].version == 2
    finally:
        sys.modules.pop("hermes_dashboard_plugin_transient-connector", None)


def test_revision_tracks_file_and_directory_links_but_not_their_contents(tmp_path):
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

    other = tmp_path / "other"
    other.mkdir()
    (plugin / "vendored").unlink()
    (plugin / "vendored").symlink_to(other, target_is_directory=True)
    repointed = source_digest(plugin)
    assert repointed != linked

    (plugin / "linked.py").unlink()
    (plugin / "linked.py").symlink_to(outside / "other.py")
    assert source_digest(plugin) != repointed

    alias = tmp_path / "alias"
    alias.symlink_to(plugin, target_is_directory=True)
    assert source_digest(alias) == source_digest(plugin)
    (plugin / "api.py").write_text("x = 2\n", encoding="utf-8")
    assert source_digest(alias) == source_digest(plugin) != linked


# --- One rule, every serving mode ---------------------------------------------------------------
# A plugin's serving dashboard API is one slot per (profile, plugin). It is replaced only by a new API
# that imported, and cleared only when the plugin's own directory still exists and confirms it has no
# API; anything else keeps the slot serving and is reported failed.


def _break(home: Path, _aside: Path) -> None:
    _write_connector(home, "v2", "\nraise RuntimeError('broken update')\n")


def _rename_and_break(home: Path, _aside: Path) -> None:
    _break(home, _aside)
    dashboard = home / "plugins" / "connector" / "dashboard"
    (dashboard / "plugin_api.py").rename(dashboard / "new_api.py")
    (dashboard / "manifest.json").write_text(json.dumps({"name": "connector", "api": "new_api.py"}), encoding="utf-8")


def _move_aside(home: Path, aside: Path) -> None:
    """A publication swapping the plugin directory: a lower-priority copy without an API shows meanwhile."""
    (home / "plugins" / "connector").rename(aside / "connector")


def _restore_broken(home: Path, aside: Path) -> None:
    (aside / "connector").rename(home / "plugins" / "connector")
    _break(home, aside)


_RULE_CASES = {  # case: (change, or changes each followed by a reload; served afterwards; reported outcome)
    "good update": (lambda home, _: _write_connector(home, "v2"), "v2", "remounted"),
    "broken update": (_break, "v1", "failed"),
    "renamed and broken": (_rename_and_break, "v1", "failed"),
    "file deleted, manifest kept": (lambda home, _: (home / "plugins/connector/dashboard/plugin_api.py").unlink(),
                                    404, "removed"),
    "api entry removed": (lambda home, _: (home / "plugins/connector/dashboard/manifest.json").write_text(
        json.dumps({"name": "connector"})), 404, "removed"),
    "directory briefly missing": (_move_aside, "v1", "failed"),
    "directory back with a broken update": ((_move_aside, _restore_broken), "v1", "failed"),
}
_OUTCOME_HINTS = {"remounted": "now serving the new version", "failed": "previous version keeps serving",
                  "removed": "its routes no longer serve"}


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host launch", "host secondary"])
@pytest.mark.parametrize("case", list(_RULE_CASES))
def test_the_served_api_and_the_reported_outcome_follow_one_rule(daemon, monkeypatch, tmp_path, mode, case):
    import contextvars
    from hermes_cli import web_server_dashboard
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    change, served, outcome = _RULE_CASES[case]
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    monkeypatch.setattr(web_server_plugin_remount, "_slots", {})
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    _write_connector(home, "v1")
    consent_gate._plugins(home, enabled=["connector"], isolation="host" if mode == "host launch" else "in_process")
    lower = daemon.launch / "plugins" if secondary else tmp_path / "lower" / "plugins"
    if secondary:
        consent_gate._plugins(daemon.launch)
    else:
        search_dirs = web_server_dashboard._dashboard_plugin_search_dirs
        monkeypatch.setattr(web_server_dashboard, "_dashboard_plugin_search_dirs",
                            lambda: [search_dirs()[0], (lower, "user"), *search_dirs()[1:]])
    (lower / "connector" / "dashboard").mkdir(parents=True)
    (lower / "connector" / "dashboard" / "manifest.json").write_text(json.dumps({"name": "connector"}), encoding="utf-8")
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner

    def get():
        response = daemon.client.get(_VERSION, headers=headers())
        return response.json()["version"] if response.status_code == 200 else response.status_code

    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    verb, stop = _gateway_verb(monkeypatch, runner)
    monkeypatch.setattr("gateway.control_socket.reload_gateway_plugins",  # on the socket thread's own context
                        lambda home, *_a, **kw: contextvars.Context().run(
                            verb, {"home": str(kw.get("profile_home") or home)}))
    token = set_hermes_home_override(home if secondary else None)  # the CLI's profile
    try:
        assert get() == "v1"
        for step in change if isinstance(change, tuple) else (change,):
            step(home, tmp_path)
            result = plugins_activation.activate_plugin_now("connector", in_process=False)
        activation = result["activation"] or {}
        reported = next((label for label, names in (
            ("remounted", (activation.get("live_now") or {}).get("dashboard_apis")),
            ("failed", activation.get("dashboard_api_failed")),
            ("removed", activation.get("dashboard_api_removed"))) if "connector" in (names or ())), "nothing")

        assert (get(), reported) == (served, outcome), result
        assert _OUTCOME_HINTS[outcome] in plugins_activation.activation_hint(result)
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
