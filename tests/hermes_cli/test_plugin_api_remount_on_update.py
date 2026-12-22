"""Reloading plugins after an install or update serves what a restart would serve.

A plugin's ``dashboard/plugin_api.py`` is imported once per process: after ``hermes plugins update`` or
``install --force`` its routes kept answering from the old code (or not at all, after a rename) until the
server restarted, because nothing the gateway's ``reload-plugins`` verb ran remounted them.

The verb now drops the changed plugin's API routes and modules in the requested profile (and, for
``plugins.isolation: host`` and secondary profiles, the API its plugin host imported) and mounts it
again through the startup sweep; every other plugin keeps running. The property test compares every
reload with a cold start on the same files.
"""
from __future__ import annotations

import asyncio
import contextvars
import importlib
import json
import re
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import plugins, plugins_activation, web_server, web_server_plugin_remount
from hermes_cli.plugin_host import PluginHost
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon  # the multiplexed daemon stand-in fixture (its plugin host is a recorder)
_REAL_ASGI_REQUEST = PluginHost.asgi_request

ACTIVATE = "/api/dashboard/agent-plugins/activate"
_VERSION = "/api/plugins/connector/push/version"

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
from pathlib import Path
from fastapi import APIRouter

router = APIRouter()


@router.get("/push/version")
async def version():
    return {{"version": "{version}", "file": str(Path(__file__).resolve())}}
{extra}
'''

_NEW_ROUTE = '''

@router.get("/push/devices")
async def devices():
    return {"devices": []}
'''

# ``api: "__init__.py"`` makes the API a package: ``from . import helper`` is its submodule.
_PACKAGE_API = '''
from pathlib import Path
from fastapi import APIRouter
from . import helper

router = APIRouter()


@router.get("/push/version")
async def version():
    return {"version": helper.V, "file": str(Path(helper.__file__).resolve())}
'''

# A sibling imported by plain name through ``sys.path``: it is the API's code too.
_SYSPATH_API = '''
import sys
from pathlib import Path
from fastapi import APIRouter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inside_helper_probe

router = APIRouter()


@router.get("/push/version")
async def version():
    return {"version": inside_helper_probe.V, "file": str(Path(inside_helper_probe.__file__).resolve())}
'''

# A helper imported through a linked ``sys.path`` entry: ``<home>/lib-link`` -> the plugin's ``dashboard/``.
_LINKED_API = '''
import sys
from pathlib import Path
from fastapi import APIRouter

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "lib-link"))
import linked_helper_probe

router = APIRouter()


@router.get("/push/version")
async def version():
    return {"version": linked_helper_probe.V, "file": str(Path(linked_helper_probe.__file__).resolve())}
'''

# A helper imported through a ``sys.path`` entry spelled from ``__file__`` as loaded, popped again.
_POPPED_API = '''
import sys
from pathlib import Path
from fastapi import APIRouter

sys.path.insert(0, str(Path(__file__).parent))
try:
    import popped_helper_probe
finally:
    sys.path.pop(0)

router = APIRouter()


@router.get("/push/version")
async def version():
    return {"version": popped_helper_probe.V, "file": str(Path(popped_helper_probe.__file__).resolve())}
'''

# A plain-named helper both halves import: the API says which agent half marked the copy it holds.
_SHARED_IMPORT = '''
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent{parent}))
import shared_helper_probe
'''
_SHARED_API = _SHARED_IMPORT.format(parent=".parent") + '''
from fastapi import APIRouter

router = APIRouter()


@router.get("/push/version")
async def version():
    return {"version": shared_helper_probe.V, "agent_half": getattr(shared_helper_probe, "AGENT", None)}
'''
_SHARED_AGENTS = {
    "plain": "\nshared_helper_probe.AGENT = shared_helper_probe.V\n\n\ndef register(ctx):\n    pass\n",
    "sdk": "\nfrom hermes_sdk import Plugin\nshared_helper_probe.AGENT = shared_helper_probe.V\nplugin = Plugin()\n",
}

_BROKEN = "\nraise RuntimeError('broken update')\n"

# A handler that looks its sibling up again when it runs, as a lazy import does.
_LAZY_API = _PLUGIN_API + '''

@router.get("/push/loaded")
async def loaded():
    import importlib
    return {"app": APP, "helper": importlib.import_module(push_api.__name__).HELPER}
'''


def _write_plugin(home: Path, name: str, files: dict, api: str | None = "plugin_api.py") -> Path:
    plugin = home / "plugins" / name
    dashboard = plugin / "dashboard"
    dashboard.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\ndescription: t\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    manifest = {"name": name, **({"api": api} if api else {})}
    (dashboard / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for filename, body in files.items():
        (dashboard / filename).write_text(body, encoding="utf-8")
    # As an update's housekeeping does: bytecode is matched by size and whole-second mtime, and these
    # rewrites keep both.
    shutil.rmtree(dashboard / "__pycache__", ignore_errors=True)
    return plugin


def _write_connector(home: Path, version: str, extra: str = "", api_file: str = "plugin_api.py") -> Path:
    plugin = _write_plugin(home, "connector", {
        api_file: _PLUGIN_API, "push_api.py": _PUSH_API.format(version=version, extra=extra)}, api=api_file)
    if api_file != "plugin_api.py":
        (plugin / "dashboard" / "plugin_api.py").unlink(missing_ok=True)
    return plugin


def _write_package(home: Path, version: str) -> Path:
    return _write_plugin(home, "connector", {"__init__.py": _PACKAGE_API, "helper.py": f"V = '{version}'\n"},
                         api="__init__.py")


def _write_syspath(home: Path, version: str, directory: str = "connector") -> Path:
    return _write_plugin(home, directory, {"plugin_api.py": _SYSPATH_API,
                                           "inside_helper_probe.py": f"V = '{version}'\n"})


def _write_linked(home: Path, version: str) -> Path:
    plugin = _write_plugin(home, "connector", {"plugin_api.py": _LINKED_API,
                                               "linked_helper_probe.py": f"V = '{version}'\n"})
    if not (home / "lib-link").is_symlink():
        (home / "lib-link").symlink_to(plugin / "dashboard", target_is_directory=True)
    return plugin


def _write_popped(home: Path, version: str) -> Path:
    """The profile's ``plugins/`` a link to a directory elsewhere, its API importing a helper through a
    popped ``sys.path`` entry: the helper is known only by the linked spelling it was imported by."""
    plugins_dir = home / "plugins"
    if not plugins_dir.is_symlink():
        if plugins_dir.is_dir():
            plugins_dir.rename(home / "external-plugins")
        (home / "external-plugins").mkdir(exist_ok=True)
        plugins_dir.symlink_to(home / "external-plugins", target_is_directory=True)
    return _write_plugin(home, "connector", {"plugin_api.py": _POPPED_API,
                                             "popped_helper_probe.py": f"V = '{version}'\n"})


def _write_shared(home: Path, version: str, agent: str = "plain") -> Path:
    plugin = _write_plugin(home, "connector", {"plugin_api.py": _SHARED_API})
    (plugin / "__init__.py").write_text(_SHARED_IMPORT.format(parent="") + _SHARED_AGENTS[agent], encoding="utf-8")
    (plugin / "shared_helper_probe.py").write_text(f"V = '{version}'\n", encoding="utf-8")
    shutil.rmtree(plugin / "__pycache__", ignore_errors=True)
    return plugin


def _write_moving(home: Path, version: str, directory: str = "connector") -> None:
    """``plugin.yaml`` name ``stable``, dashboard name ``moving``, a sibling imported through ``sys.path``."""
    plugin = _write_syspath(home, version, directory)
    (plugin / "plugin.yaml").write_text("name: stable\nversion: '1.0'\ndescription: t\n", encoding="utf-8")
    (plugin / "dashboard" / "manifest.json").write_text(json.dumps({"name": "moving", "api": "plugin_api.py"}))


def _renamed_directory(home: Path, _aside: Path) -> None:
    """The plugin's directory renamed and its code changed: the sibling the old directory loaded is
    not the new code. The CLI then names it by its new directory."""
    (home / "plugins" / "connector").rename(home / "plugins" / "renamed")
    _write_moving(home, "v222", "renamed")
    consent_gate._plugins(home, enabled=["connector", "renamed"], isolation=_ISOLATION[0])


def _write_lazy(home: Path, version: str, ending: str = "") -> None:
    _write_plugin(home, "connector", {
        "push_api.py": _PUSH_API.format(version=version, extra=f"HELPER = '{version}'\n"),
        "plugin_api.py": f"{_LAZY_API}\nAPP = '{version}'\n{ending}"})


def _enable(*names: str, disabled: tuple = ()) -> None:
    from hermes_cli.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {}).update(enabled=list(names), disabled=list(disabled))
    save_config(cfg)


def _shutdown_hosts() -> None:
    for manager in list(plugins._plugin_managers_by_home.values()):
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


def _gateway_verb(monkeypatch, runner=None):
    """Route the CLI's ``reload-plugins`` call to the gateway's real verb on a private loop, run on a
    context of its own as the socket thread's is; returns a stop function."""
    from gateway.run_plugin_rewire import reload_plugins_verb
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    verb = reload_plugins_verb(runner or SimpleNamespace(adapters={}), loop)

    def call(home, *_args, profile_home=None, timeout=None, **params):
        return contextvars.Context().run(verb, {"home": str(profile_home or home), **params})

    monkeypatch.setattr("gateway.control_socket.reload_gateway_plugins", call)
    monkeypatch.setattr(plugins_activation, "notify_serve_backend", lambda *_a, **_kw: None)

    def stop():
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()
    return stop


# --- Reload == cold start --------------------------------------------------------------------------
# Each case: (what the profile has before, the change). Every profile also sees a lower-priority copy of
# ``connector`` (version "lower"): the Hermes root's for a secondary profile, an extra user directory for
# the launch profile.

def _rename(home: Path, extra: str = "") -> None:
    _write_connector(home, "v2", extra, api_file="new_api.py")


def _move_aside(home: Path, aside: Path) -> None:
    """A publication swapping the plugin directory: the lower-priority copy shows meanwhile."""
    (home / "plugins" / "connector").rename(aside / "connector")


_LOWER: list = [None]  # the lower-priority plugins dir of the running case
# Cases the CLI names another plugin in, and the route their API serves.
_NAMED = {"plugin directory renamed": ("renamed", "/api/plugins/moving/push/version")}
_ISOLATION: list = ["in_process"]
_CASES = {
    "good update": (_write_connector, lambda home, _: _write_connector(home, "v2", _NEW_ROUTE)),
    "broken update": (_write_connector, lambda home, _: _write_connector(home, "v2", _BROKEN)),
    "update raising SystemExit": (_write_connector, lambda home, _: _write_connector(
        home, "v2", "\nraise SystemExit(1)\n")),
    "renamed api file": (_write_connector, lambda home, _: _rename(home)),
    "renamed and broken": (_write_connector, lambda home, _: _rename(home, _BROKEN)),
    "file deleted, manifest kept": (_write_connector, lambda home, _: (
        home / "plugins/connector/dashboard/plugin_api.py").unlink()),
    "api entry removed": (_write_connector, lambda home, _: (
        home / "plugins/connector/dashboard/manifest.json").write_text(json.dumps({"name": "connector"}))),
    "dashboard/ removed": (_write_connector, lambda home, _: shutil.rmtree(home / "plugins/connector/dashboard")),
    "package-style api": (_write_package, lambda home, _: _write_package(home, "v2")),
    "sibling module inside dashboard/": (_write_syspath, lambda home, _: _write_syspath(home, "v2")),
    "helper through a linked sys.path entry": (_write_linked, lambda home, _: _write_linked(home, "v222")),
    "linked plugins root, helper through a popped sys.path entry": (
        _write_popped, lambda home, _: _write_popped(home, "v222")),
    "plugin directory renamed": (_write_moving, _renamed_directory),
    "dir briefly missing, lower copy shows": (_write_connector, _move_aside),
    "identical sources over the lower copy": (None, lambda home, _: shutil.copytree(
        _LOWER[0] / "connector", home / "plugins" / "connector")),
    "disabled": (_write_connector, lambda home, _: consent_gate._plugins(
        home, disabled=["connector"], isolation=_ISOLATION[0])),
    "helper shared with the agent half": (_write_shared, lambda home, _: _write_shared(home, "v222")),
    "helper shared with the agent half, API not requested before": (
        _write_shared, lambda home, _: _write_shared(home, "v222")),
    "helper shared with an unchanged SDK agent half": (
        lambda home, version: _write_shared(home, version, "sdk"), lambda _home, _: None),
}
_UNREQUESTED = {"helper shared with the agent half, API not requested before"}


def _cold_start(pristine_routes: list, roots: tuple) -> None:
    """Everything this process holds about plugin APIs, back to what a freshly started one has: the
    app's routes, the discovery caches, the plugin hosts, and the modules loaded from plugin code."""
    from hermes_cli import web_server_plugin_profiles as profiles
    _shutdown_hosts()
    plugins._reset_plugin_managers_for_tests()
    web_server.app.router.routes[:] = pristine_routes
    web_server.app.openapi_schema = None
    web_server._dashboard_plugins_cache = None
    for cache in (profiles._profile_plugins, profiles._profile_rescans, profiles._unknown_plugins):
        cache.clear()
    importlib.reload(web_server_plugin_remount)
    for name, module in list(sys.modules.items()):
        file = vars(module).get("__file__") if hasattr(module, "__dict__") else None
        if file and any(Path(file).resolve().is_relative_to(root) for root in roots):
            del sys.modules[name]


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host launch", "host secondary"])
@pytest.mark.parametrize("case", list(_CASES))
def test_a_reload_serves_what_a_cold_start_serves(daemon, monkeypatch, tmp_path, mode, case):
    from hermes_cli import web_server_dashboard
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    before, change = _CASES[case]
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    isolation = "host" if mode == "host launch" else "in_process"
    _ISOLATION[0] = isolation
    if secondary:
        lower = daemon.launch / "plugins"
        consent_gate._plugins(daemon.launch)
    else:
        lower = tmp_path / "lower" / "plugins"
        search_dirs = web_server_dashboard._dashboard_plugin_search_dirs
        monkeypatch.setattr(web_server_dashboard, "_dashboard_plugin_search_dirs",
                            lambda: [search_dirs()[0], (lower, "user"), *search_dirs()[1:]])
    _LOWER[0] = lower
    _write_connector(lower.parent, "lower")
    if before is not None:
        before(home, "v1")
    consent_gate._plugins(home, enabled=["connector"], isolation=isolation)
    (aside := tmp_path / "aside").mkdir()
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner
    path, roots = list(sys.path), (daemon.launch.resolve(), tmp_path.resolve())

    name, version_route = _NAMED.get(case, ("connector", _VERSION))

    def get() -> tuple:
        try:
            response = daemon.client.get(version_route, headers=headers())
        except Exception as exc:  # a hosted failure propagates out of the app
            return "raised", type(exc).__name__, str(exc)
        return response.status_code, response.content

    pristine = list(web_server.app.router.routes)
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop = _gateway_verb(monkeypatch, runner)
    token = set_hermes_home_override(home if secondary else None)  # the CLI's profile
    try:
        plugins.discover_plugins(force=True)  # as at startup: the agent halves, then the APIs
        assert case in _UNREQUESTED or get()[0] == 200
        change(home, aside)
        # What the CLI runs: update and install name the directory they changed.
        plugins_activation.activate_plugin_now(name, in_process=False, plugin_dir=home / "plugins" / name)
        reloaded = get()
        _cold_start(pristine, roots)
        plugins.discover_plugins(force=True)
        assert reloaded == get()
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
        sys.path[:] = path
        for name in [n for n in sys.modules if n.startswith(("inside_helper_probe", "linked_helper_probe", "popped_helper_probe",
                                                             "shared_helper_probe"))]:
            sys.modules.pop(name, None)


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host launch", "host secondary"])
@pytest.mark.parametrize("other", ["steady", "connector.extra"])
def test_a_reload_leaves_every_other_plugin_running(daemon, monkeypatch, mode, other):
    """Updating one plugin reloads only its API: another plugin's in-memory state (a counter) and its
    modules live on, also when its dashboard name extends the updated one's (``connector.extra``: its
    module ``hermes_dashboard_plugin_connector.extra`` is its own). Naming collisions:
    ``test_plugin_api_reload_identity``."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    isolation = "host" if mode == "host launch" else "in_process"
    if secondary:
        consent_gate._plugins(daemon.launch)
    _write_connector(home, "v1")
    steady = _write_plugin(home, "steady", {"plugin_api.py": _STEADY_API})
    (steady / "dashboard" / "manifest.json").write_text(json.dumps({"name": other, "api": "plugin_api.py"}))
    consent_gate._plugins(home, enabled=["connector", "steady"], isolation=isolation)
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop = _gateway_verb(monkeypatch, runner)
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(home if secondary else None)
    try:
        assert daemon.client.get(f"/api/plugins/{other}/count", headers=headers()).json() == {"calls": 1}
        module = sys.modules.get(f"hermes_dashboard_plugin_{other}")  # in-process only; a host holds its own
        _write_connector(home, "v2", _NEW_ROUTE)
        result = plugins_activation.activate_plugin_now("connector", in_process=False)
        assert daemon.client.get(_VERSION, headers=headers()).json()["version"] == "v2"
        assert result["activation"]["live_now"]["dashboard_apis"] == ["connector"], result
        assert daemon.client.get(f"/api/plugins/{other}/count", headers=headers()).json() == {"calls": 2}
        assert sys.modules.get(f"hermes_dashboard_plugin_{other}") is module
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()


# A plugin whose state lives in a sibling module it looks up on every request.
_OCCUPANT_API = '''
import sys
from pathlib import Path
from fastapi import APIRouter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import occupant_state_probe

router = APIRouter()


@router.get("/count")
async def count():
    import occupant_state_probe
    occupant_state_probe.calls.append(1)
    return {"calls": len(occupant_state_probe.calls)}
'''


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host launch", "host secondary"])
@pytest.mark.parametrize("old_directory", ["gone", "another plugin's"])
def test_a_renamed_plugin_leaves_only_what_it_mounted(daemon, monkeypatch, mode, old_directory):
    """An update renames ``connector`` (directory and dashboard URL): its old URL answers 404, its new one
    the new code, helper included. A plugin since installed in the old directory is another plugin: it
    serves its own API and keeps its state."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    secondary, occupied = mode == "host secondary", old_directory != "gone"
    home = daemon.beta if secondary else daemon.launch
    isolation = "host" if mode == "host launch" else "in_process"
    if secondary:
        consent_gate._plugins(daemon.launch)
    old, renamed = _write_syspath(home, "v1"), home / "plugins" / "renamed"
    consent_gate._plugins(home, enabled=["connector", "renamed"], isolation=isolation)
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner
    get = lambda route: daemon.client.get(f"/api/plugins/{route}", headers=headers())
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop, path = _gateway_verb(monkeypatch, runner), list(sys.path)
    token = set_hermes_home_override(home if secondary else None)
    try:
        assert get("connector/push/version").json()["version"] == "v1"
        old.rename(renamed)
        _write_moving(home, "v222", "renamed")
        if occupied:
            _write_plugin(home, "connector", {"plugin_api.py": _OCCUPANT_API, "occupant_state_probe.py": "calls = []\n"})
            (old / "dashboard" / "manifest.json").write_text(json.dumps({"name": "occupant", "api": "plugin_api.py"}))
            web_server._get_dashboard_plugins(force_rescan=True)  # as opening the Plugins page does
            first = get("occupant/count")
            assert (first.status_code, first.text) == (200, '{"calls":1}')
        module = sys.modules.get("occupant_state_probe")  # in-process only; a host holds its own
        plugins_activation.activate_plugin_now("renamed", in_process=False, plugin_dir=renamed, replaced_dir=old)
        assert get("connector/push/version").status_code == 404
        moved = get("moving/push/version").json()
        assert moved == {"version": "v222", "file": str((renamed / "dashboard/inside_helper_probe.py").resolve())}
        if occupied:
            assert get("occupant/count").json() == {"calls": 2}
            assert sys.modules.get("occupant_state_probe") is module
        assert "hermes_dashboard_plugin_connector" not in sys.modules
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
        sys.path[:] = path
        for name in ("inside_helper_probe", "occupant_state_probe"):
            sys.modules.pop(name, None)


# How an edit fails to import, after it imported its changed helper: (the end of its file, what the next
# request answers: the loaded version, or the failure of a request whose import was interrupted).
_FAILED_EDITS = {
    "raises": (_BROKEN, 200),
    "raises SystemExit": ("\nraise SystemExit(1)\n", 200),
    "raises KeyboardInterrupt": ("\nraise KeyboardInterrupt\n", 502),
}


@pytest.mark.platforms("posix")  # the host is a real child process
@pytest.mark.parametrize("failure", list(_FAILED_EDITS))
def test_a_secondary_profiles_failed_edit_keeps_the_loaded_app_and_its_helpers(daemon, monkeypatch, failure):
    """The request after an edit that does not import is served by the loaded app, whose own helper is
    the one a lazy import finds; the failed edit's helper never is."""
    from hermes_cli import plugins_revision
    ending, answered = _FAILED_EDITS[failure]
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    _write_lazy(daemon.beta, "v1")
    consent_gate._plugins(daemon.beta, enabled=["connector"])
    consent_gate._plugins(daemon.launch)
    loaded = lambda: daemon.client.get("/api/plugins/connector/push/loaded", headers=daemon.beta_ticket())
    try:
        assert loaded().json() == {"app": "v1", "helper": "v1"}
        served = plugins_revision.source_digest(daemon.beta / "plugins/connector/dashboard")
        _write_lazy(daemon.beta, "v2", ending)
        response = loaded()
        assert response.status_code == answered, response.text
        # A request sent for the loaded version (before the edit): no import, so it shows what the failure left.
        monkeypatch.setattr(plugins_revision, "source_digest", lambda _dir: served)
        assert loaded().json() == {"app": "v1", "helper": "v1"}
    finally:
        _shutdown_hosts()


@pytest.mark.platforms("posix")  # the host is a real child process
def test_a_secondary_profiles_edited_copy_is_served_by_its_next_request(daemon, monkeypatch):
    """A secondary profile's own copy is forwarded to that profile's plugin host and never mounted
    here: the forwarder sends the copy's revision with each request, so an edit on disk is served by
    the next request with no reload, and a broken one leaves the loaded version serving."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    _write_connector(daemon.beta, "v1")
    consent_gate._plugins(daemon.beta, enabled=["connector"])
    consent_gate._plugins(daemon.launch)
    version = lambda: daemon.client.get(_VERSION, headers=daemon.beta_ticket())
    try:
        assert version().json()["version"] == "v1"
        _write_connector(daemon.beta, "v2", _NEW_ROUTE)
        assert version().json()["version"] == "v2"
        devices = daemon.client.get("/api/plugins/connector/push/devices", headers=daemon.beta_ticket())
        assert devices.json() == {"devices": []}
        _write_connector(daemon.beta, "v3", _BROKEN)
        assert version().json()["version"] == "v2"
        assert "hermes_dashboard_plugin_connector" not in sys.modules
    finally:
        _shutdown_hosts()


# A router with a lifespan: its startup runs only in an app that starts after it was mounted.
_LIFESPAN_API = '''
from contextlib import asynccontextmanager
from fastapi import APIRouter


@asynccontextmanager
async def lifespan(app):
    yield


router = APIRouter(lifespan=lifespan)


@router.get("/push/version")
async def version():
    return {"version": "v2"}
'''

# Composed routers: ``include_router`` merges their lifespans into one, also two default ones.
_COMPOSED_API = '''
from contextlib import asynccontextmanager
from fastapi import APIRouter


@asynccontextmanager
async def lifespan(app):
    yield


inner = APIRouter({inner})


@inner.get("/push/version")
async def version():
    return {{"version": "v2"}}


router = APIRouter()
router.include_router(inner)
'''

_HINTS = {  # case: (plugin the CLI names, its first version, the change, what the CLI says: a pattern)
    "good update": ("connector", _write_connector, _CASES["good update"][1], "dashboard API reloaded: connector"),
    "broken update": ("connector", _write_connector, _CASES["broken update"][1],
                      r"The dashboard API of connector failed to load: (RuntimeError: )?broken update"),
    "file deleted, manifest kept": ("connector", _write_connector, _CASES["file deleted, manifest kept"][1],
                                    r"The dashboard API of connector failed to load: .*plugin_api\.py"),
    "api entry removed": ("connector", _write_connector, _CASES["api entry removed"][1],
                          "dashboard API no longer served: connector"),
    "update adds a lifespan": ("connector", _write_connector, lambda home, _: _write_plugin(
        home, "connector", {"plugin_api.py": _LIFESPAN_API}),
        "dashboard API reloaded, but it runs startup code: restart Hermes to finish"),
    "update composes plain routers": ("connector", _write_connector, lambda home, _: _write_plugin(
        home, "connector", {"plugin_api.py": _COMPOSED_API.format(inner="")}),
        "dashboard API reloaded: connector"),
    "update includes a router with a lifespan": ("connector", _write_connector, lambda home, _: _write_plugin(
        home, "connector", {"plugin_api.py": _COMPOSED_API.format(inner="lifespan=lifespan")}),
        "dashboard API reloaded, but it runs startup code: restart Hermes to finish"),
}
_RESTARTS = {"update adds a lifespan", "update includes a router with a lifespan"}

# A router with a startup handler: only an app that starts after it was mounted runs it.
_ON_STARTUP_API = '''
from fastapi import APIRouter

router = APIRouter(on_startup=[lambda: None])


@router.get("/push/version")
async def version():
    return {"version": "v2"}
'''


def _renaming_catalog_update(home: Path, monkeypatch, isolation: str) -> dict:
    """``hermes plugins update qa_link`` of a catalog install whose new pin renames the plugin to
    ``qa_new`` (directory and ``plugin.yaml`` name; the dashboard URL stays ``qa_link``) and adds a
    startup handler. Only the re-pin is played (by the rename); the command and the reload are real.
    Returns what :func:`plugins_activation.activate_plugin_now` answered the command."""
    from hermes_cli import plugins_cmd_catalog as catalog
    from hermes_cli import plugins_cmd_update

    def repin(target, _sidecar, **_kw):
        target.rename(target.parent / "qa_new")
        plugin = _write_plugin(home, "qa_new", {"plugin_api.py": _ON_STARTUP_API})
        (plugin / "dashboard" / "manifest.json").write_text(json.dumps({"name": "qa_link", "api": "plugin_api.py"}))
        consent_gate._plugins(home, enabled=["qa_new"], isolation=isolation)  # the rename carries the enable
        return catalog.RepinResult("a" * 40, True, "qa_new", [])

    results: list = []
    real = plugins_activation.activate_plugin_now
    monkeypatch.setattr(plugins_activation, "activate_plugin_now",
                        lambda *a, **kw: results.append(real(*a, **kw)) or results[-1])
    monkeypatch.setattr("hermes_cli.plugin_catalog.fetch_live_catalog", lambda *_a, **_kw: None)
    monkeypatch.setattr(catalog, "catalog_install_record", lambda _target, **_kw: {"source": "catalog"})
    monkeypatch.setattr(catalog, "repin_catalog_plugin", repin)
    plugins_cmd_update.cmd_update("qa_link", interactive=False)
    assert len(results) == 1, results
    return results[0]


_HINTS["catalog update renames the plugin"] = (
    "qa_link", lambda home, version: _write_plugin(home, "qa_link", {
        "plugin_api.py": _PUSH_API.format(version=version, extra="")}),
    _renaming_catalog_update, "dashboard API reloaded, but it runs startup code: restart Hermes to finish")
_RESTARTS.add("catalog update renames the plugin")
_COMMANDS = {"catalog update renames the plugin"}  # the change is the CLI command itself


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["in_process", "host launch", "host secondary"])
@pytest.mark.parametrize("case", list(_HINTS))
def test_the_cli_says_what_the_reload_did_to_the_dashboard_api(daemon, monkeypatch, mode, case):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    name, before, change, hint = _HINTS[case]
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    if secondary:
        consent_gate._plugins(daemon.launch)
    before(home, "v1")
    isolation = "host" if mode == "host launch" else "in_process"
    consent_gate._plugins(home, enabled=[name], isolation=isolation)
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop = _gateway_verb(monkeypatch, runner)
    token = set_hermes_home_override(home if secondary else None)
    try:
        assert daemon.client.get(f"/api/plugins/{name}/push/version", headers=headers()).status_code == 200
        if case in _COMMANDS:
            result = change(home, monkeypatch, isolation)
        else:
            change(home, home)  # these changes move nothing aside
            result = plugins_activation.activate_plugin_now(name, in_process=False)
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
    assert re.search(hint, plugins_activation.activation_hint(result)), result
    assert result["restart_required"] is (case in _RESTARTS), result


@pytest.mark.platforms("posix")  # the plugin host is a real child process
@pytest.mark.parametrize("mode", ["host launch", "host secondary"])
def test_a_plugin_host_that_cannot_forget_the_old_api_is_reported(daemon, monkeypatch, mode):
    """The old API still serves, so the CLI says why and asks for a restart."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    if secondary:
        consent_gate._plugins(daemon.launch)
    _write_connector(home, "v1")
    consent_gate._plugins(home, enabled=["connector"], isolation="in_process" if secondary else "host")

    def refuse(*_a, **_kw):
        raise TimeoutError("the plugin host did not answer")

    monkeypatch.setattr(PluginHost, "asgi_reset", refuse)
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop = _gateway_verb(monkeypatch, runner)
    token = set_hermes_home_override(home if secondary else None)
    try:
        assert daemon.client.get(_VERSION, headers=daemon.beta_ticket() if secondary else daemon.owner).status_code == 200
        _write_connector(home, "v2")
        result = plugins_activation.activate_plugin_now("connector", in_process=False)
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
    hint = plugins_activation.activation_hint(result)
    assert "could not be reloaded: the plugin host did not answer" in hint and "restart Hermes" in hint, result
    assert result["restart_required"] is True, result


# --- Every update surface reaches the reload --------------------------------------------------------

_STEADY_API = '''
from fastapi import APIRouter

router = APIRouter()
calls = []


@router.get("/count")
async def count():
    calls.append(1)
    return {"calls": len(calls)}
'''


@pytest.fixture
def backend(tmp_path, monkeypatch, request):
    """The real dashboard app on a disposable home with two enabled user plugins, both mounted. A test's
    parameter for it names what is a link: the ``home`` or its ``plugins`` directory."""
    from starlette.testclient import TestClient

    home, linked = tmp_path / "hermes-home", getattr(request, "param", "nothing")
    if linked == "home":
        (tmp_path / "store").mkdir()
        home.symlink_to(tmp_path / "store", target_is_directory=True)
    else:
        home.mkdir()
    if linked == "plugins":
        (home / "store" / "plugins").mkdir(parents=True)
        (home / "plugins").symlink_to(home / "store" / "plugins", target_is_directory=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    plugins._reset_plugin_managers_for_tests()
    original_routes = list(web_server.app.router.routes)
    web_server._dashboard_plugins_cache = None
    _write_connector(home, "v1")
    _write_plugin(home, "steady", {"plugin_api.py": _STEADY_API})
    _enable("connector", "steady")
    client = TestClient(web_server.app)
    client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    assert client.get("/api/plugins/connector/push/version").json()["version"] == "v1"
    assert client.get("/api/plugins/steady/count").json() == {"calls": 1}
    try:
        yield client, home
    finally:
        client.close()
        web_server.app.router.routes[:] = original_routes
        web_server._dashboard_plugins_cache = None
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
    monkeypatch.setattr(plugins_activation, "reload_running_gateway", lambda *_a: {
        "reloaded": True, "activations": [], "platforms_restarted": ["push"]})
    old_sibling = sys.modules["hermes_dashboard_plugin_connector_push"]
    assert client.get("/api/plugins/connector/push/devices").status_code == 404

    result = update(client, home, monkeypatch)

    # The sibling module's new code answers, and the route the update added exists.
    assert client.get("/api/plugins/connector/push/version").json()["version"] == "v2"
    assert client.get("/api/plugins/connector/push/devices").json() == {"devices": []}
    assert sys.modules["hermes_dashboard_plugin_connector_push"] is not old_sibling
    assert result["activation"]["live_now"]["dashboard_apis"] == ["connector"], result
    # Only the updated plugin's API was loaded again: the other one keeps its state.
    assert client.get("/api/plugins/steady/count").json() == {"calls": 2}
    # One generation of the routes, still ahead of the SPA catch-all.
    paths = [getattr(r, "path", "") for r in web_server.app.router.routes]
    assert paths.count("/api/plugins/connector/push/version") == 1
    if update is not _update_through_the_cli:
        # Hooks reloaded, the adapter rebuilt, the routes remounted: nothing is left for a restart.
        assert result["restart_required"] is False and result["gateway_reloaded"] is True, result
        assert result["platforms_restarted"] == ["push"], result


@pytest.mark.parametrize("gateway", ["this process", "another process"])
def test_each_process_reloads_the_api_once(backend, monkeypatch, gateway):
    """A Desktop update reloads the API here, then asks the gateway: one that is this process leaves it
    alone, so an API that cannot be imported twice serves and keeps its restart notice."""
    client, home = backend
    stop = _gateway_verb(monkeypatch)
    if gateway != "this process":
        from gateway import control_socket
        verb = control_socket.reload_gateway_plugins
        monkeypatch.setattr(control_socket, "reload_gateway_plugins", lambda *a, **kw: verb(
            *a, **{k: v for k, v in kw.items() if k != "reloaded_in"}, reloaded_in="another process"))
    log = home / "imports"
    api = _LIFESPAN_API + f"\nwith open({str(log)!r}, 'a') as log:\n    log.write('x')\n"
    from hermes_cli import plugins_cmd_update
    monkeypatch.setattr(plugins_cmd_update, "_pull_plugin_update", lambda *_a, **_kw: (
        _write_plugin(home, "connector", {"plugin_api.py": api}), "Updated")[1])
    try:
        result = client.post("/api/dashboard/agent-plugins/connector/update", json={}).json()
    finally:
        stop()
    assert log.read_text() == ("x" if gateway == "this process" else "xx")
    assert client.get("/api/plugins/connector/push/version").json() == {"version": "v2"}
    assert result["gateway_reloaded"] and result["restart_required"], result
    assert result["activation"]["dashboard_api_restart"] == ["connector"], result


@pytest.mark.parametrize("update, hint, version", [
    (_NEW_ROUTE, "dashboard API reloaded: connector", "v2"),
    (_BROKEN, "The dashboard API of connector failed to load: RuntimeError: broken update", None)])
def test_a_separate_backend_reports_a_dashboard_only_plugins_reload(backend, monkeypatch, update, hint, version):
    """``hermes serve`` beside a gateway that hosts no dashboard; the plugin has no agent half to activate."""
    client, home = backend
    for file in ("plugin.yaml", "__init__.py"):
        (home / "plugins/connector" / file).unlink()
    dashboard = _write_connector(home.parent / "new", "v2", update) / "dashboard"
    shutil.copytree(dashboard, home / "plugins/connector/dashboard", dirs_exist_ok=True)
    monkeypatch.setattr(plugins_activation, "notify_serve_backend", lambda name, home, **dirs: client.post(
        ACTIVATE, json={"name": name, "home": str(home), **{k: v for k, v in dirs.items() if v}}).json())
    monkeypatch.setattr(plugins_activation, "reload_running_gateway", lambda *_a: {
        "reloaded": True, "activations": [], "dashboard_apis": {}})
    result = plugins_activation.activate_plugin_now("connector", in_process=False,
                                                    plugin_dir=home / "plugins" / "connector")
    assert hint in plugins_activation.activation_hint(result), result
    assert client.get("/api/plugins/connector/push/version").json().get("version") == version


def test_no_gateway_answering_still_asks_for_a_restart(backend, monkeypatch):
    client, home = backend
    monkeypatch.setattr(plugins_activation, "reload_running_gateway", lambda *_a: None)
    result = _update_through_the_dashboard(client, home, monkeypatch)
    assert client.get("/api/plugins/connector/push/version").json()["version"] == "v2"
    assert result["restart_required"] is True and "platforms_restarted" not in result, result


def test_an_updated_plugin_that_is_now_disabled_is_not_imported_again(backend):
    client, home = backend
    module = sys.modules["hermes_dashboard_plugin_connector"]
    _write_connector(home, "v2", "\nraise SystemExit('imported a disabled plugin')\n")
    _enable("steady", disabled=("connector",))

    response = client.post(ACTIVATE, json={"name": "steady", "home": str(home)})

    assert response.json()["ok"] is True
    assert "dashboard_api_failed" not in response.json()["activation"]
    assert sys.modules["hermes_dashboard_plugin_connector"] is module  # another plugin's change
    assert client.get("/api/plugins/connector/push/version").status_code == 404  # the runtime gate


@pytest.mark.platforms("posix")  # symlinks
@pytest.mark.parametrize("backend", ["nothing", "plugins", "home"], indirect=True)
def test_install_force_without_enable_of_an_active_plugin_serves_the_new_api(backend, monkeypatch):
    """``hermes plugins install <src> --force`` with no ``--enable``, through the real CLI dispatcher: the
    replaced plugin was live, so its new dashboard API is, also when ``plugins/`` or the Hermes home is a
    link. Only the clone and publication are played."""
    from hermes_cli import plugins_cmd, plugins_cmd_install
    from hermes_cli._parser import build_top_level_parser
    from hermes_cli.subcommands.plugins import build_plugins_parser

    client, home = backend

    def place(identifier, **_kwargs):  # the published tree of the source's newest commit
        plugin = _write_connector(home, "v2")
        return plugin.resolve(), {"name": "connector"}, "connector"  # as ``_sanitize_plugin_name`` returns it

    monkeypatch.setattr(plugins_cmd, "_install_plugin_core", place)
    monkeypatch.setattr(plugins_cmd_install, "recorded_install", lambda install, **_kwargs: install())
    parser, subparsers, _chat = build_top_level_parser()
    build_plugins_parser(subparsers, cmd_plugins=plugins_cmd.plugins_command)
    args = parser.parse_args(["plugins", "install", f"file://{home}/src#connector", "--force", "--yes-deps"])
    stop = _gateway_verb(monkeypatch)
    try:
        args.func(args)
    finally:
        stop()

    assert client.get("/api/plugins/connector/push/version").json()["version"] == "v2"


# --- The plugin host imports each API once until it is told to forget it ---------------------------

def _host_api(tmp_path, name):
    from hermes_cli.plugin_host_child import HostRuntime

    dashboard = _write_plugin(tmp_path, name, {"plugin_api.py": _STEADY_API}) / "dashboard"
    runtime = HostRuntime.__new__(HostRuntime)
    runtime.asgi_apps = {}
    return runtime, {"plugin": name, "dashboard_dir": str(dashboard), "api_file": "plugin_api.py"}


@pytest.mark.parametrize("same_api", [True, False])
def test_concurrent_loads_share_one_import_per_api_without_delaying_other_apis(tmp_path, same_api):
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


_VERSION_API = '''
from fastapi import APIRouter

router = APIRouter()


@router.get("/version")
async def version():
    return {{"version": "{version}"}}
'''


def test_a_reset_during_a_first_import_forgets_what_that_import_read(tmp_path):
    """A reload (reset, then load) landing while a first request still imports the old file: the
    reset waits for that import and forgets it, so the load and the next request serve the new file."""
    from starlette.testclient import TestClient

    runtime, params = _host_api(tmp_path, "racing")
    api = Path(params["dashboard_dir"]) / "plugin_api.py"
    api.write_text(_VERSION_API.format(version="v1"), encoding="utf-8")
    read, release = threading.Event(), threading.Event()
    load = runtime._import_asgi_app

    def import_then_wait(request):
        app = load(request)  # v1 is read and executed
        if not read.is_set():
            read.set()
            assert release.wait(15)
        return app

    runtime._import_asgi_app = import_then_wait
    try:
        first = threading.Thread(target=runtime._asgi_app, args=(params,), daemon=True)
        first.start()
        assert read.wait(10)
        api.write_text(_VERSION_API.format(version="second"), encoding="utf-8")  # another size: no stale bytecode
        plugin_dirs = [web_server_plugin_remount.plugin_dir_identity(Path(params["dashboard_dir"]).parent)]
        reset = threading.Thread(target=runtime.op_asgi_reset, args=({"plugin_dirs": plugin_dirs},), daemon=True)
        reset.start()
        reset.join(timeout=2)  # it waits for the import (a reset that does not finishes here)
        release.set()
        first.join(timeout=10)
        reset.join(timeout=10)
        assert not reset.is_alive()
        runtime.op_asgi_load(params)
        assert TestClient(runtime._asgi_app(params)).get("/version").json() == {"version": "second"}
    finally:
        release.set()
        sys.modules.pop("hermes_dashboard_plugin_racing", None)


def test_a_request_for_another_plugin_finds_its_routes_while_one_reloads(backend):
    """A request for ``steady`` still matching routes when ``connector`` reloads: it finishes on the
    route table it started on, so it is answered, never a 404."""
    client, home = backend
    routes = web_server.app.router.routes
    paused, resume = threading.Event(), threading.Event()
    route = next(r for r in routes if getattr(r, "path", "").startswith("/api/plugins/connector/"))
    matches = route.matches

    def pausing_matches(scope):
        if scope.get("path", "").startswith("/api/plugins/steady/") and not paused.is_set():
            paused.set()
            assert resume.wait(15)
        return matches(scope)

    route.matches = pausing_matches
    answer: list = []
    request = threading.Thread(target=lambda: answer.append(client.get("/api/plugins/steady/count")), daemon=True)
    try:
        request.start()
        assert paused.wait(10)
        outcome = web_server_plugin_remount.reload_plugin_apis([home / "plugins" / "connector"])
        assert outcome["connector"]["status"] == "reloaded", outcome
    finally:
        resume.set()
        request.join(timeout=10)
    assert answer and answer[0].status_code == 200, answer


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
