"""A plugin command reloads the dashboard API of the plugin it changed, and of no other.

Which plugin ``hermes plugins install`` / ``update`` / ``enable`` changed is the directory the command
resolved its name to, the way the plugin loader resolves it; dashboard names, ``plugin.yaml`` names and
directory names of two plugins can coincide in any way. The property test generates every such naming
of a plugin A and an unrelated plugin B, runs each command with each spelling the CLI accepts for A,
in each serving mode, and checks that A then serves what a cold start serves, that B does too and keeps
its in-memory state, that the route table is ordered as a cold start orders it (an endpoint name both define
resolves to the first plugin discovered), and that the CLI reports a dashboard reload exactly when A has one.
This file runs the in-process mode; ``*_host_launch`` and ``*_host_secondary`` run the plugin host modes.
"""
from __future__ import annotations

import asyncio
import contextvars
import importlib
import json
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

# Both plugins name an endpoint ``whoami``: ``url_path_for`` answers with the first one in the table.
_VERSION_API = '''
from fastapi import APIRouter

router = APIRouter()


@router.get("/version")
async def version():
    return {{"version": "{version}"}}


@router.get("/whoami")
async def whoami():
    return {{}}
'''

_COUNTER_API = '''
from fastapi import APIRouter

router = APIRouter()
calls = []


@router.get("/count")
async def count():
    calls.append(1)
    return {"calls": len(calls)}


@router.get("/whoami")
async def whoami():
    return {}
'''

_A_DIR, _B_DIR = "qa_alpha", "qa_beta"


def _namings():
    """``(A, B)``, each ``(directory, plugin.yaml name, dashboard name)``: A's ``plugin.yaml`` name equal
    to or different from its directory, its dashboard name equal to either or to neither; B with no
    shared name, or with one of its three names equal to one of A's (directories stay distinct)."""
    yaml, dash = f"{_A_DIR}_yaml", f"{_A_DIR}_dash"
    for a in ((_A_DIR, _A_DIR, _A_DIR), (_A_DIR, _A_DIR, dash), (_A_DIR, yaml, _A_DIR), (_A_DIR, yaml, yaml),
              (_A_DIR, yaml, dash)):
        variants = {(_B_DIR,) * 3}
        for slot in range(3):
            for taken in sorted(set(a)):
                b = [_B_DIR] * 3
                b[slot] = taken
                if b[0] != a[0]:
                    variants.add(tuple(b))
        for b in sorted(variants):
            yield a, b


def _corpus() -> list:
    rows = []
    for a, b in _namings():
        for command in ("install", "update", "enable"):
            # install names the source; update and enable take the directory or the plugin.yaml name
            for spelling in ([a[0]] if command == "install" else sorted({a[0], a[1]})):
                rows.append((a, b, command, spelling))
    return rows


_CORPUS = _corpus()


def _row_id(row) -> str:
    (_, a_yaml, a_dash), (b_dir, b_yaml, b_dash), command, spelling = row
    return f"A:{_A_DIR}/{a_yaml}/{a_dash}-B:{b_dir}/{b_yaml}/{b_dash}-{command}:{spelling}"


def _write(home: Path, directory: str, yaml_name: str, dashboard_name: str, api: str) -> Path:
    plugin = home / "plugins" / directory
    (plugin / "dashboard").mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: {yaml_name}\nversion: '1.0'\ndescription: t\n", encoding="utf-8")
    (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (plugin / "dashboard" / "manifest.json").write_text(json.dumps({"name": dashboard_name, "api": "plugin_api.py"}))
    (plugin / "dashboard" / "plugin_api.py").write_text(api, encoding="utf-8")
    shutil.rmtree(plugin / "dashboard" / "__pycache__", ignore_errors=True)  # as an update's housekeeping does
    return plugin


def _gateway_verb(monkeypatch, runner):
    """Route the CLI's ``reload-plugins`` call to the gateway's real verb on a private loop, on a context
    of its own as the socket thread's is; every parameter the CLI sends is passed through."""
    from gateway.run_plugin_rewire import reload_plugins_verb
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    verb = reload_plugins_verb(runner, loop)

    def call(home, *_args, profile_home=None, timeout=None, **params):
        return contextvars.Context().run(verb, {"home": str(profile_home or home), **params})

    monkeypatch.setattr("gateway.control_socket.reload_gateway_plugins", call)
    monkeypatch.setattr(plugins_activation, "notify_serve_backend", lambda *_a, **_kw: None)

    def stop():
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()
    return stop


def _shutdown_hosts() -> None:
    for manager in list(plugins._plugin_managers_by_home.values()):
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


def _cold_start(pristine_routes: list, roots: tuple) -> None:
    """Everything this process holds about plugin APIs, back to what a freshly started one has."""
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


def _is_plugin_route(route) -> bool:
    path = getattr(route, "path", "")
    return path.startswith("/api/plugins/") and "{" not in path.split("/")[3]


def _start(base_routes: list) -> None:
    """The route table a starting server builds: the app's own routes, then every enabled plugin's
    API in discovery order (the startup sweep), ahead of the hot-mount fallback."""
    from hermes_cli import web_server_dashboard
    web_server.app.router.routes[:] = base_routes
    with web_server_dashboard._launch_profile_scope():
        web_server_dashboard._mount_plugin_api_routes()


def _targets_a(command: str, spelling: str, a_path: Path, b) -> bool:
    """Whether the command, given ``spelling``, acts on A: resolved by the command's own resolver
    (another plugin's name is that plugin's command, not A's), and changes something (an enable of a
    key the list already has does nothing)."""
    from hermes_cli import plugins_cmd
    if command == "update":
        found = plugins_cmd._user_installed_plugin_dir(spelling)
    elif command == "enable":
        entry = plugins_cmd._find_plugin_entry(spelling)
        found = Path(str(entry[4])) if entry and entry[4] else None
        if entry and entry[5] == b[0]:  # its key is already listed (B's directory): "already enabled", a no-op
            return False
    else:
        return True
    return found is not None and found.resolve() == a_path.resolve()


def _run(command: str, spelling: str, home: Path, a, b, monkeypatch, isolation: str) -> None:
    """The real CLI command, with only the download (install) or pull (update) played by a rewrite."""
    from hermes_cli import plugins_cmd, plugins_cmd_install, plugins_cmd_update
    new = lambda: _write(home, *a, _VERSION_API.format(version="v2"))
    if command == "install":
        from hermes_cli._parser import build_top_level_parser
        from hermes_cli.subcommands.plugins import build_plugins_parser
        monkeypatch.setattr(plugins_cmd, "_install_plugin_core", lambda *_a, **_kw: (new(), {"name": a[1]}, a[1]))
        monkeypatch.setattr(plugins_cmd_install, "recorded_install", lambda install, **_kw: install())
        monkeypatch.setattr("pm.workspace.enabled_plugin_dirs", lambda **_kw: [
            (home / "plugins" / d).resolve() for d in (a[0], b[0])])
        parser, subparsers, _chat = build_top_level_parser()
        build_plugins_parser(subparsers, cmd_plugins=plugins_cmd.plugins_command)
        args = parser.parse_args(["plugins", "install", f"file://{home}/src#{a[0]}", "--force", "--yes-deps"])
        args.func(args)
    elif command == "update":
        monkeypatch.setattr("hermes_cli.plugin_catalog.fetch_live_catalog", lambda *_a, **_kw: None)
        monkeypatch.setattr(plugins_cmd_update, "_pull_plugin_update", lambda *_a, **_kw: (new(), "Updated")[1])
        plugins_cmd_update.cmd_update(spelling, interactive=False)
    else:  # disabled, updated meanwhile, enabled again: its routes were still mounted from the old code
        consent_gate._plugins(home, enabled=[b[0]], isolation=isolation)
        new()

        def admit(enabled, disabled, **_kw):  # the selection only: PM's publication has its own tests
            consent_gate._plugins(home, enabled=sorted(enabled), disabled=sorted(disabled), isolation=isolation)

        monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
        plugins_cmd.cmd_enable(spelling)


def _routes() -> list:
    """The app's route table as the router matches it: path, endpoint name and methods, in order."""
    return [(getattr(r, "path", ""), getattr(r, "name", ""), sorted(getattr(r, "methods", None) or ()))
            for r in web_server.app.router.routes]


def _whoami() -> str:
    try:
        return str(web_server.app.url_path_for("whoami"))
    except Exception as exc:  # no plugin route of that name is mounted
        return type(exc).__name__


def corpus_test(mode: str):
    """The property test over :data:`_CORPUS` in serving ``mode``."""

    @pytest.mark.platforms("posix")  # the plugin host is a real child process
    @pytest.mark.parametrize("row", _CORPUS, ids=_row_id)
    def test_a_command_reloads_the_plugin_it_changed_and_no_other(daemon, monkeypatch, tmp_path, row):
        _check(daemon, monkeypatch, tmp_path, mode, row)
    return test_a_command_reloads_the_plugin_it_changed_and_no_other


def _check(daemon, monkeypatch, tmp_path, mode, row) -> None:
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    a, b, command, spelling = row
    from hermes_cli import web_server_dashboard
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    # Only user plugins: the bundled ones' APIs would be imported again by every cold start here.
    search_dirs = web_server_dashboard._dashboard_plugin_search_dirs
    monkeypatch.setattr(web_server_dashboard, "_dashboard_plugin_search_dirs",
                        lambda: [d for d in search_dirs() if d[1] != "bundled"])
    secondary = mode == "host secondary"
    home = daemon.beta if secondary else daemon.launch
    isolation = "host" if mode == "host launch" else "in_process"
    if secondary:
        consent_gate._plugins(daemon.launch)
    a_path = _write(home, *a, _VERSION_API.format(version="v1"))
    _write(home, *b, _COUNTER_API)
    consent_gate._plugins(home, enabled=[a[0], b[0]], isolation=isolation)
    headers = daemon.beta_ticket if secondary else lambda: daemon.owner
    a_route, b_route = f"/api/plugins/{a[2]}/version", f"/api/plugins/{b[2]}/count"

    def get(route: str) -> tuple:
        try:
            response = daemon.client.get(route, headers=headers())
        except Exception as exc:  # a hosted failure propagates out of the app
            return "raised", type(exc).__name__, str(exc)
        return response.status_code, response.content

    hints: list = []
    real_hint = plugins_activation.activation_hint
    monkeypatch.setattr(plugins_activation, "activation_hint", lambda result: hints.append(real_hint(result)) or hints[-1])
    pristine, path = [r for r in web_server.app.router.routes if not _is_plugin_route(r)], list(sys.path)
    roots = (daemon.launch.resolve(), tmp_path.resolve())
    runner = SimpleNamespace(adapters={}, _served_profile_homes={"beta": daemon.beta}, _primary_profile_name="default")
    stop = _gateway_verb(monkeypatch, runner)
    token = set_hermes_home_override(home if secondary else None)  # the CLI's profile
    try:
        if not _targets_a(command, spelling, a_path, b):
            pytest.skip(f"`{command} {spelling}` resolves to another plugin")
        _start(pristine)
        get(a_route)
        b_before = get(b_route)
        _run(command, spelling, home, a, b, monkeypatch, isolation)
        a_reloaded = get(a_route)
        routes, whoami = _routes(), _whoami()
        b_after = get(b_route)
        _cold_start(pristine, roots)
        _start(pristine)
        a_cold = get(a_route)
        cold_routes, cold_whoami = _routes(), _whoami()
        b_cold = get(b_route)
    finally:
        reset_hermes_home_override(token)
        stop()
        _shutdown_hosts()
        sys.path[:] = path
    assert a_reloaded == a_cold, "A does not serve what a cold start serves"
    assert (whoami, routes) == (cold_whoami, cold_routes), "the route table is not ordered as a cold start orders it"
    # B serves what a cold start serves, its counter carried on from before (a cold start's is 1).
    count = json.loads(b_before[1]).get("calls", 0) if b_before[0] == 200 and b_before != a_cold else 0
    expected = (200, json.dumps({"calls": count + 1}, separators=(",", ":")).encode()) if b_cold[0] == 200 else b_cold
    assert b_after == expected, "B is not served as before"
    a_serves = a_cold[0] == 200 and b"v2" in a_cold[1]
    assert ("dashboard API reloaded" in (hints[-1] if hints else "")) == a_serves, hints


test_a_command_reloads_the_plugin_it_changed_and_no_other = corpus_test("in_process")
