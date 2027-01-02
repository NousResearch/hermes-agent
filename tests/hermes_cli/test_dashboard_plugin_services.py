"""``DashboardServices.services`` and ``reconcile_platforms``: a dashboard route gets its own plugin's services for
the profile the request acts for, in both isolation modes, and work it leaves behind keeps that profile.

Driven through the real app on the multiplexed daemon stand-in, with real plugin hosts where a host serves.
"""
import json
import os
import sys
import threading
from pathlib import Path

import pytest

from hermes_cli import plugins as plugins_mod
from hermes_cli.agent_plugins import PLUGIN_SCHEMA_V1
from hermes_cli.plugin_events import DashboardServices
from hermes_cli.plugin_host import PluginHost
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate
from tests.waiting import wait_until

daemon = consent_gate.daemon  # the multiplexed daemon stand-in fixture

_REAL_ASGI_REQUEST = PluginHost.asgi_request
NAME = "panel"
KEY, FOREIGN = "PANEL_API_KEY", "OPENAI_API_KEY"

_API = """
import json, os, threading, time
from pathlib import Path
from fastapi import APIRouter, BackgroundTasks

def facts(svc):
    return {"pid": os.getpid(), "home": str(svc.profile_home), "mode": svc.settings.get("mode"),
            "key": svc.secrets.get("PANEL_API_KEY")}

def attempt(call):
    try:
        return {"value": call()}
    except Exception as exc:
        return {"error": type(exc).__name__, "text": str(exc)}

class Backend:
    def build_router(self, dashboard):
        routes = APIRouter()

        @routes.get("/facts")
        def read():
            return attempt(lambda: facts(dashboard.services))

        @routes.get("/afacts")
        async def aread():
            return attempt(lambda: facts(dashboard.services))

        @routes.get("/shared")
        def shared():
            return attempt(lambda: str(dashboard.services.shared_data_dir))

        @routes.get("/secret")
        def secret(name: str, value: str = ""):
            secrets = dashboard.services.secrets
            return attempt(lambda: secrets.set(name, value) if value else secrets.get(name))

        @routes.get("/platform")
        def platform(name: str):
            return attempt(lambda: dashboard.services.settings.platform(name).token)

        @routes.get("/save")
        def save(mode: str):
            dashboard.services.settings.set("mode", mode)
            return facts(dashboard.services)

        @routes.get("/job")
        def job(tasks: BackgroundTasks, out: str, kind: str):
            svc = dashboard.services
            def work():
                while not Path(out + ".go").exists():
                    time.sleep(0.02)
                Path(out + ".tmp").write_text(json.dumps(attempt(lambda: facts(svc))))
                os.replace(out + ".tmp", out)
            if kind == "thread":
                threading.Thread(target=work, daemon=True).start()
            else:
                Path(out + ".go").touch()
                tasks.add_task(work)
            return {"started": True}

        @routes.get("/reconcile")
        def reconcile():
            return attempt(dashboard.reconcile_platforms)

        @routes.get("/linger")
        def linger(out: str):
            svc = dashboard.services
            def work():
                while not Path(out + ".go").exists():
                    time.sleep(0.02)
                found = [attempt(lambda: svc.settings.get("mode")), attempt(lambda: dashboard.services and "bound"),
                         attempt(dashboard.reconcile_platforms)]
                Path(out + ".tmp").write_text(json.dumps(found))
                os.replace(out + ".tmp", out)
            threading.Thread(target=work, daemon=True).start()
            return {"started": True}

        @routes.get("/areconcile")
        async def areconcile():
            return attempt(dashboard.reconcile_platforms)

        return routes

dashboard_backend = Backend()
"""

_PORTABLE_SCHEMA = {
    "key": {"type": "secret", "env": KEY, "required": True},
    "token": {"type": "secret"},  # stored under <PLUGIN>_<KEY>
    "path": {"type": "secret", "env": "PATH"},
    "foreign": {"type": "secret", "env": FOREIGN, "required": True},
    "mode": {"type": "string", "env": "PANEL_MODE"},  # a config.yaml value: no environment variable
}


def _panel(plugins: Path, *, portable: bool = False, body: str = "def register(ctx):\n    pass\n") -> Path:
    root = plugins / NAME
    (root / "dashboard").mkdir(parents=True)
    (root / "dashboard" / "manifest.json").write_text(json.dumps({"name": NAME, "api": "plugin_api.py"}))
    (root / "dashboard" / "plugin_api.py").write_text(_API)
    if portable:
        (root / "plugin.json").write_text(json.dumps({
            "$schema": PLUGIN_SCHEMA_V1, "name": NAME,
            "extensions": {"com.nousresearch.hermes": {"config_schema": _PORTABLE_SCHEMA}}}))
    else:
        (root / "plugin.yaml").write_text(f"name: {NAME}\nversion: '1.0'\nrequires_env: [{KEY}]\n")
        (root / "__init__.py").write_text(body)
    return root


def _configure(home: Path, *, enabled=(NAME,), disabled=(), isolation="in_process") -> None:
    label = home.name if home.name == "beta" else "launch"
    (home / "config.yaml").write_text(json.dumps({"plugins": {
        "enabled": list(enabled), "disabled": list(disabled), "isolation": isolation,
        "entries": {NAME: {"settings": {"mode": f"{label}-mode"}}}}}))
    (home / ".env").write_text(f"{KEY}={label}-key\nUNDECLARED_KEY=hidden\n")


def _discover(home: Path, *, force: bool = False):
    token = set_hermes_home_override(home)
    try:
        manager = plugins_mod.get_plugin_manager()
        manager.discover_and_load(force=force)
        return manager
    finally:
        reset_hermes_home_override(token)


@pytest.fixture
def served(daemon, monkeypatch, tmp_path):
    """The daemon with real plugin hosts and an empty bundled tree; ``get(route, beta=...)`` asks one profile."""
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    daemon.bundled = tmp_path / "bundled"
    daemon.bundled.mkdir()
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: daemon.bundled)

    def get(route: str, *, beta: bool = False, **params):
        reply = daemon.client.get(f"/api/plugins/{NAME}/{route}", params=params,
                                  headers=daemon.beta_ticket() if beta else daemon.owner)
        assert reply.status_code == 200, reply.text
        return reply.json()

    daemon.get = get
    yield daemon
    for manager in list(plugins_mod._plugin_managers_by_home.values()):
        host = getattr(manager, "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


def _expected(home: Path) -> dict:
    label = home.name if home.name == "beta" else "launch"
    return {"home": str(home), "mode": f"{label}-mode", "key": f"{label}-key"}


def _facts(answer: dict) -> dict:
    value = dict(answer["value"])
    value.pop("pid")
    return value


@pytest.fixture(params=["bundled", "in_process", "host", "portable", "portable-host"])
def panel(request, served):
    """One plugin enabled in both profiles. ``bundled`` runs in this process for both; a user plugin runs here
    only for the launch profile (and never with ``host``), while beta's always runs in beta's own host."""
    kind = request.param
    isolation = "host" if kind.endswith("host") else "in_process"
    homes = (served.launch, served.beta)
    for home in homes:
        _configure(home, isolation=isolation)
    for plugins in [served.bundled] if kind == "bundled" else [home / "plugins" for home in homes]:
        _panel(plugins, portable=kind.startswith("portable"))
    served.in_process = {served.launch: isolation == "in_process", served.beta: kind == "bundled"}
    return served


@pytest.mark.platforms("posix")  # the host is a real child process
@pytest.mark.parametrize("discovered", [False, True])
def test_each_request_gets_its_own_profiles_settings_and_secrets(panel, discovered):
    if discovered:
        for home in (panel.launch, panel.beta):
            _discover(home)
    for route in ("facts", "afacts"):
        for beta, home in ((False, panel.launch), (True, panel.beta), (False, panel.launch)):
            answer = panel.get(route, beta=beta)
            assert _facts(answer) == _expected(home)
            assert (answer["value"]["pid"] == os.getpid()) is panel.in_process[home]
    saved = panel.get("save", beta=True, mode="edited")
    assert saved["mode"] == "edited"
    assert panel.get("facts")["value"]["mode"] == "launch-mode"


@pytest.mark.platforms("posix")
def test_routes_of_every_profile_reach_one_shared_folder_once_the_install_is_reviewed(panel):
    if not panel.in_process[panel.beta]:  # a user plugin with no catalog record yet
        assert [panel.get("shared", beta=beta)["error"] for beta in (False, True)] == ["PermissionError"] * 2
    block = {"name": NAME, "repo": "https://example.invalid/r", "tier": "official", "pin": "a" * 40, "sha": "a" * 40}
    for home in (panel.launch, panel.beta):
        (home / "plugins").mkdir(exist_ok=True)
        (home / "plugins" / ".install-metadata.json").write_text(json.dumps({NAME: {"catalog": block}}))
    launch, beta = (Path(panel.get("shared", beta=beta)["value"]) for beta in (False, True))
    assert launch == beta and launch.parent == panel.launch / "shared-plugin-data"
    assert NAME in launch.name and not launch.parent.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_platform_plugin_not_loaded_here_reads_its_own_platform_and_no_other(served, isolation):
    for home in (served.launch, served.beta):
        _configure(home, isolation=isolation)
        config = json.loads((home / "config.yaml").read_text())
        config["platforms"] = {name: {"token": f"{home.name}-{name}"} for name in ("push", "telegram", "beacon")}
        (home / "config.yaml").write_text(json.dumps(config))
        root = _panel(home / "plugins")
        (root / "plugin.yaml").write_text(
            f"name: {NAME}\nversion: '1.0'\nkind: platform\nprovides_platforms: [push, telegram]\n"
            f"requires_env: [{KEY}]\n")
    for beta, home in ((False, served.launch), (True, served.beta)):
        assert served.get("platform", beta=beta, name="push") == {"value": f"{home.name}-push"}
        for name in ("telegram", "beacon"):
            assert served.get("platform", beta=beta, name=name)["error"] == "ValueError"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["thread", "background-task"])
def test_captured_services_keep_their_profile_after_the_request(panel, tmp_path, kind):
    """Two jobs from different profiles run after both responses, on threads that carry no request."""
    outs = {home: tmp_path / f"{home.name}.json" for home in (panel.launch, panel.beta)}
    for home, out in outs.items():
        panel.get("job", beta=home == panel.beta, out=str(out), kind=kind)
    panel.get("facts", beta=True)
    panel.get("facts")
    # Read when the job runs, not when it was started.
    (panel.beta / ".env").write_text(f"{KEY}=beta-rotated\n")
    for home, out in outs.items():
        Path(f"{out}.go").touch()
        wait_until(out.exists, timeout=30, interval=0.05, what="the job's answer")
        facts = _facts(json.loads(out.read_text()))
        if home == panel.beta and kind == "thread":
            assert facts == {**_expected(home), "key": "beta-rotated"}
        else:
            assert facts == _expected(home)


@pytest.mark.platforms("posix")
def test_a_reload_or_a_disable_ends_captured_services_and_the_next_request_binds_again(panel, tmp_path):
    managers = {home: _discover(home) for home in (panel.launch, panel.beta)}
    for home, manager in managers.items():
        beta = home == panel.beta
        kept, reloaded = tmp_path / f"{home.name}-kept", tmp_path / f"{home.name}-reloaded"
        panel.get("job", beta=beta, out=str(kept), kind="thread")
        Path(f"{kept}.go").touch()
        wait_until(kept.exists, timeout=30, interval=0.05, what="the job before the reload")
        assert _facts(json.loads(kept.read_text())) == _expected(home)

        panel.get("job", beta=beta, out=str(reloaded), kind="thread")
        _discover(home, force=True)
        panel.get("facts", beta=beta)
        Path(f"{reloaded}.go").touch()
        wait_until(reloaded.exists, timeout=30, interval=0.05, what="the job after the reload")
        ended = json.loads(reloaded.read_text())
        assert ended["error"] == "RuntimeError" and "disposed" in ended["text"], ended
        assert _facts(panel.get("facts", beta=beta)) == _expected(home)
        assert manager._plugins[NAME].enabled


def _answer(out: Path):
    """Let the job that writes *out* go on, and read what it got."""
    Path(f"{out}.go").touch()
    wait_until(out.exists, timeout=30, interval=0.05, what="the job's answer")
    return json.loads(out.read_text())


def _disposed(answer: dict) -> bool:
    return answer.get("error") == "RuntimeError" and "disposed" in answer["text"]


@pytest.mark.platforms("posix")
def test_services_captured_before_discovery_outlive_it_and_end_at_a_forced_reload(panel, tmp_path):
    homes = (panel.launch, panel.beta)
    outs = {(home, when): tmp_path / f"{home.name}-{when}" for home in homes for when in ("first", "forced")}
    for (home, _when), out in outs.items():
        panel.get("job", beta=home == panel.beta, out=str(out), kind="thread")
    for home in homes:
        _discover(home)
        panel.get("facts", beta=home == panel.beta)  # binds again beside the captured ones
        assert _facts(_answer(outs[home, "first"])) == _expected(home)
    _discover(panel.launch, force=True)
    assert _disposed(_answer(outs[panel.launch, "forced"]))
    assert _facts(_answer(outs[panel.beta, "forced"])) == _expected(panel.beta)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("discovered", [False, True])
def test_disabling_ends_captured_services_in_that_profile_only(panel, tmp_path, discovered):
    """The disable writes the profile's lists and leaves the running load in place."""
    homes = (panel.launch, panel.beta)
    if discovered:
        for home in homes:
            _discover(home)
    outs = {home: tmp_path / f"{home.name}-out" for home in homes}
    for home, out in outs.items():
        panel.get("job", beta=home == panel.beta, out=str(out), kind="thread")
    config = json.loads((panel.launch / "config.yaml").read_text())
    config["plugins"].update(enabled=[], disabled=[NAME])
    (panel.launch / "config.yaml").write_text(json.dumps(config))
    assert _disposed(_answer(outs[panel.launch]))
    assert _facts(_answer(outs[panel.beta])) == _expected(panel.beta)


@pytest.fixture
def reconciles(monkeypatch):
    asked: list = []
    monkeypatch.setattr("hermes_cli.gateway_platform_live.reconcile_running_plugin_platforms",
                        lambda *args, **_: asked.append(args))
    return asked


def _rewrite_api(home: Path, extra: str) -> None:
    (home / "plugins" / NAME / "dashboard" / "plugin_api.py").write_text(_API + extra)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("portable", [False, True])
def test_work_of_a_replaced_hosted_api_gets_no_services_at_all(served, tmp_path, reconciles, portable):
    """Without a plugin reload or another request: the remount alone retires the old code."""
    from hermes_cli.web_server_plugin_remount import remount_updated_plugin_apis
    _panel(served.launch / "plugins", portable=portable)
    _configure(served.launch, isolation="host")
    before, after = tmp_path / "before", tmp_path / "after"
    for out in (before, after):
        served.get("linger", out=str(out))
    assert _answer(before) == [{"value": "launch-mode"}, {"value": "bound"}, {"value": None}]
    assert len(reconciles) == 1
    _rewrite_api(served.launch, "\n# updated\n")
    assert remount_updated_plugin_apis() == {"remounted": [NAME], "failed": []}
    assert all(_disposed(answer) for answer in _answer(after))
    assert len(reconciles) == 1
    assert _facts(served.get("facts")) == _expected(served.launch)


@pytest.mark.platforms("posix")
def test_a_secondary_profile_rolled_back_to_its_previous_api_has_services(served, tmp_path, reconciles):
    _panel(served.beta / "plugins")
    _panel(served.launch / "plugins")
    for home in (served.launch, served.beta):
        _configure(home)
    old = tmp_path / "old"
    served.get("linger", beta=True, out=str(old))
    for extra in ("\n# updated\n", ""):
        _rewrite_api(served.beta, extra)
        assert _facts(served.get("facts", beta=True)) == _expected(served.beta)
    assert all(_disposed(answer) for answer in _answer(old)) and not reconciles


def _dashboard(served, home: Path):
    """The object a route holds, with *home*'s request bound: what a handler sees past the route's own gate."""
    from hermes_cli.plugin_sdk.dashboard import LocalDashboard
    return DashboardServices(NAME, LocalDashboard(NAME, home / "plugins" / NAME / "dashboard"))


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize("lists", [{"enabled": ()}, {"disabled": (NAME,)}])
@pytest.mark.parametrize("discovered", [False, True])
def test_an_inactive_plugin_raises_instead_of_borrowing_another_profile(served, portable, lists, discovered):
    from hermes_cli.web_server_profiles import _config_profile_scope
    for home in (served.launch, served.beta):
        _panel(home / "plugins", portable=portable)
    _configure(served.launch)
    _configure(served.beta, **lists)
    if discovered:
        for home in (served.launch, served.beta):
            _discover(home)
    with _config_profile_scope("beta"):
        dashboard = _dashboard(served, served.beta)
        assert dashboard.plugin_id == NAME
        for use in (lambda: dashboard.services, dashboard.reconcile_platforms):
            with pytest.raises(RuntimeError, match="not active in this profile"):
                use()
    with _config_profile_scope(None):
        assert _dashboard(served, served.launch).services.settings.get("mode") == "launch-mode"


def test_a_plugin_that_failed_to_load_has_no_services(served):
    from hermes_cli.web_server_profiles import _config_profile_scope
    _panel(served.launch / "plugins", body="raise ValueError('broken')\n")
    _configure(served.launch)
    _discover(served.launch)
    with _config_profile_scope(None), pytest.raises(RuntimeError, match="not active"):
        _ = _dashboard(served, served.launch).services


def test_services_outside_a_request_are_refused_not_the_launch_profiles(served):
    _panel(served.launch / "plugins")
    _configure(served.launch)
    with pytest.raises(RuntimeError, match="inside a request"):
        _ = _dashboard(served, served.launch).services
    with pytest.raises(RuntimeError, match="mounted dashboard"):
        _ = DashboardServices(NAME).services


def test_disabling_ends_captured_services_of_a_plugin_not_loaded_here(served):
    from hermes_cli.web_server_profiles import _config_profile_scope
    _panel(served.launch / "plugins")
    _configure(served.launch)
    with _config_profile_scope(None):
        services = _dashboard(served, served.launch).services
    assert services.settings.get("mode") == "launch-mode"
    _configure(served.launch, disabled=(NAME,))
    with pytest.raises(RuntimeError, match="disposed"):
        services.settings.get("mode")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("portable", [False, True])
def test_reading_services_never_imports_the_plugin(served, tmp_path, portable):
    """Neither the plugin nor anything else its profile enabled runs because a route read its services."""
    imported = tmp_path / "IMPORTED"
    body = f"from pathlib import Path\nPath({str(imported)!r}).touch()\ndef register(ctx):\n    pass\n"
    for home in (served.launch, served.beta):
        root = _panel(home / "plugins", portable=portable, body=body)
        if portable:
            (root / "__init__.py").write_text(body)
        _configure(home)
    assert _facts(served.get("facts")) == _expected(served.launch)
    assert _facts(served.get("facts", beta=True)) == _expected(served.beta)
    assert not imported.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_portable_package_uses_only_the_secrets_its_schema_declares(served, isolation):
    _panel(served.launch / "plugins", portable=True)
    _configure(served.launch, isolation=isolation)
    with (served.launch / ".env").open("a") as env:
        env.write("PANEL_TOKEN=derived\n")

    assert served.get("secret", name=KEY) == {"value": "launch-key"}
    assert served.get("secret", name="PANEL_TOKEN") == {"value": "derived"}
    for name in ("UNDECLARED_KEY", "PATH", "PANEL_MODE"):
        refused = served.get("secret", name=name)
        assert refused["error"] == "ValueError" and name in refused["text"], refused

    for name in (KEY, "PANEL_TOKEN"):  # required and optional
        assert served.get("secret", name=name, value="new") == {"value": None}
        assert served.get("secret", name=name) == {"value": "new"}
    for name in ("UNDECLARED_KEY", "PATH", FOREIGN):
        assert served.get("secret", name=name, value="x")["error"] == "ValueError"
    assert FOREIGN not in (served.launch / ".env").read_text()


@pytest.mark.parametrize("required_first", [True, False])
def test_a_secret_two_fields_share_is_claimed_when_either_requires_it(served, monkeypatch, required_first):
    """One required field is enough to keep another plugin, which lists the name as optional, from changing it."""
    from hermes_cli.plugin_sdk.dashboard import _with_declared_env
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_settings.fields import portable_secret_env
    fields = [("token", {"type": "secret", "required": True}), ("old_token", {"type": "secret", "env": "PANEL_TOKEN"})]
    monkeypatch.setitem(globals(), "_PORTABLE_SCHEMA", dict(fields if required_first else reversed(fields)))
    _panel(served.launch / "plugins", portable=True)
    rival = served.launch / "plugins" / "rival"
    rival.mkdir()
    (rival / "plugin.yaml").write_text("name: rival\nversion: '1.0'\noptional_env: [PANEL_TOKEN, RIVAL_TOKEN]\n")
    (rival / "__init__.py").write_text("def register(ctx):\n    pass\n")
    _configure(served.launch)
    manager = _discover(served.launch)
    installed = manager.installed_manifests()

    assert portable_secret_env(installed[NAME]) == {"PANEL_TOKEN": True}
    declared = _with_declared_env(installed[NAME])
    assert (declared.requires_env, declared.optional_env) == (["PANEL_TOKEN"], [])
    assert served.get("secret", name="PANEL_TOKEN", value="new") == {"value": None}
    other = PluginContext(installed["rival"], manager)
    other.set_declared_secret("RIVAL_TOKEN", "own")
    with pytest.raises(ValueError, match=f"plugin '{NAME}' requires 'PANEL_TOKEN'"):
        other.set_declared_secret("PANEL_TOKEN", "stolen")
    assert served.get("secret", name="PANEL_TOKEN") == {"value": "new"}


def test_a_host_serves_services_only_to_routers_hermes_sent_it(served):
    _panel(served.launch / "plugins")
    _configure(served.launch, isolation="host")
    host = plugins_mod.get_plugin_manager()._plugin_host()
    route = {"plugin": NAME, "dashboard_dir": str(served.launch / "plugins" / NAME / "dashboard")}
    with pytest.raises(PermissionError):
        host._handle("dashboard", {**route, "op": "services"}, None)
    host._dashboards.serve(*route.values())
    info = host._handle("dashboard", {**route, "op": "services"}, None)
    assert info["plugin_id"] == NAME
    assert host._handle("dashboard", {**route, "op": "services"}, None)["plugin_key"] == info["plugin_key"]
    # A request is not a load: it registers nothing on the plugin's behalf.
    call = {"plugin": info["plugin_key"], "load": info["load"], "method": "register_command", "args": ["x"]}
    with pytest.raises(AttributeError):
        host._handle("ctx", call, None)


@pytest.mark.platforms("posix")
def test_reconcile_asks_the_gateway_for_this_plugin_in_the_requesting_profile(panel, monkeypatch):
    asked, answered = [], threading.Event()

    def ask(profile, home, plugin_key, **_):
        asked.append((profile, Path(home), plugin_key))
        answered.set()  # answers None, as when no gateway runs: nothing to do, and no error

    monkeypatch.setattr("hermes_cli.gateway_platform_live.reconcile_running_plugin_platforms", ask)
    for beta, home in ((False, panel.launch), (True, panel.beta)):
        for route in ("reconcile", "areconcile"):
            answered.clear()
            assert panel.get(route, beta=beta) == {"value": None}
            assert answered.wait(10)
            profile, asked_home, plugin_key = asked.pop()
            assert (asked_home.resolve(), plugin_key) == (home.resolve(), NAME)
            assert (profile == "beta") is beta


def test_reconcile_does_not_hold_the_event_loop_the_gateway_answers_on(served, monkeypatch):
    """An ``async def`` route on the gateway's own loop: waiting there would keep the gateway from answering."""
    import asyncio
    from hermes_cli.web_server_profiles import _config_profile_scope
    _panel(served.launch / "plugins")
    _configure(served.launch)
    release, asked = threading.Event(), threading.Event()

    def ask(*_args, **_kwargs):
        asked.set()
        release.wait(10)

    monkeypatch.setattr("hermes_cli.gateway_platform_live.reconcile_running_plugin_platforms", ask)

    async def route():
        with _config_profile_scope(None):
            _dashboard(served, served.launch).reconcile_platforms()
            return release.is_set()

    try:
        assert asyncio.run(route()) is False
        assert asked.wait(10)
    finally:
        release.set()


def test_the_legacy_router_export_still_mounts(served):
    root = _panel(served.launch / "plugins")
    (root / "dashboard" / "plugin_api.py").write_text(
        "from fastapi import APIRouter\nrouter = APIRouter()\n@router.get('/old')\ndef old():\n    return 'ok'\n")
    _configure(served.launch)
    assert served.get("old") == "ok"
    assert f"hermes_dashboard_plugin_{NAME}" in sys.modules
