"""``Backends.task_choices``: the per-task values the active delegation backend offers the model, for any plugin."""

import argparse
import json
import os
import threading
from pathlib import Path

import hermes_yaml as yaml
import pytest

from agent.delegation_registry import _registry
from agent.secret_scope import is_multiplex_active, set_multiplex_active
from hermes_cli import plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.plugin_host import PluginHost
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_sdk import CommandContext, Plugin, TaskChoice
from hermes_sdk.testing import FakeServices, TestHost
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.calls import handle_function_call
from tools.delegate_task_tool import _build_dynamic_schema_overrides

daemon = consent_gate.daemon  # the multiplexed daemon stand-in fixture
_REAL_ASGI_REQUEST = PluginHost.asgi_request
SECRET = "sk-route-secret"

# Its settings pick what it declares, and an ``offline`` file beside it makes it unavailable.
_ROUTES = """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import DelegationProvider

class Routes(DelegationProvider):
    name = "routes"

    def is_available(self):
        return not os.path.exists(os.path.join(os.path.dirname(__file__), "offline"))

    def task_parameters(self, config):
        own = self.settings(config)
        if own.get("raises"):
            raise RuntimeError("broken settings")
        if own.get("unserializable"):
            return {"option": {"type": "string", "enum": ["fast"], "default": object()}}
        names = [option["name"] for option in own.get("options", [])]
        return {
            "option": {"type": "string", "enum": names, "description": "Which model runs it."},
            "tier": {"enum": ["b", "a"]},
            "model": {"type": "string", "enum": ["reserved"]},
            "Bad Name": {"type": "string", "enum": ["x"]},
            "retries": {"type": "integer", "enum": [1, 2]},
            "mixed": {"enum": ["x", None]},
            "note": {"type": "string"},
            "none": {"type": "string", "enum": []},
        }

    def route_task(self, task, config):
        return {}

plugin = Plugin()
plugin.provider(Routes())
"""

_FORM = """
import json, os
from hermes_sdk import CommandContext, Plugin, ToolCall
from hermes_sdk.hooks import tool

plugin = Plugin()
seen = []

def read(services, *family):
    try:
        found = services.backends.task_choices(*family)
    except ValueError:
        return "ValueError"
    return [os.getpid(), [[type(c).__name__, c.parameter, list(c.values), c.description] for c in found]]

@plugin.tool
def form_tool(ctx: ToolCall, family: str = "delegation"):
    return read(ctx.services, family)

@plugin.tool
def form_seen(ctx: ToolCall):
    return seen[0]

@plugin.on(tool.observe_call)
def watch(ctx, event):
    seen.append(read(ctx.services))

@plugin.command("form")
def form(ctx: CommandContext, args: str) -> str:
    return json.dumps(read(ctx.services))

@plugin.cli_command("form-cli")
def form_cli(ctx, args):
    return json.dumps(read(ctx.services))
"""

_DASHBOARD = """
import os
from fastapi import APIRouter

class Backend:
    def build_router(self, dashboard):
        routes = APIRouter()

        @routes.get("/choices-only")
        def choices_only():
            return [c.parameter for c in dashboard.services.backends.task_choices()]

        @routes.get("/choices")
        def choices():
            backends = dashboard.services.backends
            return {"pid": os.getpid(), "selected": backends.selected("delegation"),
                    "listed": [row.name for row in backends.list("delegation")],
                    "choices": [[c.parameter, list(c.values)] for c in backends.task_choices()]}

        return routes

dashboard_backend = Backend()
"""

_OFFERED = [["TaskChoice", "option", ["fast", "deep"], "Which model runs it."], ["TaskChoice", "tier", ["b", "a"], ""]]


def _delegation(*names: str, **settings) -> dict:
    options = [{"name": name, "api_key": SECRET, "base_url": f"https://{name}.internal/v1"} for name in names]
    return {"backend": "routes", "api_key": SECRET, "backends": {"routes": {"options": options, **settings}}}


def _configure(home: Path, delegation: dict | None) -> None:
    path = home / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config.pop("delegation", None)
    path.write_text(yaml.safe_dump({**config, **({"delegation": delegation} if delegation is not None else {})}))


@pytest.fixture(params=["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def loaded(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mode = request.param
    home = _home_with_plugins(tmp_path, monkeypatch, {"routes-kit": _ROUTES, "form": _FORM}, isolation=mode)
    _configure(home, _delegation("fast", "deep"))
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        yield home, mode, manager
    finally:
        manager.unload()
        if mode == "host":
            manager._plugin_host().shutdown()


def _ask(**args) -> object:
    answer = handle_function_call("form_tool", args)
    return answer if answer == "ValueError" else json.loads(answer)


def test_every_surface_of_another_plugin_reads_what_the_model_is_offered(loaded, capsys) -> None:
    home, mode, manager = loaded
    before = json.dumps(_build_dynamic_schema_overrides())
    stored = (home / "config.yaml").read_bytes()

    pid, offered = _ask()
    assert (pid == os.getpid()) == (mode == "in_process")
    assert offered == _OFFERED
    assert json.loads(handle_function_call("form_seen", {})) == [pid, _OFFERED]  # the hook on the call above
    handler = plugins.get_plugin_command_handler("form")
    assert json.loads(invoke_plugin_command(
        handler, "", session_id="s", session_key="k", platform="cli", source="cli")) == [pid, _OFFERED]
    parser = argparse.ArgumentParser()
    _attach_plugin_cli_command(parser.add_subparsers(dest="command"), manager._cli_commands["form-cli"])
    parsed = parser.parse_args(["form-cli"])
    capsys.readouterr()
    parsed.func(parsed)
    shown = capsys.readouterr().out
    assert json.loads(shown) == [pid, _OFFERED]
    assert SECRET not in shown and "internal" not in shown

    # Each value is one the model's own schema carries, and asking changed neither that schema nor the file.
    properties = json.loads(before)["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert {name: properties[name]["enum"] for _, name, _, _ in _OFFERED} == {
        name: values for _, name, values, _ in _OFFERED}
    assert json.dumps(_build_dynamic_schema_overrides()) == before
    assert (home / "config.yaml").read_bytes() == stored
    assert _ask(family="tts") == "ValueError"


def test_it_follows_the_saved_config_and_is_empty_when_nothing_is_offered(loaded, caplog, monkeypatch) -> None:
    home, _, _ = loaded
    sweeps: list[object] = []
    monkeypatch.setattr(plugins, "discover_plugins", lambda *args, **kwargs: sweeps.append(args))
    _configure(home, _delegation("slow"))
    assert _ask()[1][0][2] == ["slow"]
    (home / "plugins/routes-kit/offline").touch()
    assert _ask()[1] == []
    (home / "plugins/routes-kit/offline").unlink()
    assert _ask()[1][0][2] == ["slow"]
    for nothing in (None, {}, {**_delegation("fast"), "backend": "default"}, {"backend": "not-installed"}):
        _configure(home, nothing)
        assert _ask()[1] == [], nothing
    caplog.clear()
    _configure(home, _delegation("fast", raises=True))
    assert _ask()[1] == []
    assert "task_parameters() raised" in caplog.text
    assert not sweeps  # not for an unavailable backend, nor for one that is not installed


def test_a_plugin_that_provides_the_default_backend_is_asked(tmp_path, monkeypatch) -> None:
    own_default = _ROUTES.replace('name = "routes"', 'name = "default"')
    home = _home_with_plugins(tmp_path, monkeypatch, {"routes-kit": own_default, "form": _FORM}, isolation="in_process")
    _configure(home, {"backends": {"default": {"options": [{"name": "fast"}, {"name": "deep"}]}}})
    plugins.discover_plugins(force=True)
    try:
        assert _ask()[1] == _OFFERED
    finally:
        plugins.get_plugin_manager().unload()


def test_a_schema_that_is_not_json_offers_nothing_as_in_the_tool(tmp_path, monkeypatch, caplog) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"routes-kit": _ROUTES, "form": _FORM}, isolation="in_process")
    _configure(home, _delegation("fast", unserializable=True))
    plugins.discover_plugins(force=True)
    try:
        assert _ask()[1] == []
        assert "routes" in caplog.text
    finally:
        plugins.get_plugin_manager().unload()


def _in_profile(home: Path, call):
    token = set_hermes_home_override(home)
    try:
        return call()
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("mode", ["in_process", pytest.param("host", marks=pytest.mark.platforms("posix"))])
def test_two_profiles_in_one_process_each_read_their_own(tmp_path, monkeypatch, mode) -> None:
    """Also from a thread that carries neither profile, for a backend that needs the profile's own key."""
    routes = _ROUTES.replace("return not os.path.exists", "from agent.secret_scope import get_secret\n"
                             "        return bool(get_secret('ROUTES_KEY')) and not os.path.exists")
    homes = []
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        home = _home_with_plugins(tmp_path / name, monkeypatch, {"routes-kit": routes, "form": _FORM}, isolation=mode)
        (home / "plugins/routes-kit/plugin.yaml").write_text(
            "name: routes-kit\nversion: '1.0'\noptional_env: [ROUTES_KEY]\n")
        (home / ".env").write_text(f"ROUTES_KEY={name}-key\n")
        _configure(home, _delegation(name))
        homes.append(home)
    multiplexed = is_multiplex_active()
    set_multiplex_active(True)
    managers = []
    try:
        for home in homes:
            manager = _in_profile(home, plugins.get_plugin_manager)
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            managers.append(manager)
        for name, home, other in (("one", homes[0], homes[1]), ("two", homes[1], homes[0])):
            handler = _in_profile(home, lambda: plugins.get_plugin_command_handler("form"))

            def ask(handler=handler):
                return json.loads(invoke_plugin_command(
                    handler, "", session_id="s", session_key="k", platform="cli", source="cli"))[1]

            answers = [_in_profile(other, ask)]
            thread = threading.Thread(target=lambda: answers.append(ask()))
            thread.start()
            thread.join(60)
            assert [answer[0][2] for answer in answers] == [[name], [name]]
    finally:
        set_multiplex_active(multiplexed)
        for manager in managers:
            manager.unload()
            if mode == "host":
                manager._plugin_host().shutdown()


@pytest.fixture(params=["in_process", "host"])
def cold_dashboard(request: pytest.FixtureRequest, daemon, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The daemon serving two profiles whose plugins nothing has loaded yet: each home's route and manager."""
    mode = request.param
    monkeypatch.setattr(PluginHost, "asgi_request", _REAL_ASGI_REQUEST)
    (tmp_path / "bundled").mkdir()
    # Only the bundled delegation category: without its default strategy every lookup would sweep for plugins.
    (tmp_path / "bundled/delegation").symlink_to(
        Path(__file__).resolve().parents[2] / "plugins/delegation", target_is_directory=True)
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: tmp_path / "bundled")
    homes = {daemon.launch: "launch-route", daemon.beta: "beta-route"}
    for home, route in homes.items():
        for name, body in (("routes-kit", _ROUTES), ("form", _FORM)):
            folder = home / "plugins" / name
            folder.mkdir(parents=True)
            (folder / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\n")
            (folder / "__init__.py").write_text(body)
        panel = home / "plugins/form/dashboard"
        panel.mkdir()
        (panel / "manifest.json").write_text(json.dumps({"name": "form", "api": "plugin_api.py"}))
        (panel / "plugin_api.py").write_text(_DASHBOARD)
        (home / "config.yaml").write_text(yaml.safe_dump({
            "plugins": {"enabled": ["routes-kit", "form"], "isolation": mode}, "delegation": _delegation(route)}))
    managers = {home: _in_profile(home, plugins.get_plugin_manager) for home in homes}
    try:
        yield mode, homes, managers
    finally:
        for manager in managers.values():
            manager.unload()
            if (host := getattr(manager, "_plugin_host_instance", None)) is not None:
                host.shutdown()


@pytest.mark.platforms("posix")  # a second profile's routes always run in a real child process
def test_a_dashboard_route_reads_its_profile_and_loads_no_plugin(daemon, cold_dashboard) -> None:
    mode, homes, managers = cold_dashboard

    def ask(home: Path) -> dict:
        reply = daemon.client.get("/api/plugins/form/choices",
                                  headers=daemon.beta_ticket() if home == daemon.beta else daemon.owner)
        assert reply.status_code == 200, reply.text
        assert SECRET not in reply.text
        return reply.json()

    for home, manager in managers.items():
        # Nothing loaded this profile's plugins yet: no choices, and asking does not load them.
        answer = ask(home)
        assert (answer["selected"], answer["choices"]) == ("routes", [])
        assert "routes" not in answer["listed"] and not manager._discovered
    for home, route in homes.items():
        _in_profile(home, managers[home].discover_and_load)
        answer = ask(home)
        assert "routes" in answer["listed"]
        assert answer["choices"] == [["option", [route]], ["tier", ["b", "a"]]]
        assert (answer["pid"] == os.getpid()) == (mode == "in_process" and home == daemon.launch)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("disabled", [["delegation/default"], []], ids=["default-disabled", "default-bundled"])
def test_asking_with_no_backend_selected_loads_no_plugin(daemon, cold_dashboard, disabled) -> None:
    _, homes, managers = cold_dashboard
    for home in homes:
        config = yaml.safe_load((home / "config.yaml").read_text())
        config.pop("delegation")
        config["plugins"]["disabled"] = disabled
        (home / "config.yaml").write_text(yaml.safe_dump(config))
        assert _in_profile(home, lambda: _registry.get_provider("default")) is None
        reply = daemon.client.get("/api/plugins/form/choices-only",
                                  headers=daemon.beta_ticket() if home == daemon.beta else daemon.owner)
        assert (reply.status_code, reply.json()) == (200, [])
        assert not managers[home]._discovered


def test_a_plugin_tests_its_form_with_a_fake_and_detects_an_older_hermes() -> None:
    class Offers:
        def task_choices(self, family: str = "delegation") -> tuple[TaskChoice, ...]:
            return (TaskChoice("option", ("fast", "deep")),)

    class Older:
        def selected(self, family: str) -> str:
            return "default"

    plugin = Plugin()

    @plugin.command("pick")
    def pick(ctx: CommandContext, args: str) -> str:
        backends = ctx.services.backends
        choices = backends.task_choices() if hasattr(backends, "task_choices") else ()
        return ",".join(value for choice in choices for value in choice.values) or backends.selected("delegation")

    for fake, shown in ((Offers(), "fast,deep"), (Older(), "default")):
        with TestHost(plugin, services=FakeServices(backends=fake)) as host:  # ty: ignore[invalid-argument-type] -- partial fakes on purpose
            assert host.run_command("pick") == shown
    with FakeServices() as unsupplied, pytest.raises(RuntimeError, match="Supply a test implementation"):
        unsupplied.to_services().backends.task_choices()
