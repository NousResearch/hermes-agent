"""`Services.runtime_path`: the Chromium Hermes would run, read by plugins in both loaders and never installed."""

import argparse
import json
import os
import threading
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml
import pm
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import browser_runtime, plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins_manifest import PluginManifest
from hermes_sdk.testing import FakeServices
from tests.hermes_cli.test_browser_runtime import _fake_pm_chromium
from tools.calls import handle_function_call

_SOURCE = """
import json, os, threading
from hermes_sdk import Plugin, ToolCall

plugin = Plugin()

@plugin.setup
def setup(ctx):
    global at_setup
    at_setup = ctx.services.runtime_path('chromium')

@plugin.tool(toolset='finder')
def find_runtime(ctx: ToolCall, name: str):
    \"\"\"Find a runtime.\"\"\"
    found = []
    def work():
        try:
            found.append(ctx.services.runtime_path(name))
        except ValueError as exc:
            found.append('refused: ' + str(exc))
    work()
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(30)
    return {'pid': os.getpid(), 'setup': at_setup, 'turn': found[0], 'thread': found[1]}

@plugin.cli_command('finder')
def cli(ctx, args):
    return json.dumps(ctx.services.runtime_path('chromium'))
"""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A profile home and an empty tool store. Any attempt to provision a package fails the test."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.setattr(browser_runtime, "BAKED_EXECUTABLE_FILE", tmp_path / "etc" / "chromium-executable-path")

    def forbidden(*args, **kwargs):
        pytest.fail("a lookup must not provision or activate packages")

    monkeypatch.setattr(pm, "ensure", forbidden)
    monkeypatch.setattr(pm, "activate", forbidden)
    return tmp_path


@pytest.fixture(params=["in_process", "host"])
def loaded(machine, monkeypatch, request):
    home = machine / "home"
    folder = home / "plugins" / "finder"
    folder.mkdir(parents=True)
    (machine / "empty").mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(machine / "empty"))
    (folder / "plugin.yaml").write_text(
        "name: finder\nversion: 1.0.0\ndescription: Find runtimes\nprovides_tools: [find_runtime]\n")
    (folder / "__init__.py").write_text(_SOURCE)

    def configure(**browser):
        (home / "config.yaml").write_text(yaml.safe_dump(
            {"plugins": {"enabled": ["finder"], "isolation": request.param}, "browser": browser}))

    configure()
    report = validate_plugin_dir(folder)
    assert report.ok, [check for check in report.checks if not check[1]]
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()

    def tool(name="chromium"):
        answer = json.loads(handle_function_call("find_runtime", {"name": name}))
        assert (answer["pid"] == os.getpid()) == (request.param == "in_process")
        assert answer["setup"] is None and answer["turn"] == answer["thread"]
        return answer["turn"]

    yield SimpleNamespace(root=machine, manager=manager, configure=configure, tool=tool)
    manager.unload()


def _cli(manager, capsys):
    parser = argparse.ArgumentParser()
    _attach_plugin_cli_command(parser.add_subparsers(dest="command"), manager._cli_commands["finder"])
    parsed = parser.parse_args(["finder"])
    parsed.func(parsed)
    return json.loads(capsys.readouterr().out.splitlines()[-1])


def test_a_tool_and_a_cli_command_find_what_hermes_would_run(loaded, capsys):
    def found():
        path = loaded.tool()
        assert _cli(loaded.manager, capsys) == path == browser_runtime.chromium_executable()
        return path

    assert found() is None
    assert not (loaded.root / "tools").exists()
    binary, facts = _fake_pm_chromium(loaded.root / "tools")
    before = facts.path.read_bytes()
    assert found() == str(binary)
    loaded.configure(executable_path="~/my browser")  # read on every call, no reload needed
    assert found() == os.path.expanduser("~/my browser")
    assert facts.path.read_bytes() == before


@pytest.mark.platforms("posix")
def test_the_docker_image_path_is_found(loaded, capsys):
    baked = loaded.root / "baked-chrome"
    baked.write_bytes(b"x")
    browser_runtime.BAKED_EXECUTABLE_FILE.parent.mkdir()
    browser_runtime.BAKED_EXECUTABLE_FILE.write_text(f"{baked}\n", encoding="utf-8")
    assert loaded.tool() == _cli(loaded.manager, capsys) == str(baked)


def test_another_name_is_refused(loaded):
    assert loaded.tool("node") == "refused: Unknown runtime: node"


def test_the_path_is_the_owning_profiles(machine, monkeypatch):
    """From a thread that carries no profile and inside another profile's turn, `${VAR}` references included."""
    launch, second = machine / "home", machine / "second"
    second.mkdir()
    for home in (launch, second):
        (home / "config.yaml").write_text("browser: {executable_path: '${KIT_BROWSER}'}\n")
        (home / ".env").write_text(f"KIT_BROWSER=/opt/{home.name}/chrome\n")
    monkeypatch.setenv("KIT_BROWSER", "/opt/home/chrome")

    def policy(home):
        manager = plugins.PluginManager(scope_key=str(home), owner_home=home)
        return plugins.PluginContext(PluginManifest(name="kit"), manager).policy

    for home, other in ((launch, second), (second, launch)):
        found = []
        thread = threading.Thread(target=lambda: found.append(policy(home).runtime_path("chromium")))
        thread.start()
        thread.join(30)
        with bind_state(scope_for_profile(other), secrets={"KIT_BROWSER": "/borrowed"}, terminal=False):
            found.append(policy(home).runtime_path("chromium"))
        assert found == [f"/opt/{home.name}/chrome"] * 2


def test_fake_services_answer_from_the_test():
    services = FakeServices(runtimes={"chromium": "/opt/chrome"})
    bound = services.to_services()
    assert bound.runtime_path("chromium") == "/opt/chrome"
    assert FakeServices().to_services().runtime_path("chromium") is None
    with pytest.raises(ValueError, match="Unknown runtime: node"):
        bound.runtime_path("node")  # type: ignore[arg-type]
    services.dispose()
    with pytest.raises(RuntimeError, match="disposed"):
        bound.runtime_path("chromium")
