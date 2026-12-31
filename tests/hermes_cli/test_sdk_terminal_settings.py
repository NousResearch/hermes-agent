"""The terminal settings a plugin reads are the ones its calling session runs under, in both loaders."""

import json
import os
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope, bind_state, scope_for_profile
from agent.secret_scope import set_multiplex_active
from agent.terminal_env_registry import get_provider
from gateway.session_policy import build_policy, policy_scope
from hermes_cli import plugins, terminal_env
from hermes_cli.plugins_manifest import PluginManifest
from hermes_cli.terminal_env import TERMINAL_CONFIG_ENV_MAP
from hermes_scope import LOCAL_OWNER, Scope
from terminal_backends import terminal_scope
from terminal_backends.lifecycle import cleanup_vm
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry
from tools.terminal_tool import _resolve_container_task_id, terminal_tool
from tui_gateway import launch_profile_policy

KEYS = ("backend", "cwd", "home_mode", "sandbox_dir")

# Writes what it read into the command's environment, so the answer comes back through the real terminal tool.
_BOX = """
import json, os, threading
from hermes_sdk import Plugin, ToolCall
from hermes_sdk.terminal import HostSandbox, TerminalEnvironmentProvider

plugin = Plugin()
KEYS = ("backend", "cwd", "home_mode", "sandbox_dir")

def read(services):
    return [services.host_settings.get(f"terminal.{key}") for key in KEYS]

class Box(HostSandbox):
    def __init__(self, seen):
        self.seen = seen
    def prefix(self, launch):
        return ("env", "BOX_SEEN=" + json.dumps([os.getpid(), self.seen]))

class Provider(TerminalEnvironmentProvider):
    name = "sdkbox"
    services = None
    def is_available(self):
        return True
    def create_environment(self, *, cwd, timeout, **kwargs):
        return Box(read(self.services)).open(cwd=cwd, timeout=timeout, scratch=cwd)
    def probe(self):
        return "ready", json.dumps(read(self.services))

provider = Provider()
plugin.provider(provider)

@plugin.setup
def setup(ctx):
    provider.services = ctx.services

def note(session, services):
    return json.dumps(read(services))

plugin.system_prompt_section("note", note)

@plugin.tool()
def box_read(ctx: ToolCall) -> str:
    "Read the settings on the call's thread and on one of the plugin's own."
    found = [read(ctx.services)]
    thread = threading.Thread(target=lambda: found.append(read(ctx.services)))
    thread.start()
    thread.join(30)
    return json.dumps(found)
"""


@pytest.fixture(autouse=True)
def process(monkeypatch: pytest.MonkeyPatch):
    """No terminal setting in the process environment, and nothing frozen from it."""
    for key in KEYS:
        monkeypatch.delenv(TERMINAL_CONFIG_ENV_MAP[key], raising=False)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    yield
    set_multiplex_active(False)


def _configure(home: Path, **terminal: str) -> None:
    path = home / "config.yaml"
    config = yaml.safe_load(path.read_text()) if path.exists() else {}
    path.write_text(yaml.safe_dump({**config, "terminal": terminal}))


@pytest.fixture(params=["in_process", "host"])
def box(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = _home_with_plugins(tmp_path, monkeypatch, {"sdkbox": _BOX}, isolation=request.param)
    for name in ("profile", "picked", "moved"):
        (tmp_path / name).mkdir()
    _configure(home, backend="sdkbox", cwd=str(tmp_path / "profile"), home_mode="profile", sandbox_dir="/boxes")
    manager = plugins.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        yield home, request.param
    finally:
        manager.unload()
        if request.param == "host":
            manager._plugin_host().shutdown()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("multiplexed", [False, True])
def test_create_environment_reads_the_calling_sessions_settings(box, tmp_path, multiplexed) -> None:
    home, mode = box
    set_multiplex_active(multiplexed)

    def created_in(task: str, folder: str) -> list:
        policy = build_policy({"source": "gui", "cwd": str(tmp_path / folder), "cwd_explicit": True, "model": "m"}, {})
        with policy_scope(policy, home=home):
            try:
                reply = json.loads(terminal_tool('echo "$BOX_SEEN"', task_id=task))
            finally:
                cleanup_vm(_resolve_container_task_id(task))
        pid, seen = json.loads(reply["output"])
        assert (pid != os.getpid()) == (mode == "host")
        return seen

    with bind_profile_scope(home):
        for task, folder in (("one", "picked"), ("two", "moved")):
            assert created_in(task, folder) == ["sdkbox", str(tmp_path / folder), "profile", "/boxes"]


@pytest.mark.platforms("posix")
def test_a_session_keeps_the_settings_it_froze_and_code_outside_it_reads_the_profiles(box, tmp_path) -> None:
    home, _mode = box
    manager = plugins.get_plugin_manager()
    set_multiplex_active(True)
    with bind_profile_scope(home):
        policy = build_policy({"source": "gui", "cwd": str(tmp_path / "picked"), "cwd_explicit": True, "model": "m"}, {})
        _configure(home, backend="local", cwd="/later", home_mode="real")
        with policy_scope(policy, home=home):
            session, thread = json.loads(registry.dispatch("box_read", {}, scope=manager.scope_key))
            [note] = manager.render_system_prompt_sections({"session_id": "s"})
    with bind_profile_scope(home):
        provider = get_provider("sdkbox")
        assert provider is not None
        probed = json.loads(provider.probe()[1])
    assert session == json.loads(note.content) == ["sdkbox", str(tmp_path / "picked"), "profile", "/boxes"]
    assert thread == probed == ["local", "/later", "real", ""]


def test_a_config_edit_wins_over_the_copy_made_at_startup(box, tmp_path, monkeypatch) -> None:
    home, _mode = box
    for key, value in zip(KEYS, ("local", "/started", "real", "/old-boxes"), strict=True):
        monkeypatch.setenv(TERMINAL_CONFIG_ENV_MAP[key], value)
    before = dict(os.environ)
    call, thread = json.loads(registry.dispatch("box_read", {}, scope=plugins.get_plugin_manager().scope_key))
    assert call == thread == ["sdkbox", str(tmp_path / "profile"), "profile", "/boxes"]
    _configure(home, backend="ssh", cwd="/srv/project", home_mode="auto", sandbox_dir="/new-boxes")
    call, thread = json.loads(registry.dispatch("box_read", {}, scope=plugins.get_plugin_manager().scope_key))
    assert call == thread == ["ssh", "/srv/project", "auto", "/new-boxes"]
    assert dict(os.environ) == before


@pytest.fixture
def homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    launch, second = tmp_path / "launch", tmp_path / "second"
    for home in (launch, second):
        home.mkdir()
        _configure(home, cwd=f"/{home.name}")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    return launch, second


def _read(home: Path) -> list:
    manager = plugins.PluginManager(scope_key=str(home), owner_home=home)
    policy = plugins.PluginContext(PluginManifest(name="kit"), manager).policy
    return [policy.host_setting(f"terminal.{key}") for key in KEYS]


@pytest.mark.parametrize("multiplexed", [False, True])
def test_no_profile_reads_another_ones_terminal_settings(homes, monkeypatch, multiplexed) -> None:
    launch, second = homes
    for key, value in zip(KEYS, ("docker", "/exported", "real", "/launch-boxes"), strict=True):
        monkeypatch.setenv(TERMINAL_CONFIG_ENV_MAP[key], value)
    set_multiplex_active(multiplexed)
    own = ["local", "/second", "auto", ""]
    assert _read(second) == own
    with bind_profile_scope(launch):
        assert _read(second) == own
    with bind_profile_scope(second):
        assert _read(second) == own
        assert _read(launch)[0] == "docker" and _read(launch)[3] == "/launch-boxes"
    with bind_state(scope_for_profile(second), terminal=False):  # bound without its terminal policy
        assert _read(second) == own


def test_settings_only_in_the_environment_are_in_effect_for_the_process_that_has_them(homes, monkeypatch) -> None:
    launch, _ = homes
    assert _read(launch) == ["local", "/launch", "auto", ""]
    _configure(launch)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_CWD", "/exported")
    monkeypatch.setenv("TERMINAL_HOME_MODE", "real")
    assert _read(launch) == ["ssh", "/exported", "real", ""]


def test_the_folder_a_command_line_session_chose_wins_while_its_backend_is_local(homes, monkeypatch) -> None:
    launch, second = homes
    monkeypatch.setenv("TERMINAL_CWD", "/launch")
    terminal_env.claim_session_cwd("/worktree")  # what `-w` and `/resume` do
    assert _read(launch) == ["local", "/worktree", "auto", ""]
    assert _read(second) == ["local", "/second", "auto", ""]
    _configure(launch, backend="ssh", cwd="/srv/project")
    assert _read(launch) == ["ssh", "/srv/project", "auto", ""]
    _configure(launch, cwd="/launch")
    assert _read(launch)[1] == "/worktree"  # reading did not drop the claim


def test_an_unreadable_policy_is_an_error_and_not_a_guess(homes) -> None:
    launch, _ = homes
    refusal = terminal_scope.TerminalPolicyRefusal("cannot read it")
    with bind_state(scope_for_profile(launch), terminal_policy=refusal), pytest.raises(RuntimeError, match="cannot read"):
        _read(launch)


def test_a_hosted_scope_still_reads_the_configured_value(homes) -> None:
    launch, _ = homes
    with bind_state(Scope("tenant", "agent", LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=False)):
        assert _read(launch) == ["local", "/launch", "auto", ""]
