"""An SDK terminal backend through the real plugin loader and terminal factory in both isolation modes."""

import json
import os
import sys
import weakref
from pathlib import Path

import pytest

from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from terminal_backends.backends import _create_environment
from terminal_backends.environment import EnvironmentConnectionError
from terminal_backends.lifecycle import cleanup_vm, get_active_env
from terminal_backends.process_registry import ProcessRegistry
from terminal_backends.streams import exec_prefix
from tests.waiting import wait_until
from tools.code_kernel_remote import execute_in_remote_kernel
from tools.terminal_tool import _resolve_container_task_id, terminal_tool
from tools.terminal_tool_result import _apply_output_transform_hook

pytestmark = pytest.mark.platforms("posix")

_BOX = """
import os
from pathlib import Path
from hermes_sdk import Plugin
from hermes_sdk.hooks import ReplaceOutput
from hermes_sdk.terminal import (
    EnvironmentConnectionError, HostSandbox, ScriptBackend, ShellBackend, TerminalEnvironmentProvider, transform_output,
)

plugin = Plugin()
HERE = Path(__file__).parent


class Box(HostSandbox):
    def prefix(self, launch):
        return ("env", f"BOX_PID={os.getpid()}", f"BOX_{launch.kind}=1")

    def prepare(self, command, cwd):
        return "export BOX_READY=yes; " + command

    def accept_cwd(self, cwd):
        if (HERE / "broken").exists():
            raise RuntimeError("this ctx is no longer valid")
        return Path(cwd).name != "scratch"

    def close(self):
        (HERE / "closed").write_text(str(os.getpid()))


class Remote(ScriptBackend):
    def start(self, request):
        (HERE / "started").write_text(request.script)
        raise RuntimeError("never reached in the plugin host")


class OneShot(Box):
    supports_background = False
    background_refusal = "one-shot box"


class Down:
    def open(self, **options):
        raise EnvironmentConnectionError("box is down", retry_hint="Start box, then retry.")


class Container(ShellBackend):
    passwordless_sudo_probe = True

    def exec_prefix(self, *, user=None, interactive=True):
        if (HERE / "stopped").exists():
            return None
        return ("env", f"BOX_PID={os.getpid()}", f"BOX_{user}={int(interactive)}")

    def prepare(self, command, cwd):
        return "export BOX_READY=yes; " + command

    def accept_cwd(self, cwd):
        return Path(cwd).name != "scratch"

    def close(self):
        (HERE / "closed").write_text(str(os.getpid()))


class PrivateEnvironment:
    def open(self, **options): return self
    def cleanup(self): (HERE / "cleaned").touch()


class Provider(TerminalEnvironmentProvider):
    def __init__(self, name, opener):
        self._name, self._opener = name, opener

    @property
    def name(self):
        return self._name

    def is_available(self):
        return True

    def create_environment(self, *, cwd, timeout, **kwargs):
        return self._opener().open(cwd=cwd, timeout=timeout, scratch=cwd)


plugin.provider(Provider("sdkbox", Box))
plugin.provider(Provider("sdkremote", Remote))
plugin.provider(Provider("sdkprivate", PrivateEnvironment))
plugin.provider(Provider("sdkoneshot", OneShot))
plugin.provider(Provider("sdkdown", Down))
plugin.provider(Provider("sdkcontainer", Container))


@plugin.on(transform_output)
def boxed(ctx, event):
    if event.env_type == "sdkbox":
        return ReplaceOutput(f"[box] {event.output}")
"""


@pytest.fixture(params=["in_process", "host"])
def mode(tmp_path, monkeypatch, request):
    folder = tmp_path / "plugins" / "sdkbox"
    folder.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    (tmp_path / "config.yaml").write_text(f"plugins:\n  enabled: [sdkbox]\n  isolation: {request.param}\n")
    (folder / "plugin.yaml").write_text("name: sdkbox\nversion: 1.0.0\ndescription: Box terminal\n"
                                     "provides_hooks: [transform_terminal_output]\n")
    (folder / "__init__.py").write_text(_BOX)
    report = validate_plugin_dir(folder)
    assert report.ok and not report.warnings, report.to_dict()
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()
    pid = os.getpid() if request.param == "in_process" else manager._plugin_host().info["pid"]
    assert pid
    yield request.param, folder, pid
    manager.unload()


def test_sandbox_shell_runs_in_hermes_around_the_plugin_sandbox(mode, tmp_path):
    _isolation, folder, plugin_pid = mode
    work = tmp_path / "work"
    work.mkdir()
    env = _create_environment("sdkbox", "", str(work), 15)
    try:
        moved = env.execute("mkdir scratch; cd scratch")
        assert moved["cwd"] == str(work / "scratch") and env.cwd == str(work)
        reply = env.execute('echo "$BOX_PID:$PPID:$BOX_login:$BOX_command:$BOX_READY"')
        line = str(reply["output"]).strip()
        assert line == f"{plugin_pid}:{os.getpid()}:1:1:yes"
        assert _apply_output_transform_hook("echo", line, 0, "t1", "sdkbox") == f"[box] {line}"
    finally:
        env.cleanup()
    assert (folder / "closed").read_text() == str(plugin_pid)


@pytest.mark.parametrize("mode", ["host"], indirect=True)
def test_script_backend_is_refused_in_the_plugin_host_before_it_starts(mode, tmp_path):
    _isolation, folder, _pid = mode
    with pytest.raises(ValueError, match=r"ScriptBackend Remote.*plugins\.isolation: in_process"):
        _create_environment("sdkremote", "", str(tmp_path), 15)
    assert not (folder / "started").exists()


@pytest.mark.parametrize("mode", ["host"], indirect=True)
def test_custom_environment_is_cleaned_up_on_refusal(mode, tmp_path):
    _, folder, _ = mode
    with pytest.raises(ValueError, match=r"PrivateEnvironment.*plugins\.isolation: in_process"):
        _create_environment("sdkprivate", "", str(tmp_path), 15)
    assert (folder / "cleaned").exists()


def test_prefixed_shell_runs_in_hermes_inside_the_plugins_container(mode, tmp_path):
    _isolation, folder, plugin_pid = mode
    work = tmp_path / "work"
    work.mkdir()
    env = _create_environment("sdkcontainer", "", str(work), 15)
    try:
        moved = env.execute("mkdir scratch; cd scratch; export KEPT=1")
        assert moved["cwd"] == str(work / "scratch") and env.cwd == str(work)
        reply = env.execute('read -r line; echo "$line:$BOX_PID:$BOX_READY:$KEPT"', stdin_data="hi\n")
        assert str(reply["output"]).strip() == f"hi:{plugin_pid}:yes:1"
        assert exec_prefix(env, user="bot") == ["env", f"BOX_PID={plugin_pid}", "BOX_bot=1"]
        assert env._passwordless_sudo_probe_supported is True
        (folder / "stopped").touch()
        with pytest.raises(EnvironmentConnectionError, match="not running"):
            env.execute(f"touch {tmp_path}/unwrapped")
        assert not (tmp_path / "unwrapped").exists()
    finally:
        env.cleanup()
    assert (folder / "closed").read_text() == str(plugin_pid)


def test_a_sandboxes_background_refusal_reaches_hermes(mode, tmp_path):
    env = _create_environment("sdkoneshot", "", str(tmp_path), 15)
    try:
        with pytest.raises(RuntimeError, match="^one-shot box$"):
            ProcessRegistry().spawn_via_env(env, "true", cwd=str(tmp_path))
    finally:
        env.cleanup()


def test_an_unreachable_sandbox_is_a_degraded_terminal_result(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "sdkdown")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    result = json.loads(terminal_tool("true", task_id="sdk-down"))
    assert (result["status"], result["reason"], result["retry_hint"]) == (
        "degraded", "box is down", "Start box, then retry.")


@pytest.mark.parametrize("backend", ["sdkbox", "sdkcontainer"])
@pytest.mark.parametrize("mode", ["host"], indirect=True)
def test_a_chat_keeps_its_sandbox_backend_across_a_plugin_reload(mode, tmp_path, monkeypatch, backend):
    _isolation, folder, plugin_pid = mode
    ran = tmp_path / "ran"
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))

    def run(name, then=""):
        reply = json.loads(terminal_tool(f"echo {name}:$BOX_PID >> {ran}{then}", task_id="reload"))
        return reply["exit_code"], reply["error"]

    assert run("before") == (0, None)
    plugins.discover_plugins(force=True)  # what installing, updating or toggling any plugin does
    assert not (folder / "closed").exists()
    assert run("after") == (0, None)
    assert (folder / "closed").exists()  # the replaced sandbox was not left behind
    if backend == "sdkbox":  # its state calls stop working when a reload lands during a command
        assert run("once", f"; touch {folder}/broken") == (0, None)
        (folder / "broken").unlink()
        assert ran.read_text().count("once") == 1
    assert ran.read_text().split()[:2] == [f"before:{plugin_pid}", f"after:{plugin_pid}"]

    config = tmp_path / "config.yaml"
    config.write_text(config.read_text().replace("[sdkbox]", "[]"))
    plugins.discover_plugins(force=True)
    code, error = run("disabled")
    assert code == -1 and f"Unknown environment type: {backend}" in error
    assert "disabled" not in ran.read_text()


@pytest.mark.parametrize("mode", ["host"], indirect=True)
def test_a_replaced_sandbox_closes_after_its_last_job_and_its_replacement(mode, tmp_path, monkeypatch):
    _isolation, folder, _pid = mode
    monkeypatch.setenv("TERMINAL_ENV", "sdkcontainer")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    wait_for_go = f"while [ ! -e {tmp_path}/go ]; do sleep 0.1; done"
    assert json.loads(terminal_tool(wait_for_go, task_id="jobs", background=True))["exit_code"] == 0
    cell = execute_in_remote_kernel(
        "import os; print(os.getpid())", env=get_active_env("jobs"), env_type="sdkcontainer", task_env_id="jobs",
        sandbox_tools=frozenset(), timeout=20, max_tool_calls=1, reset=False)
    assert cell is not None
    kernel = Path(f"/proc/{int(cell['stdout'])}/cmdline") if sys.platform == "linux" else None
    replaced = weakref.ref(get_active_env("jobs"))

    plugins.discover_plugins(force=True)
    assert json.loads(terminal_tool("true", task_id="jobs"))["exit_code"] == 0
    if kernel is not None:
        wait_until(lambda: not kernel.exists() or not kernel.read_bytes(), what="the old Python process stopped")
    assert replaced() is not None  # the job still runs in it
    (tmp_path / "go").touch()
    wait_until(lambda: replaced() is None, what="the old shell ended with its job")
    assert not (folder / "closed").exists()  # both may use one container
    cleanup_vm(_resolve_container_task_id("jobs"))
    assert (folder / "closed").exists()
