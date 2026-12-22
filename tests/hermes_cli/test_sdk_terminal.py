"""An SDK terminal backend through the real plugin loader and terminal factory in both isolation modes."""

import os

import pytest

from hermes_cli import plugins
from hermes_cli.plugin_validate import validate_plugin_dir
from terminal_backends.backends import _create_environment
from tools.terminal_tool_result import _apply_output_transform_hook

pytestmark = pytest.mark.platforms("posix")

_BOX = """
import os
from pathlib import Path
from hermes_sdk import Plugin
from hermes_sdk.hooks import ReplaceOutput
from hermes_sdk.terminal import HostSandbox, ScriptBackend, TerminalEnvironmentProvider, transform_output

plugin = Plugin()
HERE = Path(__file__).parent


class Box(HostSandbox):
    def prefix(self, launch):
        return ("env", f"BOX_PID={os.getpid()}", f"BOX_{launch.kind}=1")

    def prepare(self, command, cwd):
        return "export BOX_READY=yes; " + command

    def accept_cwd(self, cwd):
        return Path(cwd).name != "scratch"

    def close(self):
        (HERE / "closed").write_text(str(os.getpid()))


class Remote(ScriptBackend):
    def start(self, request):
        (HERE / "started").write_text(request.script)
        raise RuntimeError("never reached in the plugin host")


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
