"""The Desktop descriptor, not the gateway host, determines native rg paths."""

import shlex
from unittest.mock import Mock

import pytest

from terminal_backends.device import DeviceEnvironment
from tools.builtin.files.operations import ShellFileOperations


@pytest.mark.parametrize(
    "device_os, root", [("windows", "C:/Users/A B"), ("linux", "/c/Users/A B")]
)
def test_device_search_passes_native_root_only_to_rg(monkeypatch, device_os, root):
    cwd = "/c/Users/A B"
    route = Mock(descriptor={"os": device_os, "cwd": cwd})
    monkeypatch.setattr(DeviceEnvironment, "init_session", lambda self: None)
    env = DeviceEnvironment(route, cwd="", timeout=30)
    commands = []

    def execute(command, **kwargs):
        commands.append(command)
        if "command -v rg" in command:
            return {"output": "/c/bin/rg.exe"}
        if "--line-number" in command:
            return {"output": f"{root}/a.txt:1:needle"}
        return {"output": "exists"}

    monkeypatch.setattr(env, "execute", execute)
    result = ShellFileOperations(env).search(pattern="/c/needle", path=env.cwd)
    assert not result.error
    assert cwd in shlex.split(commands[0])
    argv = shlex.split(next(cmd for cmd in commands if "--line-number" in cmd))
    start = argv.index("-e")
    assert argv[start : start + 4] == ["-e", "/c/needle", "--", root]


@pytest.mark.parametrize("target", ["content", "files"])
def test_device_search_falls_back_when_injected_rg_function_disappears(monkeypatch, target):
    """Per-command shell wrappers (e.g. Hermes Light's optional ripgrep) make
    ``command -v rg`` return bare ``rg`` rather than a path. Removing the wrapper
    mid-session must fall back to grep/find instead of failing on a cached ``rg``."""
    route = Mock(descriptor={"os": "linux", "cwd": "/work"})
    monkeypatch.setattr(DeviceEnvironment, "init_session", lambda self: None)
    env = DeviceEnvironment(route, cwd="", timeout=30)
    rg_enabled = {"value": False}
    engines_used = []

    def execute(command, **kwargs):
        if "command -v rg" in command:
            return {"output": "rg\n", "returncode": 0} if rg_enabled["value"] else {"output": "", "returncode": 1}
        if "command -v grep" in command or "command -v find" in command:
            return {"output": "yes\n", "returncode": 0}
        if command.startswith("test -e "):
            return {"output": "exists\n", "returncode": 0}
        if "--line-number" in command:
            if not rg_enabled["value"]:
                return {"output": "rg: command not found\n", "returncode": 127}
            engines_used.append("rg")
            return {"output": "/work/a.txt:1:needle\n", "returncode": 0}
        if "--files" in command and "rg" in command:
            if not rg_enabled["value"]:
                return {"output": "rg: command not found\n", "returncode": 127}
            engines_used.append("rg")
            return {"output": "/work/a.txt\n", "returncode": 0}
        if command.startswith("set -o pipefail; grep "):
            engines_used.append("grep")
            return {"output": "/work/a.txt:1:needle\n", "returncode": 0}
        if command.startswith("set -o pipefail; find "):
            engines_used.append("find")
            return {"output": "/work/a.txt\n", "returncode": 0}
        return {"output": "", "returncode": 0}

    monkeypatch.setattr(env, "execute", execute)
    ops = ShellFileOperations(env)
    pattern = "needle" if target == "content" else "*.txt"
    fallback = "grep" if target == "content" else "find"

    for enabled, expected_engine in [(False, fallback), (True, "rg"), (False, fallback), (True, "rg")]:
        rg_enabled["value"] = enabled
        result = ops.search(pattern=pattern, path="/work", target=target)
        assert not result.error, (target, enabled, result.error)
        assert (result.matches if target == "content" else result.files), (target, enabled, result)
        assert engines_used[-1] == expected_engine


def test_device_search_still_caches_resolved_rg_path(monkeypatch):
    route = Mock(descriptor={"os": "linux", "cwd": "/work"})
    monkeypatch.setattr(DeviceEnvironment, "init_session", lambda self: None)
    env = DeviceEnvironment(route, cwd="", timeout=30)
    probes = 0

    def execute(command, **kwargs):
        nonlocal probes
        if "command -v rg" in command:
            probes += 1
            return {"output": "/usr/bin/rg\n", "returncode": 0}
        return {"output": "", "returncode": 0}

    monkeypatch.setattr(env, "execute", execute)
    ops = ShellFileOperations(env)
    assert ops.shell.resolve_command("rg") == "/usr/bin/rg"
    assert ops.shell.resolve_command("rg") == "/usr/bin/rg"
    assert probes == 1
