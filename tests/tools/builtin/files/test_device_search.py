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
