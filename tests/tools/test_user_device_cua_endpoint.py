"""Driver endpoints follow the remote device OS, not the agent host (#166200)."""
import json
import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.computer_use import cua_backend_device as device


@pytest.mark.parametrize("os_name", ["windows", "linux"])
def test_device_driver_endpoint(monkeypatch, os_name):
    temp = "/c/Users/Test User/Temp" if os_name == "windows" else "/tmp"
    route = SimpleNamespace(descriptor={"os": os_name, "temp_dir": temp})
    monkeypatch.setattr(device, "env_route_for_task", lambda _: route)
    session = device.device_backend("test-device", "standard")._session
    endpoint = shlex.split(session._driver("status"))[-1]
    if os_name == "windows":
        assert endpoint.startswith("//./pipe/hcua-")
    else:
        assert endpoint.startswith(temp + "/hcua-") and endpoint.endswith(".sock")
    assert shlex.split(session._heartbeat)[0].startswith(temp + "/hcua-")


def test_capture_in_device_temp_directory():
    env = Mock()
    temp = "/c/Users/Test User/Temp"
    session = device._DeviceCuaSession(lambda: env, temp, "standard", windows=True)

    files = []

    def run(script, **kwargs):
        assert kwargs["cwd"] == temp
        if "get_window_state" not in script:
            return {}
        args = shlex.split(script)
        shot = json.loads(args[args.index("get_window_state") + 1])["screenshot_out_file"]
        assert "/" not in shot  # the native driver cannot resolve Git Bash's /c/ paths inside JSON
        files.append(shot)
        return {"output": json.dumps({"screenshot_file_path": "\\\\?\\C:\\Temp\\" + shot})}

    env.execute.side_effect = run
    env.fetch_file.side_effect = lambda remote, local, **kw: local.write_bytes(b"png")
    assert session._call_tool_via_cli("get_window_state", {}, 10)["images"]
    filename, = files
    assert env.fetch_file.call_args.args[0] == f"{temp}/{filename}"


def _sockets(script):
    args = shlex.split(script.replace(";", " ; "))
    return [args[i + 1] for i, arg in enumerate(args) if arg == "--socket"]


def test_windows_capture_and_click_share_one_pipe():
    env = Mock()
    session = device._DeviceCuaSession(lambda: env, "/c/Users/Test User/Temp", "standard", windows=True)
    scripts = []

    def run(script, **kwargs):
        scripts.append(script)
        if "get_window_state" in script:
            return {"output": json.dumps({"windows": []})}
        return {"returncode": 0, "output": json.dumps({"ok": True})}

    env.execute.side_effect = run
    env.fetch_file.side_effect = lambda remote, local, **kw: local.write_bytes(b"png")
    session.start()
    session.call_tool("get_window_state", {"pid": 1, "window_id": 2})
    session.call_tool("click", {"pid": 1, "x": 3, "y": 4})
    expected_pipe = session._socket
    assert expected_pipe.startswith("//./pipe/hcua-")
    capture = [s for s in scripts if "get_window_state" in s]
    click = [s for s in scripts if " click " in s]
    assert capture and click
    for script in capture + click:
        assert _sockets(script) == [expected_pipe]


def test_backend_defaults_to_a_unix_socket():
    session = device.DeviceCuaBackend(Mock, "/tmp")._session
    assert shlex.split(session._driver("status"))[-1].endswith(".sock")


@pytest.mark.parametrize("windows,supports_delay,override,expected", [
    (True, True, {}, {"delay_ms": 20}),
    (True, True, {"delay_ms": 0}, {"delay_ms": 0}),
    (True, False, {}, {}),
    (False, True, {}, {}),
])
def test_device_typing_paces_windows_input_in_one_call(windows, supports_delay, override, expected):
    env = Mock()
    env.execute.return_value = {"returncode": 0, "output": '{"ok": true}'}
    session = device._DeviceCuaSession(lambda: env, "/tmp", "standard", windows=windows)
    properties = {"delay_ms": {"type": "integer"}} if supports_delay else {}
    session._record_tool_list([SimpleNamespace(name="type_text", inputSchema={"properties": properties})])
    # 51 UTF-16 units need just over one extra second at 20 ms per unit.
    text = "ğ" * 49 + "🌍"
    args = {"text": text, **override}
    session._call_tool_via_cli("type_text", args, 30)

    env.execute.assert_called_once()
    command = shlex.split(env.execute.call_args.args[0])
    assert json.loads(command[command.index("type_text") + 1]) == {"text": text, **expected}
    assert env.execute.call_args.kwargs["timeout"] == (32 if expected.get("delay_ms") else 30)
    assert args == {"text": text, **override}
