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
