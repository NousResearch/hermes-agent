"""Driver endpoints follow the remote device OS, not the agent host (#166200)."""
import json
import shlex
import subprocess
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


def _start_script(**kwargs):
    env = Mock()
    env.execute.return_value = {"returncode": 0, "output": ""}
    device._DeviceCuaSession(lambda: env, "/tmp", "standard", **kwargs).start()
    return env.execute.call_args_list[0].args[0]


def test_mac_daemon_is_launched_as_the_app_that_holds_the_grants(monkeypatch):
    route = SimpleNamespace(descriptor={"os": "macos", "temp_dir": "/tmp"})
    monkeypatch.setattr(device, "env_route_for_task", lambda _: route)
    assert device.device_backend("test-device", "standard")._session._macos
    assert '/usr/bin/open -n -g -a "$app" --args serve ' in _start_script(macos=True)
    assert "/usr/bin/open" not in _start_script()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("layout", ["beside", "inside"])
@pytest.mark.parametrize("identifier, team, accepted", [
    ("com.trycua.driver", "YCK386LBJ7", True),
    ("com.trycua.driver.evil", "YCK386LBJ7", False),
    ("com.trycua.driver", "AAAAAAAAAA", False),
    ("com.trycua.driver", "not set", False),
])
def test_mac_bundle_is_resolved_and_verified_before_launch(tmp_path, layout, identifier, team, accepted):
    app = tmp_path / "pkg dir" / "CuaDriver.app"
    inside = app / "Contents" / "MacOS"
    inside.mkdir(parents=True)
    driver = (inside if layout == "inside" else app.parent) / "cua-driver"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    codesign = bin_dir / "codesign"
    codesign.write_text(f"#!/bin/sh\nprintf 'Identifier={identifier}\\nTeamIdentifier={team}\\n' >&2\n")
    driver.write_text("#!/bin/sh\n")
    for tool in (codesign, driver):
        tool.chmod(0o755)
    (bin_dir / "cua-driver").symlink_to(driver)
    done = subprocess.run(["sh", "-c", device._MAC_APP + 'echo "app=$app"'], check=False, capture_output=True, text=True,
                          env={"PATH": f"{bin_dir}:/usr/bin:/bin"}, timeout=30)
    assert (done.returncode == 0) is accepted
    assert (f"app={app.resolve()}" in done.stdout) is accepted
