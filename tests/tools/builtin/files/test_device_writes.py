"""``device="user"`` writes are judged by the user's computer, not by this host's HERMES_WRITE_SAFE_ROOT."""

import json
import subprocess
from unittest.mock import Mock

import pytest

from agent.file_safety import get_write_denied_error, write_approval_key
from terminal_backends.device import DeviceEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import _write_file_preview, patch_tool, write_file_tool
from tools.terminal_tool import record_session_cwd, register_task_env_overrides
from tools.user_device.binding import register_env_route

HOME = "/Users/ana"
CREDENTIAL = "protected system/credential file"


@pytest.fixture
def safe_root(tmp_path, monkeypatch):
    root = tmp_path / "opt-data"
    root.mkdir()
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(root))
    return root


def _device_route(monkeypatch, home):
    """A device whose shell is a real one, so an allowed write lands on disk."""
    def execute(self, command, cwd=None, stdin_data=None, **_):
        done = subprocess.run(["bash", "-c", command], input=(stdin_data or "").encode(), cwd=home or None,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        return {"output": done.stdout.decode(), "returncode": done.returncode}

    monkeypatch.setattr(DeviceEnvironment, "init_session", lambda self: None)
    monkeypatch.setattr(DeviceEnvironment, "execute", execute)
    return Mock(descriptor={"os": "macos", "home": home, "cwd": home, "device_id": "mac"})


def _device_ops(monkeypatch, home):
    return ShellFileOperations(DeviceEnvironment(_device_route(monkeypatch, home), cwd="", timeout=30))


def test_device_write_edit_and_delete_ignore_the_hosts_safe_root(safe_root, tmp_path, monkeypatch):
    home = tmp_path / "ana"
    home.mkdir()
    ops, note = _device_ops(monkeypatch, str(home)), home / "note.txt"
    assert not ops.write_file(str(note), "one\n").error
    assert not ops.patch_replace(str(note), "one", "two").error
    assert note.read_text() == "two\n"
    assert not ops.delete_file(str(note)).error
    assert not note.exists()


def test_device_credentials_stay_denied(safe_root, tmp_path, monkeypatch):
    home = tmp_path / "ana"
    (home / ".ssh").mkdir(parents=True)
    ops, key = _device_ops(monkeypatch, str(home)), home / ".ssh" / "authorized_keys"
    patch = f"*** Begin Patch\n*** Add File: {key}\n+x\n*** End Patch"
    assert CREDENTIAL in ops.write_file(str(key), "x").error
    assert CREDENTIAL in ops.patch_v4a(patch).error
    assert CREDENTIAL in ops.move_file(str(home / "x"), str(key)).error
    assert not key.exists()


@pytest.mark.parametrize("root", ["/opt/data", ""])
def test_relative_patch_headers_are_judged_in_the_device_directory(root, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", root)
    (tmp_path / ".ssh").mkdir()
    key, old = tmp_path / ".ssh" / "authorized_keys", tmp_path / "old.txt"
    key.write_text("mine\n")
    old.write_text("a\n")
    task = f"user-device:mac:{tmp_path}"
    register_env_route(task, _device_route(monkeypatch, str(tmp_path)))
    register_task_env_overrides(task, {"env_type": "device"})
    record_session_cwd(task, str(tmp_path))

    def patch(body):
        return json.loads(patch_tool(patch=f"*** Begin Patch\n{body}\n*** End Patch", task_id=task)).get("error")

    for body in ("*** Add File: .ssh/id_rsa\n+x", "*** Update File: .ssh/authorized_keys\n@@\n-mine\n+x",
                 "*** Delete File: .ssh/authorized_keys", "*** Move File: old.txt -> .ssh/id_rsa"):
        assert CREDENTIAL in patch(body), body
    assert key.read_text() == "mine\n"
    assert [p.name for p in key.parent.iterdir()] == ["authorized_keys"]

    assert not patch("*** Add File: note.txt\n+one")
    assert not patch("*** Update File: note.txt\n@@\n-one\n+two")
    assert not patch("*** Move File: note.txt -> kept.txt")
    assert not patch("*** Delete File: old.txt")
    assert (tmp_path / "kept.txt").read_text().strip() == "two"
    assert not old.exists()


@pytest.mark.parametrize("path", [
    f"{HOME}/.ssh/id_rsa", f"{HOME}/.SSH/id_rsa", f"{HOME}/x/../.aws/credentials", f"{HOME}/.config/gh/hosts.yml",
    f"{HOME}/.netrc", f"{HOME}/.ssh"])
def test_device_home_credential_spellings(safe_root, path):
    assert CREDENTIAL in get_write_denied_error(path, device_home=HOME)


def test_device_startup_files_ask_and_lookalikes_do_not(safe_root):
    assert write_approval_key(f"{HOME}/.zshrc", device_home=HOME) == "shell_rc_write"
    assert write_approval_key(f"{HOME}/.ssh/config", device_home=HOME) == "ssh_config_write"
    for path in (f"{HOME}/.sshx/a", f"{HOME}/repo/.npmrc", f"{HOME}/Desktop/a.txt"):
        assert write_approval_key(path, device_home=HOME) is None
        assert get_write_denied_error(path, device_home=HOME) is None


def test_safe_root_still_holds_off_the_device(safe_root, tmp_path, monkeypatch):
    outside = str(tmp_path / "outside.txt")
    assert "HERMES_WRITE_SAFE_ROOT" in get_write_denied_error(outside)
    assert "HERMES_WRITE_SAFE_ROOT" in json.loads(write_file_tool(outside, "x"))["error"]
    # Without a home from the app, or for a relative path, credentials could not be recognised.
    assert "HERMES_WRITE_SAFE_ROOT" in _device_ops(monkeypatch, "").write_file(outside, "x").error
    assert "HERMES_WRITE_SAFE_ROOT" in get_write_denied_error("notes.txt", device_home=HOME)
    assert not (tmp_path / "outside.txt").exists()


def test_device_task_without_a_connection_writes_nowhere(safe_root, tmp_path):
    task, target = "user-device:gone:default", tmp_path / "note.txt"
    register_task_env_overrides(task, {"env_type": "device"})
    assert json.loads(write_file_tool(str(target), "x", task_id=task))["error"]
    assert not target.exists()


def test_device_startup_file_is_refused_without_a_person(safe_root, monkeypatch):
    task = "user-device:mac:default"
    route = Mock(descriptor={"os": "macos", "home": HOME, "cwd": HOME, "device_id": "mac"})
    register_env_route(task, route)
    register_task_env_overrides(task, {"env_type": "device"})
    assert "shell startup" in json.loads(write_file_tool("~/.zshrc", "x", task_id=task))["error"]
    route.request.assert_not_called()


def test_device_startup_file_prompt_shows_only_the_changed_lines(safe_root, tmp_path, monkeypatch):
    """The prompt reads the file on the user's computer, and never shows a neighbour that may hold a password."""
    rc, task = tmp_path / ".zshrc", f"user-device:mac:{tmp_path}"
    rc.write_text("alias db='mysql -phunter2'\nalias a=1\n")
    register_env_route(task, _device_route(monkeypatch, str(tmp_path)))
    register_task_env_overrides(task, {"env_type": "device"})
    text, _ = _write_file_preview(str(rc), rc.read_text().replace("a=1", "a=2"), task)()
    assert "-alias a=1" in text
    assert "+alias a=2" in text
    assert "hunter2" not in text
