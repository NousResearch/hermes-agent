"""Permission, unknown-size and probe-failure contracts for read_file (#162556).

An unreadable regular file is a terminal permission error naming the cause and the
remedy, with ``file_size: null`` — never a retryable sandbox fault and never a
fabricated ``file_size: 0``. A real transport failure stays retryable, and a failed
size probe after the readability precheck is terminal and never echoes stderr.
"""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import read_file_tool

pytestmark = pytest.mark.platforms("posix")


def _local_ops(tmp_path, monkeypatch, native="0"):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    return ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))


def _remote_ops(output, returncode=0):
    """External backend fake answering every command with one canned reply."""
    env = SimpleNamespace(is_local=False, uses_host_filesystem=False, env_type="ssh", cwd="/remote")
    env.execute = lambda command, cwd=None, **kw: {"output": output, "returncode": returncode}
    return ShellFileOperations(env, cwd="/remote")


def _assert_permission_error(result, path):
    assert "permission" in (result.error or "").lower(), result.error
    assert path in result.error
    assert "chmod" in result.error or "read permission" in result.error.lower(), result.error
    assert "Retry shortly" not in result.error
    assert result.not_found is False
    assert result.file_size is None
    assert result.to_dict()["file_size"] is None


def test_known_empty_and_missing_sizes(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    normal = tmp_path / "normal.txt"
    normal.write_text("abc\n", encoding="utf-8")
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")

    r_normal = json.loads(read_file_tool(str(normal), task_id="tp-normal"))
    assert r_normal["file_size"] == 4 and "1|abc" in r_normal["content"]
    r_empty = json.loads(read_file_tool(str(empty), task_id="tp-empty"))
    assert r_empty["file_size"] == 0 and "empty" in (r_empty.get("hint") or "").lower()

    missing = json.loads(read_file_tool(str(tmp_path / "ghost.txt"), task_id="tp-missing"))
    assert missing["not_found"] is True and "File not found" in missing["error"]
    assert missing["file_size"] is None


@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
def test_unreadable_regular_file_is_permission_denied(tmp_path, monkeypatch, native):
    ops = _local_ops(tmp_path, monkeypatch, native)
    secret = tmp_path / "secret.txt"
    secret.write_text("TOKEN-SENTINEL\n", encoding="utf-8")
    secret.chmod(0o000)
    try:
        if os.access(secret, os.R_OK):
            pytest.skip("this process can still read a 0000 file")
        _assert_permission_error(ops.read_file(str(secret)), str(secret))
        _assert_permission_error(ops.read_file_raw(str(secret)), str(secret))
        _assert_permission_error(ops.read_file_bytes(str(secret)), str(secret))
        payload = json.loads(read_file_tool(str(secret), task_id=f"tp-{native}"))
        assert "permission" in payload["error"].lower()
        assert "Retry shortly" not in payload["error"]
        assert payload["not_found"] is False and payload["file_size"] is None
    finally:
        secret.chmod(0o600)


def test_permission_denied_on_remote_backend():
    ops = _remote_ops("__hermes_permission_denied__\n")
    _assert_permission_error(ops.read_file("/remote/locked.txt"), "/remote/locked.txt")


@pytest.mark.parametrize("wc_body", [
    "echo 'SECRET-STDERR-9f3a' >&2\nexit 1\n",
    "if [ \"$1\" = \"-c\" ]; then echo 0; exit 1; fi\nexec /usr/bin/wc \"$@\"\n",
], ids=["wc-fails", "wc-c-prints-zero-then-fails"])
def test_size_probe_failure_after_readability_check_hides_stderr(tmp_path, wc_body):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    wc = fake_bin / "wc"
    wc.write_text("#!/bin/sh\n" + wc_body, encoding="utf-8")
    wc.chmod(0o755)
    target = tmp_path / "readable.txt"
    target.write_text("hello\n", encoding="utf-8")

    env = SimpleNamespace(is_local=False, uses_host_filesystem=False, env_type="ssh", cwd=str(tmp_path))

    def execute(command, cwd=None, **kw):
        proc = subprocess.run(
            ["bash", "-c", command], cwd=cwd or str(tmp_path), capture_output=True, text=True,
            env={**os.environ, "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
            check=False, timeout=10)
        return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}

    env.execute = execute
    result = ShellFileOperations(env, cwd=str(tmp_path)).read_file(str(target))
    error = result.error or ""
    assert "could not determine the size" in error, error
    assert "SECRET-STDERR-9f3a" not in error
    assert "Retry shortly" not in error
    assert "Terminal environment unavailable" not in error
    assert result.file_size is None and result.to_dict()["file_size"] is None


def test_invalid_size_is_unknown_not_empty():
    ops = _remote_ops("not-a-number\n")
    result = ops.read_file("/remote/a.txt")
    assert result.error is None and result.file_size is None
    assert "empty" not in (result.hint or "").lower()
    assert result.to_dict()["file_size"] is None


def test_real_unavailable_environment_keeps_retryable_message():
    ops = _remote_ops("connection lost\n", returncode=255)
    result = ops.read_file("/remote/a.txt")
    assert "Terminal environment unavailable" in (result.error or "")
    assert "Retry shortly" in result.error
    assert "permission" not in result.error.lower()
    assert result.file_size is None


def test_non_regular_path_still_reports_not_regular(tmp_path, monkeypatch):
    ops = _local_ops(tmp_path, monkeypatch)
    result = ops.read_file(str(tmp_path))
    assert "not a regular file" in (result.error or "")
    assert result.file_size is None
