"""Tests for fail-closed post-write hash verification in write_file (#52400)."""

import hashlib
import json
from unittest.mock import MagicMock, patch as mock_patch

import pytest

from tools.builtin.files.models import LintResult
from tools.builtin.files.operations import ExecuteResult, ShellFileOperations
from tools.builtin.files.tool import write_file_tool


@pytest.fixture
def mock_env():
    env = MagicMock()
    env.cwd = "/tmp/test"
    env.execute.return_value = {"output": "", "returncode": 0}
    return env


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return tmp_path


class TestWriteFilePostWriteVerification:
    """Fail-closed post-write hash verification for write_file (#52267)."""

    @staticmethod
    def _ops(mock_env, monkeypatch):
        ops = ShellFileOperations(mock_env)
        monkeypatch.setattr(ops, "_probe_write_target", lambda path, pre, want: (False, pre, None))
        monkeypatch.setattr(
            ops, "_atomic_write",
            lambda path, content: ExecuteResult(stdout="", exit_code=0))

        monkeypatch.setattr(ops.linter, "delta", lambda *a, **k: LintResult(skipped=True))
        monkeypatch.setattr(ops.linter, "lsp_diagnostics", lambda *a, **k: "")
        monkeypatch.setattr(ops, "_native_read_enabled", lambda: False)
        return ops

    def test_write_file_fails_when_hash_unavailable(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        monkeypatch.setattr(
            ops, "_exec",
            lambda command, **kwargs: ExecuteResult(stdout="", exit_code=1))
        result = ops.write_file("/tmp/test/out.txt", "hello\n")
        assert result.error is not None, f"expected fail-closed, got {result}"
        assert "verification failed" in result.error.lower()
        assert "could not be read" in result.error.lower()
        assert "no file was confirmed" in result.error.lower()
        assert result.bytes_written == 0

    def test_write_file_fails_when_hash_raises(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)

        def boom(command, **kwargs):
            raise RuntimeError("no hash binary")

        monkeypatch.setattr(ops, "_exec", boom)
        result = ops.write_file("/tmp/test/out.txt", "hello\n")
        assert result.error is not None
        assert "could not be hashed" in result.error.lower()
        assert "no hash binary" in result.error

    def test_write_file_fails_when_hash_mismatches(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        bad = hashlib.sha256(b"other\n").hexdigest()
        monkeypatch.setattr(
            ops, "_exec",
            lambda command, **kwargs: ExecuteResult(
                stdout=f"{bad}  /tmp/test/out.txt\n", exit_code=0))
        result = ops.write_file("/tmp/test/out.txt", "hello\n")
        assert result.error is not None
        assert "verification failed" in result.error.lower()
        assert "did not persist" in result.error.lower()

    def test_write_file_ok_when_hash_matches(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        content = "hello\n"
        good = hashlib.sha256(content.encode()).hexdigest()
        monkeypatch.setattr(
            ops, "_exec",
            lambda command, **kwargs: ExecuteResult(
                stdout=f"{good}  /tmp/test/out.txt\n", exit_code=0))
        result = ops.write_file("/tmp/test/out.txt", content)
        assert result.error is None, result.error
        assert result.verified is True
        assert result.bytes_written == len(content.encode())

    def test_native_hash_match_skips_shell(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        content = "hello\n"
        good = hashlib.sha256(content.encode()).hexdigest()
        monkeypatch.setattr(ops, "_native_read_enabled", lambda: True)
        monkeypatch.setattr("tools.builtin.files.operations._native_io.sha256_of", lambda path: good)

        def boom(command, **kwargs):
            raise AssertionError("shell hash must not run when native hash succeeds")

        monkeypatch.setattr(ops, "_exec", boom)
        result = ops.write_file("/tmp/test/out.txt", content)
        assert result.error is None, result.error
        assert result.verified is True

    def test_native_none_falls_back_to_shell_hash(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        content = "hello\n"
        good = hashlib.sha256(content.encode()).hexdigest()
        monkeypatch.setattr(ops, "_native_read_enabled", lambda: True)
        monkeypatch.setattr("tools.builtin.files.operations._native_io.sha256_of", lambda path: None)
        monkeypatch.setattr(
            ops, "_exec",
            lambda command, **kwargs: ExecuteResult(stdout=f"{good}  p\n", exit_code=0))
        result = ops.write_file("/tmp/test/out.txt", content)
        assert result.error is None, result.error
        assert result.verified is True

    def test_native_none_and_shell_miss_fails_closed(self, mock_env, monkeypatch):
        ops = self._ops(mock_env, monkeypatch)
        monkeypatch.setattr(ops, "_native_read_enabled", lambda: True)
        monkeypatch.setattr("tools.builtin.files.operations._native_io.sha256_of", lambda path: None)
        monkeypatch.setattr(
            ops, "_exec",
            lambda command, **kwargs: ExecuteResult(stdout="", exit_code=1))
        result = ops.write_file("/tmp/test/out.txt", "hello\n")
        assert result.error is not None
        assert "could not be read" in result.error.lower()


class TestWriteVerificationTool:
    """End-to-end write_file_tool fail-closed checks."""

    def test_hash_exception_fails_closed(self, workdir, monkeypatch):
        monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
        f = workdir / "ok.txt"
        import tools.builtin.files.operations as fo

        real_exec = fo.ShellFileOperations._exec

        def flaky_exec(self, cmd, **kw):
            if "sha256sum" in cmd:
                raise RuntimeError("boom")
            return real_exec(self, cmd, **kw)

        with mock_patch.object(fo.ShellFileOperations, "_exec", flaky_exec):
            r = json.loads(write_file_tool(str(f), "content lands anyway\n", task_id="t-wv2"))
        assert "error" in r
        assert "verification failed" in r["error"].lower()
        assert "could not be hashed" in r["error"].lower()
        assert "verified" not in r

    def test_unreadable_hash_fails_closed(self, workdir, monkeypatch):
        monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
        f = workdir / "missing-confirm.txt"
        import tools.builtin.files.operations as fo

        real_exec = fo.ShellFileOperations._exec

        def blind_exec(self, cmd, **kw):
            if "sha256sum" in cmd:
                return fo.ExecuteResult(stdout="", exit_code=1)
            return real_exec(self, cmd, **kw)

        with mock_patch.object(fo.ShellFileOperations, "_exec", blind_exec):
            r = json.loads(write_file_tool(str(f), "hello\n", task_id="t-wv4"))
        assert "error" in r
        assert "could not be read" in r["error"].lower()
        assert "no file was confirmed" in r["error"].lower()
