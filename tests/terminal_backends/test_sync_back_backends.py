"""Tests for backend-specific bulk download implementations and cleanup() wiring."""

import asyncio
import io
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from terminal_backends import ssh as ssh_env
from terminal_backends import modal as modal_env
from terminal_backends import daytona as daytona_env
from terminal_backends.ssh import SSHEnvironment

# ── SSH helpers ──────────────────────────────────────────────────────

@pytest.fixture
def ssh_mock_env(monkeypatch):
    """Create an SSHEnvironment with mocked connection/sync."""
    monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
    monkeypatch.setattr(ssh_env.SSHEnvironment, "_establish_connection", lambda self: None)
    monkeypatch.setattr(ssh_env, "ssh_connect_timeout", lambda target, default: ([], default))
    monkeypatch.setattr(ssh_env.SSHEnvironment, "_detect_remote_home", lambda self: "/home/testuser")
    monkeypatch.setattr(ssh_env.SSHEnvironment, "_ensure_remote_dirs", lambda self: None)
    monkeypatch.setattr(ssh_env.SSHEnvironment, "init_session", lambda self: None)
    monkeypatch.setattr(
        ssh_env, "FileSyncManager",
        lambda **kw: type("M", (), {
            "sync": lambda self, **k: None,
            "sync_back": lambda self: None,
        })(),
    )
    return SSHEnvironment(host="example.com", user="testuser")

# ── Modal helpers ────────────────────────────────────────────────────

def _make_mock_modal_env():
    """Create a minimal ModalEnvironment without calling __init__."""
    env = object.__new__(modal_env.ModalEnvironment)
    env._sandbox = MagicMock()
    env._worker = MagicMock()
    env._persistent = False
    env._task_id = "test"
    env._sync_manager = None
    return env

def _wire_modal_download(env, *, tar_bytes=b"fake-tar-data", exit_code=0):
    """Wire sandbox.exec.aio to return mock tar output for download tests.

    Returns the exec_calls list for assertion.
    """
    exec_calls = []

    async def mock_exec_fn(*args, **kwargs):
        exec_calls.append(args)
        proc = MagicMock()
        proc.stdout = MagicMock()
        proc.stdout.read = MagicMock()
        proc.stdout.read.aio = AsyncMock(return_value=tar_bytes)
        proc.wait = MagicMock()
        proc.wait.aio = AsyncMock(return_value=exit_code)
        return proc

    env._sandbox.exec = MagicMock()
    env._sandbox.exec.aio = mock_exec_fn

    def real_run_coroutine(coro, **kwargs):
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    env._worker.run_coroutine = real_run_coroutine
    return exec_calls

# ── Daytona helpers ──────────────────────────────────────────────────

def _make_mock_daytona_env():
    """Create a minimal DaytonaEnvironment without calling __init__."""
    env = object.__new__(daytona_env.DaytonaEnvironment)
    env._sandbox = MagicMock()
    env._remote_home = "/root"
    env._sync_manager = None
    env._lock = __import__("threading").Lock()
    env._persistent = True
    env._task_id = "test"
    env._daytona = MagicMock()
    return env

# =====================================================================
# SSH bulk download
# =====================================================================

def _fake_ssh_popen(remote_stdout: bytes = b"", returncode: int = 0, stderr: bytes = b""):
    """``subprocess.Popen`` stand-in for the bulk-download ssh: *remote_stdout* is what the remote
    side wrote (login-shell output first, then the begin line, then the archive)."""
    calls = []

    def popen(cmd, **kwargs):
        calls.append(cmd)
        kwargs["stderr"].write(stderr)
        return SimpleNamespace(stdout=io.BytesIO(remote_stdout), wait=lambda timeout=None: returncode,
                               kill=lambda: None)

    return popen, calls


class TestSSHBulkDownload:
    """Unit tests for _ssh_bulk_download."""

    def test_ssh_bulk_download_runs_tar_over_ssh(self, ssh_mock_env, tmp_path):
        """The archive is tar cf - over SSH, and only what follows the begin line reaches the file:
        a login shell that prints while starting (config.fish, .tcshrc) must not corrupt it."""
        from terminal_backends.remote_common import EXEC_OUT_BEGIN
        dest = tmp_path / "backup.tar"
        archive = b"\x00tar-bytes\nwith " + EXEC_OUT_BEGIN.encode() + b" inside\n\xff"
        popen, calls = _fake_ssh_popen(b"fish says hi\n" + EXEC_OUT_BEGIN.encode() + b"\n" + archive)

        with patch.object(subprocess, "Popen", popen):
            ssh_mock_env._ssh_bulk_download(dest)

        assert dest.read_bytes() == archive
        assert len(calls) == 1
        cmd_str = " ".join(calls[0])
        assert "tar cf -" in cmd_str
        assert "-C /" in cmd_str
        assert "home/testuser/.hermes" in cmd_str
        assert "ssh" in cmd_str
        assert "testuser@example.com" in cmd_str

    def test_ssh_bulk_download_tolerates_only_socket_ignored_exit_2(self, ssh_mock_env, tmp_path):
        """Live sockets are excluded up front, and an rc=2 whose stderr is solely
        'socket ignored' lines (a socket not named *.sock) does not fail the transfer."""
        dest = tmp_path / "backup.tar"
        popen, calls = _fake_ssh_popen(returncode=2, stderr=b"tar: home/testuser/.hermes/gateway.sock: socket ignored\n")

        with patch.object(subprocess, "Popen", popen):
            ssh_mock_env._ssh_bulk_download(dest)  # must not raise

        assert "--exclude=" in " ".join(calls[0]) and "*.sock" in " ".join(calls[0])  # quoted for the login shell

    def test_ssh_bulk_download_still_fails_on_every_other_status(self, ssh_mock_env, tmp_path):
        """rc=1; rc=2 with a real error beside the socket line, with no diagnostic at all, or
        with 'socket ignored' merely inside a filename — all still raise."""
        from terminal_backends.environment import EnvironmentConnectionError
        dest = tmp_path / "backup.tar"
        failures = (
            (1, b"tar: home/testuser/.hermes/state.db: file changed as we read it"),
            (2, (b"tar: home/testuser/.hermes/gateway.sock: socket ignored\n"
                 b"tar: home/testuser/.hermes/state.db: Cannot open: Permission denied\n")),
            (2, b"\n"),
            (2, b"tar: socket ignored dir/state.db: Cannot open: Permission denied\n"),
        )
        for returncode, stderr in failures:
            popen, _ = _fake_ssh_popen(returncode=returncode, stderr=stderr)
            with patch.object(subprocess, "Popen", popen):
                with pytest.raises(EnvironmentConnectionError):
                    ssh_mock_env._ssh_bulk_download(dest)

class TestSSHCleanup:
    """Verify SSH cleanup() calls sync_back() before closing ControlMaster."""

    def test_ssh_cleanup_calls_sync_back_before_control_exit(self, monkeypatch):
        """sync_back() must run before the ControlMaster exit command."""
        monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
        monkeypatch.setattr(ssh_env.SSHEnvironment, "_establish_connection", lambda self: None)
        monkeypatch.setattr(ssh_env.SSHEnvironment, "_detect_remote_home", lambda self: "/home/u")
        monkeypatch.setattr(ssh_env.SSHEnvironment, "_ensure_remote_dirs", lambda self: None)
        monkeypatch.setattr(ssh_env.SSHEnvironment, "init_session", lambda self: None)

        call_order = []

        class TrackingSyncManager:
            def __init__(self, **kwargs):
                pass

            def sync(self, **kw):
                pass

            def sync_back(self):
                call_order.append("sync_back")

        monkeypatch.setattr(ssh_env, "FileSyncManager", TrackingSyncManager)

        env = SSHEnvironment(host="h", user="u")

        # Create a fake control socket so cleanup tries the SSH exit
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".sock") as tmp:
            env.control_socket = Path(tmp.name)

        def mock_run(cmd, **kwargs):
            cmd_str = " ".join(cmd)
            if "-O" in cmd and "exit" in cmd_str:
                call_order.append("control_exit")
            return subprocess.CompletedProcess([], 0)

        with patch.object(subprocess, "run", side_effect=mock_run):
            env.cleanup()

        assert call_order.index("sync_back") < call_order.index("control_exit")

# =====================================================================
# Modal bulk download
# =====================================================================

class TestModalBulkDownload:
    """Unit tests for _modal_bulk_download."""

    def test_modal_bulk_download_command(self, tmp_path):
        """exec should be called with tar cf - -C /root/.hermes ."""
        env = _make_mock_modal_env()
        exec_calls = _wire_modal_download(env, tar_bytes=b"tar-content")
        dest = tmp_path / "backup.tar"

        env._modal_bulk_download(dest)

        assert len(exec_calls) == 1
        args = exec_calls[0]
        assert args[0] == "bash"
        assert args[1] == "-c"
        assert "tar cf -" in args[2]
        assert "-C / root/.hermes" in args[2]
        # Live sockets cannot be archived; exclude them like the SSH backend.
        assert "--exclude='*.sock'" in args[2]

class TestModalCleanup:
    """Verify Modal cleanup() calls sync_back() before terminate."""

    def test_modal_cleanup_calls_sync_back(self):
        """cleanup() should call sync_back() before sandbox.terminate."""
        env = _make_mock_modal_env()

        call_order = []
        sync_mgr = MagicMock()
        sync_mgr.sync_back = lambda: call_order.append("sync_back")
        env._sync_manager = sync_mgr

        # Mock terminate to track call order
        async def mock_terminate():
            pass

        env._sandbox.terminate = MagicMock()
        env._sandbox.terminate.aio = mock_terminate
        env._worker.run_coroutine = lambda coro, **kw: (
            call_order.append("terminate"),
            asyncio.new_event_loop().run_until_complete(coro),
        )
        env._worker.stop = lambda: None

        env.cleanup()

        assert "sync_back" in call_order
        assert call_order.index("sync_back") < call_order.index("terminate")

# =====================================================================
# Daytona bulk download
# =====================================================================

class TestDaytonaBulkDownload:
    """Unit tests for _daytona_bulk_download."""

    def test_daytona_bulk_download_creates_tar_and_downloads(self, tmp_path):
        """exec and download_file should both be called."""
        env = _make_mock_daytona_env()
        dest = tmp_path / "backup.tar"

        env._daytona_bulk_download(dest)

        # exec called twice: tar creation + rm cleanup
        assert env._sandbox.process.exec.call_count == 2
        tar_cmd = env._sandbox.process.exec.call_args_list[0][0][0]
        assert "tar cf" in tar_cmd
        # Live sockets cannot be archived; exclude them like the SSH backend.
        assert "--exclude='*.sock'" in tar_cmd
        # PID-suffixed temp path avoids collisions on sync_back retry
        assert "/tmp/.hermes_sync." in tar_cmd
        assert ".tar" in tar_cmd
        assert ".hermes" in tar_cmd

        cleanup_cmd = env._sandbox.process.exec.call_args_list[1][0][0]
        assert "rm -f" in cleanup_cmd
        assert "/tmp/.hermes_sync." in cleanup_cmd

        # download_file called once with the same PID-suffixed path
        env._sandbox.fs.download_file.assert_called_once()
        download_args = env._sandbox.fs.download_file.call_args[0]
        assert download_args[0].startswith("/tmp/.hermes_sync.")
        assert download_args[0].endswith(".tar")
        assert download_args[1] == str(dest)

    def test_daytona_bulk_download_uses_remote_home(self, tmp_path):
        """The tar command should use the env's _remote_home."""
        env = _make_mock_daytona_env()
        env._remote_home = "/home/daytona"
        dest = tmp_path / "backup.tar"

        env._daytona_bulk_download(dest)

        tar_cmd = env._sandbox.process.exec.call_args_list[0][0][0]
        assert "home/daytona/.hermes" in tar_cmd

class TestDaytonaCleanup:
    """Verify Daytona cleanup() calls sync_back() before stop."""

    def test_daytona_cleanup_calls_sync_back(self):
        """cleanup() should call sync_back() before sandbox.stop()."""
        env = _make_mock_daytona_env()

        call_order = []
        sync_mgr = MagicMock()
        sync_mgr.sync_back = lambda: call_order.append("sync_back")
        env._sync_manager = sync_mgr
        env._sandbox.stop = lambda: call_order.append("stop")

        env.cleanup()

        assert "sync_back" in call_order
        assert "stop" in call_order
        assert call_order.index("sync_back") < call_order.index("stop")

# =====================================================================
# FileSyncManager wiring: bulk_download_fn passed by each backend
# =====================================================================
