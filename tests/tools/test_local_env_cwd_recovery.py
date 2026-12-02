"""Tests for LocalEnvironment recovery when ``self.cwd`` is deleted.

When a tool call inside the persistent terminal session ``rm -rf``'s its own
working directory, the next ``subprocess.Popen(..., cwd=self.cwd)`` would
otherwise raise ``FileNotFoundError`` before bash starts, wedging every
subsequent terminal/file-tool call until the gateway restarts.

Regression coverage for https://github.com/NousResearch/hermes-agent/issues/17558.
"""
import pytest

import os
import shlex
import shutil
import tempfile
from unittest.mock import MagicMock, patch

from tools.environments.local import (
    LocalEnvironment,
    _resolve_safe_cwd,
)


class TestResolveSafeCwd:
    """Pure-function unit tests for the recovery helper."""

    def test_returns_cwd_when_directory_exists(self, tmp_path):
        path = str(tmp_path)
        assert _resolve_safe_cwd(path) == path


    @pytest.mark.platforms("linux")
    def test_returns_root_when_only_root_exists(self, monkeypatch):
        """If every ancestor except the filesystem root is gone, the root
        itself is still a valid recovery target — don't skip it just because
        ``os.path.dirname('/') == '/'`` is the loop's exit condition."""
        sep = os.path.sep
        monkeypatch.setattr(os.path, "isdir", lambda p: p == sep)
        assert _resolve_safe_cwd("/no/such/deep/dir") == sep


def _make_fake_popen(captured: dict, fds: list):
    """Build a fake ``Popen`` whose ``stdout`` exposes a real OS file
    descriptor so ``BaseEnvironment._wait_for_process`` can call
    ``select.select([fd], ...)`` and ``os.read(fd, ...)`` against it without
    tripping ``TypeError: fileno() returned a non-integer`` from a MagicMock
    ``fileno()`` (or worse, accidentally reading from the test runner's own
    stdout).

    The pipe's write end is closed immediately so the drain loop sees EOF on
    the first iteration.  Every fd handed out is appended to ``fds`` so the
    caller can clean up after the test.
    """
    def fake_popen(cmd, **kwargs):
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = kwargs.get("env", {})
        # LocalEnvironment passes ``[bash, "-c", script]`` positionally; keep
        # the pieces so tests can inspect the wrapped script's ``cd`` target.
        captured["cmd"] = cmd
        read_fd, write_fd = os.pipe()
        os.close(write_fd)
        stdout = os.fdopen(read_fd, "rb", buffering=0)
        fds.append(stdout)
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.returncode = 0
        proc.stdout = stdout
        proc.stdin = MagicMock()
        return proc
    return fake_popen


def _close_fds(fds):
    for f in fds:
        try:
            f.close()
        except Exception:
            pass


class TestRunBashCwdRecovery:
    """End-to-end recovery: deleted ``self.cwd`` must not crash Popen."""

    def test_recovers_when_cwd_deleted_after_init(self, tmp_path, caplog):
        """Reproduces the wedge from #17558: cwd was valid when the
        snapshot was taken, but a subsequent command deleted it before the
        next ``Popen``."""
        wedged = tmp_path / "wedge-repro"
        wedged.mkdir()

        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(wedged), timeout=10)

        # The previous tool call deleted the working directory.
        shutil.rmtree(wedged)
        assert env.cwd == str(wedged) and not os.path.isdir(env.cwd)

        captured = {}
        fds: list = []
        try:
            with patch("tools.environments.local._find_bash", return_value="/bin/bash"), \
                 patch("subprocess.Popen", side_effect=_make_fake_popen(captured, fds)), \
                 caplog.at_level("WARNING", logger="tools.environments.local"):
                env.execute("echo hello")
        finally:
            _close_fds(fds)

        # Popen must have been handed a real, existing directory.
        assert captured["cwd"] == str(tmp_path)
        assert os.path.isdir(captured["cwd"])

        # ``self.cwd`` is updated so the next call doesn't re-warn.
        assert env.cwd == str(tmp_path)

        # The warning surfaces the wedge so it isn't silently masked.
        assert any("missing on disk" in rec.message for rec in caplog.records)

    def test_no_warning_when_cwd_still_exists(self, tmp_path, caplog):
        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(tmp_path), timeout=10)

        captured = {}
        fds: list = []
        try:
            with patch("tools.environments.local._find_bash", return_value="/bin/bash"), \
                 patch("subprocess.Popen", side_effect=_make_fake_popen(captured, fds)), \
                 caplog.at_level("WARNING", logger="tools.environments.local"):
                env.execute("echo hello")
        finally:
            _close_fds(fds)

        assert captured["cwd"] == str(tmp_path)
        assert env.cwd == str(tmp_path)
        assert not any("missing on disk" in rec.message for rec in caplog.records)


class _ScriptCaptured(BaseException):
    """Raised by a patched ``_run_bash`` to unwind ``execute`` at the one seam
    under test: the wrapped script it hands to the shell. Keeps the test off
    ``execute``'s downstream I/O (the wait loop touches the real hermes home
    under this test runner — see the home-I/O guard)."""


class TestWrapperScriptCwdHealed:
    """The wrapper script's embedded ``cd`` must never target a deleted dir.

    ``_recover_cwd`` heals ``Popen(cwd=...)``, but the script was wrapped with
    the stale target inside ``execute()`` before ``_run_bash`` ever ran: the
    script-level ``cd <deleted dir>`` then fails the command with exit 126 and
    wedges every later terminal call. Seen live in December 2026 — the 24h
    scratch pruner removed a session's tracked cwd mid-session and every
    workdir-less terminal call failed with
    ``bash: line 4: cd: <dir>: No such file or directory`` until the caller
    started passing an explicit workdir.
    """

    def _wrapped_script(self, env: LocalEnvironment, command: str, cwd: str = "") -> str:
        """Run ``execute`` up to the shell spawn and return the wrapped script."""
        captured: dict = {}

        def _raise_at_spawn(cmd_string, **kwargs):
            raise _ScriptCaptured(cmd_string)

        with patch.object(env, "_run_bash", side_effect=_raise_at_spawn):
            with pytest.raises(_ScriptCaptured) as excinfo:
                env.execute(command, cwd=cwd)
        captured["script"] = excinfo.value.args[0]
        return captured["script"]

    def test_script_cd_targets_usable_dir_when_session_cwd_vanished(self, tmp_path):
        wedged = tmp_path / "wedge-repro"
        wedged.mkdir()

        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(wedged), timeout=10)

        # The scratch pruner (or the tool call itself) deleted the working dir.
        shutil.rmtree(wedged)
        assert not os.path.isdir(env.cwd)

        script = self._wrapped_script(env, "echo hello")

        assert f"builtin cd -- {shlex.quote(str(tmp_path))}" in script
        assert str(wedged) not in script

    def test_explicit_caller_cwd_is_embedded_unchanged(self, tmp_path):
        """An explicit workdir the caller named must fail loudly rather than
        silently running somewhere else: it reaches the script verbatim."""
        target = tmp_path / "named-but-gone"

        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(tmp_path), timeout=10)

        script = self._wrapped_script(env, "echo hello", cwd=str(target))

        assert f"builtin cd -- {shlex.quote(str(target))}" in script


class TestUpdateCwdRejectsMissingPaths:
    """``_update_cwd`` must not propagate a deleted path back into ``self.cwd``."""

    def test_skips_assignment_when_marker_path_missing(self, tmp_path):
        original = tmp_path / "starting"
        original.mkdir()

        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(original), timeout=10)

        # Simulate the stale-marker case: the prior command emitted a cwd
        # marker for a directory that has since been deleted.
        deleted = tmp_path / "wedge-repro"
        marker = env._cwd_marker

        env._update_cwd(
            {"output": f"x\n{marker}{deleted}{marker}\n", "returncode": 0}
        )

        assert env.cwd == str(original)

    def test_accepts_assignment_when_marker_path_exists(self, tmp_path):
        original = tmp_path / "starting"
        original.mkdir()
        new_dir = tmp_path / "next"
        new_dir.mkdir()

        with patch.object(LocalEnvironment, "init_session", autospec=True, return_value=None):
            env = LocalEnvironment(cwd=str(original), timeout=10)
        marker = env._cwd_marker

        env._update_cwd(
            {"output": f"x\n{marker}{new_dir}{marker}\n", "returncode": 0}
        )

        assert env.cwd == str(new_dir)
