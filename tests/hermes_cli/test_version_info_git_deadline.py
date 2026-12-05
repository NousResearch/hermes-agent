"""A git that outlives its deadline must not keep the caller waiting.

On Windows a pipe stays open while any grandchild holds the handle, so
``subprocess.run(capture_output=True, timeout=…)`` can block past its own timeout after killing git.
Every managed worker resolves the version stamp at startup, so one leaked read freezes the worker
before it reaches the model. These cases pin the deadline and the cleanup without needing git.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import version_info


class _Pipe:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakePopen:
    """Popen stand-in that records how it was spawned and what the caller did to it."""

    def __init__(self, hang: bool, stdout_text: str = "", returncode: int = 0) -> None:
        self.hang = hang
        self.stdout_text = stdout_text
        self.stdout = _Pipe()
        self.stderr = _Pipe()
        self.returncode = returncode
        self.killed = False

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        if self.hang:
            raise subprocess.TimeoutExpired(cmd="git", timeout=timeout or 0)
        return self.stdout_text, ""

    def kill(self) -> None:
        self.killed = True


class _Spawner:
    """Installs the Popen stand-in on ``version_info`` and keeps every call for assertions."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch
        self.calls: list[dict] = []
        monkeypatch.setattr(version_info, "_git_unusable", lambda *a, **kw: False)

    def __call__(self, hang: bool, stdout_text: str = "", returncode: int = 0) -> _FakePopen:
        fake = _FakePopen(hang, stdout_text, returncode)

        def _popen(argv, **kwargs):
            self.calls.append({"argv": argv, **kwargs})
            return fake

        self._monkeypatch.setattr(version_info.subprocess, "Popen", _popen)
        return fake


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch) -> _Spawner:
    return _Spawner(monkeypatch)


def test_a_hung_git_is_killed_and_its_pipes_closed(spawn: _Spawner, tmp_path: Path):
    fake = spawn(hang=True)

    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") is None
    assert fake.killed, "the child must be killed once the deadline expires"
    assert fake.stdout.closed and fake.stderr.closed, "a held pipe would keep the caller blocked"
    assert spawn.calls[0]["stdin"] is subprocess.DEVNULL, "git must never read the caller's stdin"
    assert spawn.calls[0]["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert spawn.calls[0]["env"]["GIT_OPTIONAL_LOCKS"] == "0"


def test_output_is_trimmed_and_a_nonzero_exit_reads_as_none(spawn: _Spawner, tmp_path: Path):
    spawn(hang=False, stdout_text="  abc123\n", returncode=0)
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") == "abc123"

    spawn(hang=False, stdout_text="abc123\n", returncode=1)
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") is None


def test_a_missing_git_binary_reads_as_none(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(version_info, "_git_unusable", lambda *a, **kw: False)

    def _missing(*a, **kw):
        raise FileNotFoundError("git")

    monkeypatch.setattr(version_info.subprocess, "Popen", _missing)
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") is None
