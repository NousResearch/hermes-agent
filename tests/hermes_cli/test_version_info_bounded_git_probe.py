"""``_run_git`` must go through the deadlock-safe probe.

Raw ``subprocess.run(timeout=…)`` re-communicates *unbounded* after killing its direct child. On
Windows the PATH-resolved git is a launcher that exits while the real ``git.exe`` keeps duplicates of
the captured stdout/stderr handles, so the reader-thread join blocks forever — no exception, no log
line. Every fresh process that resolves version info paid it, so a managed Kanban worker bound and
then never started its first turn.
"""

import subprocess

from hermes_cli import version_info


def _completed(stdout="", returncode=0):
    return subprocess.CompletedProcess(["git"], returncode, stdout, "")


def test_run_git_uses_the_bounded_probe(tmp_path, monkeypatch):
    calls = {}

    def fake_probe(argv, *, timeout, errors="replace", env=None, cwd=None, **kwargs):
        calls.update(argv=list(argv), timeout=timeout, cwd=str(cwd))
        return _completed("deadbeef\n")

    monkeypatch.setattr("hermes_cli._subprocess_compat.bounded_probe_run", fake_probe)
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") == "deadbeef"
    assert calls["argv"] == ["git", "rev-parse", "HEAD"]
    assert calls["timeout"] == 3
    assert calls["cwd"] == str(tmp_path)


def test_run_git_returns_none_when_the_probe_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hermes_cli._subprocess_compat.bounded_probe_run",
        lambda *a, **k: _completed("", returncode=128),
    )
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") is None


def test_run_git_returns_none_when_the_probe_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli._subprocess_compat.bounded_probe_run", lambda *a, **k: None)
    assert version_info._run_git(tmp_path, "rev-parse", "HEAD") is None
