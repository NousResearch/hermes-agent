"""A timed-out git probe gets one slow retry instead of reporting no identity.

A cold filesystem can make every git probe overrun the short budget without git
being broken; the retry must not fire for a git that failed to start (missing
binary stays fast), nor when the first attempt simply answered.
"""

import subprocess

from hermes_cli import version_info
from hermes_cli.version_info import _GIT_SLOW_PROBE_TIMEOUT_S, _run_git


def _fake_run(monkeypatch, outcomes):
    """Replace ``subprocess.run`` with a scripted responder; record every call."""
    calls = []

    def run(command, **kwargs):
        calls.append((tuple(command), kwargs))
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(version_info.subprocess, "run", run)
    monkeypatch.setattr(version_info, "_git_unusable", lambda cwd=None: False)
    return calls


def test_a_timed_out_probe_retries_once_with_the_slow_budget(tmp_path, monkeypatch):
    completed = subprocess.CompletedProcess(["git", "rev-parse", "HEAD"], 0, stdout="abc123\n")
    calls = _fake_run(
        monkeypatch,
        [subprocess.TimeoutExpired(["git", "rev-parse", "HEAD"], 3), completed],
    )

    assert _run_git(tmp_path, "rev-parse", "HEAD") == "abc123"
    assert len(calls) == 2
    assert calls[0][1]["timeout"] == 3
    assert calls[1][1]["timeout"] == _GIT_SLOW_PROBE_TIMEOUT_S
    assert calls[0][0] == calls[1][0] == ("git", "rev-parse", "HEAD")


def test_a_probe_timing_out_twice_reports_no_identity(tmp_path, monkeypatch):
    calls = _fake_run(
        monkeypatch,
        [subprocess.TimeoutExpired(["git", "tag", "--list"], 3)] * 2,
    )

    assert _run_git(tmp_path, "tag", "--list") is None
    assert len(calls) == 2


def test_a_failed_start_is_not_retried(tmp_path, monkeypatch):
    calls = _fake_run(monkeypatch, [OSError("git not found")])

    assert _run_git(tmp_path, "rev-parse", "HEAD") is None
    assert len(calls) == 1


def test_a_first_attempt_that_answers_is_not_retried(tmp_path, monkeypatch):
    completed = subprocess.CompletedProcess(["git", "rev-parse", "HEAD"], 0, stdout="def456\n")
    calls = _fake_run(monkeypatch, [completed])

    assert _run_git(tmp_path, "rev-parse", "HEAD") == "def456"
    assert len(calls) == 1
