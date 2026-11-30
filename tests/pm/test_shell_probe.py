"""The bash startup probe: a candidate is used only after ``-c "exit 0"`` exits 0
within the bound, and a refused candidate keeps why, so a slow Git Bash is not
reported as a missing install (agent-home #1109).

The live cases probe the host's resolved bash; ``BASH_ENV``, which a
non-interactive bash sources before ``-c``, delays its startup for real with a
builtin-only wait."""
import subprocess
from types import SimpleNamespace

import pytest

from pm import shell
from pm.shell import BashResolution, ProbeOutcome, ProbeResult


@pytest.fixture
def real_bash():
    path = shell.bash()
    if path is None:
        pytest.skip("no bash on this host")
    return path


def _delay_startup(monkeypatch, tmp_path, seconds):
    startup = tmp_path / "delay.sh"
    startup.write_text(f"while (( SECONDS < {seconds} )); do :; done\n")
    monkeypatch.setenv("BASH_ENV", startup.as_posix())


def _windows_candidates(monkeypatch, tmp_path, names):
    """Real files standing in for the Windows ladder, in order."""
    paths = []
    for name in names:
        path = tmp_path / name / "bash.exe"
        path.parent.mkdir()
        path.write_bytes(b"")
        paths.append(str(path))
    monkeypatch.setattr(shell, "_staged_bash", lambda: None)
    monkeypatch.setattr(shell, "windows_bash_candidates", lambda on_path, env: paths)
    return paths


def test_quick_valid_start_is_ready(real_bash):
    assert shell._probe(real_bash).outcome is ProbeOutcome.READY


def test_delayed_start_within_the_bound_is_ready(monkeypatch, tmp_path, real_bash):
    _delay_startup(monkeypatch, tmp_path, 2)
    assert shell._probe(real_bash, timeout=30).outcome is ProbeOutcome.READY


def test_start_past_the_bound_times_out_instead_of_reading_as_missing(
    monkeypatch, tmp_path, real_bash
):
    _delay_startup(monkeypatch, tmp_path, 3)
    result = shell._probe(real_bash, timeout=0.5)
    assert result.outcome is ProbeOutcome.TIMED_OUT
    assert result.detail == "no exit within 0.5s"


def test_missing_executable_fails_to_launch(tmp_path):
    result = shell._probe(str(tmp_path / "no-such-bash.exe"))
    assert result.outcome is ProbeOutcome.LAUNCH_FAILED
    assert result.detail.startswith("FileNotFoundError")


def test_nonzero_exit_is_refused_with_its_code(monkeypatch):
    monkeypatch.setattr(shell.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, 1))
    result = shell._probe("broken-bash.exe")
    assert (result.outcome, result.detail) == (ProbeOutcome.EXITED_NONZERO, "exit 1")


def test_launch_error_reports_class_and_code_not_its_message(monkeypatch):
    def refuse(*a, **kw):
        raise PermissionError(13, "TOKEN=hunter2 in a launcher message")

    monkeypatch.setattr(shell.subprocess, "run", refuse)
    result = shell._probe("locked-bash.exe")
    assert (result.outcome, result.detail) == (ProbeOutcome.LAUNCH_FAILED, "PermissionError 13")
    assert "hunter2" not in BashResolution(None, (result,)).failure_message()


@pytest.mark.platforms("windows")
def test_a_slow_candidate_falls_through_to_the_next_ready_one(monkeypatch, tmp_path):
    slow, good = _windows_candidates(monkeypatch, tmp_path, ["slow", "good"])
    outcomes = {slow: ProbeOutcome.TIMED_OUT, good: ProbeOutcome.READY}
    monkeypatch.setattr(shell, "_probe", lambda c, timeout: ProbeResult(c, outcomes[c]))
    resolution = shell.resolve_bash()
    assert resolution.path == good
    assert [r.candidate for r in resolution.rejected] == [slow]


@pytest.mark.platforms("windows")
def test_an_unverified_candidate_is_never_returned(monkeypatch, tmp_path):
    (slow,) = _windows_candidates(monkeypatch, tmp_path, ["slow"])
    monkeypatch.setattr(
        shell, "_probe", lambda c, timeout: ProbeResult(c, ProbeOutcome.TIMED_OUT, "no exit within 15s")
    )
    resolution = shell.resolve_bash()
    assert resolution.path is None
    assert shell.bash() is None
    assert resolution.rejected == (ProbeResult(slow, ProbeOutcome.TIMED_OUT, "no exit within 15s"),)


@pytest.mark.platforms("windows")
def test_one_resolution_shares_a_total_budget(monkeypatch, tmp_path):
    """Once the shared budget is spent, later candidates are refused unlaunched."""
    _windows_candidates(monkeypatch, tmp_path, ["first", "second"])
    monkeypatch.setattr(shell, "RESOLVE_BUDGET_SECONDS", 0)
    launched = []
    monkeypatch.setattr(shell, "_probe", lambda c, timeout: launched.append(c))
    resolution = shell.resolve_bash()
    assert resolution.path is None and launched == []
    assert [r.outcome for r in resolution.rejected] == [ProbeOutcome.TIMED_OUT] * 2
    assert resolution.rejected[1].detail == "not probed: 0s budget spent"


@pytest.mark.platforms("windows")
def test_a_probe_gets_only_the_budget_left_and_later_candidates_wait_for_none(monkeypatch, tmp_path):
    """Mid-budget: the first probe is clamped to what remains, spends it, and the
    second candidate is refused without launching."""
    first, second = _windows_candidates(monkeypatch, tmp_path, ["first", "second"])
    clock = [100.0]
    monkeypatch.setattr(shell, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(shell, "RESOLVE_BUDGET_SECONDS", 4)
    timeouts = {}

    def probe(candidate, timeout):
        timeouts[candidate] = timeout
        clock[0] += timeout
        return ProbeResult(candidate, ProbeOutcome.TIMED_OUT, f"no exit within {timeout:g}s")

    monkeypatch.setattr(shell, "_probe", probe)
    resolution = shell.resolve_bash()
    assert resolution.path is None
    assert timeouts == {first: 4}
    assert resolution.rejected[1] == ProbeResult(
        second, ProbeOutcome.TIMED_OUT, "not probed: 4s budget spent")


@pytest.mark.platforms("windows")
def test_a_ready_staged_bash_wins_over_the_windows_ladder(monkeypatch, tmp_path):
    _windows_candidates(monkeypatch, tmp_path, ["ladder"])
    staged = str(tmp_path / "store-bash.exe")
    monkeypatch.setattr(shell, "_staged_bash", lambda: staged)
    monkeypatch.setattr(shell, "_probe", lambda c, timeout: ProbeResult(c, ProbeOutcome.READY))
    assert shell.resolve_bash() == BashResolution(staged)


@pytest.mark.platforms("windows")
def test_a_broken_staged_bash_is_recorded_before_the_ladder(monkeypatch, tmp_path):
    (ladder,) = _windows_candidates(monkeypatch, tmp_path, ["ladder"])
    staged = str(tmp_path / "store-bash.exe")
    monkeypatch.setattr(shell, "_staged_bash", lambda: staged)
    outcomes = {staged: ProbeOutcome.EXITED_NONZERO, ladder: ProbeOutcome.READY}
    monkeypatch.setattr(shell, "_probe", lambda c, timeout: ProbeResult(c, outcomes[c]))
    resolution = shell.resolve_bash()
    assert resolution.path == ladder
    assert resolution.rejected == (ProbeResult(staged, ProbeOutcome.EXITED_NONZERO),)


def test_timed_out_install_is_reported_as_slow_not_missing():
    message = BashResolution(None, (
        ProbeResult("a.exe", ProbeOutcome.TIMED_OUT, "no exit within 15s"),
    )).failure_message()
    assert "slow or hung" in message
    assert "reinstall" not in message and "hermes pm install" not in message
    assert "a.exe: timed out (no exit within 15s)" in message


def test_a_slow_and_a_broken_candidate_keep_both_explanations():
    message = BashResolution(None, (
        ProbeResult("a.exe", ProbeOutcome.TIMED_OUT, "no exit within 15s"),
        ProbeResult("b.exe", ProbeOutcome.EXITED_NONZERO, "exit 1"),
    )).failure_message()
    assert "slow or hung" in message and "hermes pm install" in message
    assert "b.exe: exited nonzero (exit 1)" in message


def test_broken_candidates_keep_reinstall_advice():
    message = BashResolution(None, (
        ProbeResult("b.exe", ProbeOutcome.LAUNCH_FAILED, "PermissionError 5"),
    )).failure_message()
    assert "slow or hung" not in message and "hermes pm install" in message
    assert "b.exe: failed to launch (PermissionError 5)" in message


def test_no_candidate_at_all_is_reported_missing():
    message = BashResolution(None).failure_message()
    assert "No shell found" in message and "hermes pm install" in message
