"""The unbounded-drain class: ``subprocess.run(timeout=)`` hangs when a descendant holds the pipe.

On Windows ``run()`` kills the direct child on ``TimeoutExpired`` and then drains the captured pipes
with **no** timeout, so a grandchild that inherited the stdout handle keeps the caller waiting for
ever. It stalled every kanban worker before its first turn (the version stamp inside
``AIAgent.__init__``) and the same-shape child harness (12 s and counting vs 3.17 s bounded).

Every probe on a startup path now goes through ``hermes_cli._subprocess_compat.bounded_probe_run``,
which tree-kills (``taskkill /F /T``) and drains with a 1 s deadline instead. These tests pin the
contract, not one call site: the fixture in ``tests/_fixtures/fake_git`` is a real ``.exe`` that sleeps
**and starts a grandchild inheriting our stdout**. The grandchild is load-bearing — a stub that only
sleeps lets the drain reach EOF and would pass against the broken shape too.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli._subprocess_compat import bounded_probe_run
from tests._fixtures.fake_git import install_stub, prepend_path, stub_available
from tests.waiting import wait_until

pytestmark = [pytest.mark.platforms("windows"),
              pytest.mark.spawns_gateway_lookalike]  # the stub probe is named systemctl/launchctl and reaped

# The stub's default sleep is ten minutes; every assertion here is a BOUND (a few seconds), never a
# delay, so a healthy run returns immediately and only a hang waits this long.
HANG_WATCHDOG_S = 10.0
SLACK_S = 6.0  # bound (1 s) + 1 s drain + room for a loaded runner


requires_stub = pytest.mark.skipif(not stub_available(),
                                   reason="needs the .NET Framework C# compiler shipped with Windows")


@pytest.fixture
def probe_bin(tmp_path: Path):
    """Factory: ``probe_bin("systemctl")`` -> a compiled stub exe named systemctl.exe."""
    def factory(name: str = "git") -> Path:
        return install_stub(tmp_path / "fake-bin", name)

    return factory


def _live_stub_processes(exe: Path) -> list[int]:
    import psutil

    return [p.pid for p in psutil.process_iter(["pid", "exe"])
            if (p.info.get("exe") or "").lower() == str(exe).lower()]


def _assert_tree_gone(exe: Path, what: str) -> None:
    """The failed probe's grandchild must not survive the tree-kill (a leak would wedge every retry)."""
    wait_until(lambda: not _live_stub_processes(exe), what=f"{what}: the stub tree was killed")


def _reap(exe: Path) -> None:
    """Kill any stub process left by a child we already killed (taskkill's tree walk can miss a
    grandchild whose parent exited first — that is the very shape under test)."""
    import psutil

    for pid in _live_stub_processes(exe):
        try:
            psutil.Process(pid).kill()
        except psutil.Error:
            pass


def _kill_tree(proc: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    try:
        proc.communicate(timeout=HANG_WATCHDOG_S)
    except subprocess.TimeoutExpired:  # pragma: no cover - the kill failed; don't leak the child
        proc.kill()


@requires_stub
def test_a_grandchild_holding_the_pipe_does_not_wedge_bounded_probe_run(probe_bin):
    """The bounded call returns None on its bound; the grandchild it could not reap is killed too."""
    exe = probe_bin("git")
    started = time.monotonic()
    result = bounded_probe_run([str(exe), "--sleep=600000"], timeout=1.0)
    elapsed = time.monotonic() - started

    assert result is None, "a probe that outlived its bound must read as 'no answer', not a result"
    assert elapsed < 1.0 + SLACK_S, f"bounded probe took {elapsed:.2f}s for a 1s bound"
    _assert_tree_gone(exe, "bounded_probe_run")


@requires_stub
def test_the_same_stub_wedges_the_old_subprocess_run_shape(probe_bin):
    """Red proof for the fix: the shape every converted site had does NOT return on this stub.

    A pass here would mean the stub does not reproduce the class (or the host bounds the drain), and
    then the tests above would prove nothing — so the premise is asserted, not assumed.
    """
    exe = probe_bin("git")
    # Same stub, same timeout; only the callee differs. The child prints on return, so silence after
    # the watchdog means it is still inside run()'s unbounded drain.
    script = (
        "import subprocess, sys\n"
        "subprocess.run([sys.argv[1], '--sleep=600000'], capture_output=True, text=True, timeout=1)\n"
        "print('RETURNED', flush=True)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(exe)],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        try:
            out, _ = child.communicate(timeout=HANG_WATCHDOG_S)
        except subprocess.TimeoutExpired:
            out = b""
            blocked = True
        else:
            blocked = False
    finally:
        _kill_tree(child)
        _reap(exe)

    assert blocked, f"the old shape returned ({out!r}): the stub no longer reproduces the hang"
    _assert_tree_gone(exe, "old shape")


@requires_stub
def test_run_systemctl_turns_a_wedged_probe_into_timeout_expired(probe_bin, monkeypatch):
    """``hermes gateway start`` funnels every systemctl call through this wrapper: a unit helper that
    holds the pipe must surface as a timeout (which callers already handle), never as a hang."""
    from hermes_cli import gateway

    exe = probe_bin("systemctl")
    prepend_path(monkeypatch, exe.parent)

    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        gateway._run_systemctl(["is-active", "hermes-gateway"], system=True, timeout=1,
                               **_capture_text())
    elapsed = time.monotonic() - started

    assert elapsed < 1.0 + SLACK_S, f"_run_systemctl took {elapsed:.2f}s for a 1s bound"
    _assert_tree_gone(exe, "_run_systemctl")


@requires_stub
def test_run_systemctl_keeps_the_exit_code_and_check_semantics(probe_bin, monkeypatch):
    """Conversion must not blunt the wrapper: a fast probe still returns its code, and ``check=True``
    still raises ``CalledProcessError``."""
    from hermes_cli import gateway

    exe = probe_bin("systemctl")
    prepend_path(monkeypatch, exe.parent)

    ok = gateway._run_systemctl(["--exit=0"], system=True, timeout=10, **_capture_text())
    assert ok.returncode == 0 and ok.stdout.strip() == "fake-probe 0.0"

    failed = gateway._run_systemctl(["--exit=3"], system=True, timeout=10, check=False, **_capture_text())
    assert failed.returncode == 3

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        gateway._run_systemctl(["--exit=3"], system=True, timeout=10, check=True, **_capture_text())
    assert excinfo.value.returncode == 3


@requires_stub
def test_launchd_probes_report_a_wedged_launchctl_as_a_timeout(probe_bin, monkeypatch):
    """macOS fleet restart counts a wedged ``launchctl`` as a failure; before the fix it hung instead."""
    from hermes_cli import gateway

    exe = probe_bin("launchctl")
    prepend_path(monkeypatch, exe.parent)

    with pytest.raises(subprocess.TimeoutExpired):
        gateway._launchd_service_registered("ai.hermes.gateway", timeout=1)
    with pytest.raises(subprocess.TimeoutExpired):
        gateway._launchd_print_service_pid("gui/501", "ai.hermes.gateway")
    _assert_tree_gone(exe, "launchd probes")


@requires_stub
def test_doctor_tool_probe_reads_a_wedge_as_failure_within_the_bound(probe_bin, monkeypatch):
    """``hermes doctor`` must report a tool as unusable, not hang the report."""
    from hermes_cli import doctor_tools

    exe = probe_bin("docker")
    prepend_path(monkeypatch, exe.parent)

    started = time.monotonic()
    assert doctor_tools._run_ok([str(exe), "--sleep=600000"], timeout=1) is False
    elapsed = time.monotonic() - started
    assert elapsed < 1.0 + SLACK_S, f"_run_ok took {elapsed:.2f}s for a 1s bound"

    # The same helper still reads a well-behaved probe's exit code.
    assert doctor_tools._run_ok([str(exe), "--exit=0"], timeout=10) is True
    assert doctor_tools._run_ok([str(exe), "--exit=4"], timeout=10) is False
    _assert_tree_gone(exe, "_run_ok")


@requires_stub
def test_the_gh_auth_check_goes_through_the_bounded_probe(probe_bin, monkeypatch):
    """``_gh_authenticated`` kept a raw ``subprocess.run(..., capture_output=True)``; a wedged gh read
    as a hang instead of "not authenticated"."""
    from hermes_cli import doctor_state, doctor_tools

    exe = probe_bin("gh")
    prepend_path(monkeypatch, exe.parent)
    monkeypatch.setenv("FAKE_PROBE_MODE", "exit:0")  # the production call passes no flags
    # The pm store resolves before PATH (a real gh lives there), so pin the resolver to the stub.
    monkeypatch.setattr(doctor_tools, "_safe_which", lambda name: str(exe) if name == "gh" else None)

    assert doctor_state._gh_authenticated() is True, "a gh that exits 0 is authenticated"
    _assert_tree_gone(exe, "_gh_authenticated")


def _capture_text() -> dict:
    """The ``_CAPTURE_TEXT`` kwargs callers pass (kept local so this file pins the callers' shape)."""
    return dict(capture_output=True, text=True, encoding="utf-8", errors="replace")
