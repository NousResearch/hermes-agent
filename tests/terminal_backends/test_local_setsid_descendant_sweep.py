"""Regression tests for #85125 Phase 4b (terminal flavor of the #71148 class).

LocalEnvironment._kill_process kills the process GROUP (SIGTERM -> wait ->
SIGKILL).  A descendant that called ``setsid`` escapes the group and survives
the group-kill — the local sibling of issue #84967.  The fix snapshots the
descendant set via psutil BEFORE the first signal (children reparent to init
after the parent dies, so a later parent walk finds nothing — same rationale
as agent/deadline.py kill_process_tree) and sweeps any snapshotted survivor
outside the (now-dead) group with SIGKILL afterwards.
"""

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.platforms("linux")

from terminal_backends.local import LocalEnvironment


@pytest.fixture(autouse=True)
def _isolate_hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "logs").mkdir(exist_ok=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_for_pid_exit(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.1)
    return not _pid_alive(pid)


@pytest.mark.live_system_guard_bypass
def test_timeout_kill_reaps_setsid_grandchild(tmp_path):
    """A grandchild that setsid's out of the group must not survive the
    timeout kill path."""
    pytest.importorskip("psutil")

    pid_file = tmp_path / "grandchild.pid"
    script = textwrap.dedent(
        """
        import os, sys, time
        pid = os.fork()
        if pid == 0:
            os.setsid()  # escape the command's process group/session
            with open(sys.argv[1], "w") as f:
                f.write(str(os.getpid()))
            time.sleep(30)
            os._exit(0)
        time.sleep(30)
        """
    ).strip()

    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        import sys as _sys

        cmd = f"{_sys.executable} -c {_sh_quote(script)} {_sh_quote(str(pid_file))}"
        result = env.execute(cmd, timeout=3)

        # The command must have hit the timeout/kill path.
        assert "timed out" in result.get("output", "").lower() or result.get(
            "returncode"
        ) not in (0,), f"expected timeout, got: {result!r}"

        # The grandchild wrote its pid before the kill.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.05)
        assert pid_file.exists(), "grandchild never wrote its pid file"
        grandchild_pid = int(pid_file.read_text().strip())

        assert _wait_for_pid_exit(grandchild_pid), (
            f"setsid grandchild {grandchild_pid} SURVIVED the timeout "
            f"group-kill — the #84967/#71148 orphan class (terminal flavor). "
            f"_kill_process must sweep snapshotted descendants outside the "
            f"group after the group-kill."
        )
    finally:
        # Belt and braces: never leak the sleeper into the test host.
        try:
            if pid_file.exists():
                os.kill(int(pid_file.read_text().strip()), signal.SIGKILL)
        except (OSError, ValueError):
            pass
        try:
            env.cleanup()
        except Exception:
            pass


def _sh_quote(s: str) -> str:
    import shlex

    return shlex.quote(s)


@pytest.mark.live_system_guard_bypass
@pytest.mark.parametrize("with_start_time", [True, False], ids=["start-time", "no-start-time"])
def test_escaped_child_is_stopped_when_the_group_number_is_reused_during_the_grace(monkeypatch, with_start_time):
    """The leader ends on SIGTERM and its number goes to another process group before the SIGKILL.
    That group is left alone; the child seen before the first signal is still ours to stop."""
    psutil = pytest.importorskip("psutil")
    leader = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, time\n"
         "print(subprocess.Popen(['sleep', '60'], start_new_session=True, stdout=subprocess.DEVNULL).pid, flush=True)\n"
         "time.sleep(60)"],
        stdout=subprocess.PIPE, text=True, start_new_session=True)
    child = psutil.Process(int(leader.stdout.readline()))
    leader._hermes_pgid = leader.pid
    if with_start_time:
        leader._hermes_pgid_start = 1_000
    group_signals = []
    real_kill, real_killpg = os.kill, os.killpg

    def reused(pid):
        return pid == leader.pid and leader.poll() is not None

    def fake_killpg(pgid, sig):
        if sig:
            group_signals.append(sig)
        if not reused(pgid):
            real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", fake_killpg)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None if reused(pid) else real_kill(pid, sig))
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: 900_000 if reused(pid) else 1_000)
    try:
        object.__new__(LocalEnvironment)._kill_process(leader)

        assert group_signals == [signal.SIGTERM]
        _, alive = psutil.wait_procs([child], timeout=5)
        assert alive == [], "the child that left the group outlived the stop"
    finally:
        for process in (leader, child):
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        leader.wait(timeout=10)
        leader.stdout.close()


def test_kill_process_survives_psutil_snapshot_failure(monkeypatch):
    """A broken psutil snapshot must never break the kill path — the
    group-kill escalation still runs to completion."""
    psutil = pytest.importorskip("psutil")

    env = object.__new__(LocalEnvironment)
    proc = SimpleNamespace(
        pid=12345,
        _hermes_pgid=67890,
        poll=lambda: None,
        wait=lambda timeout=None: 0,
        kill=lambda: None,
    )
    killpg_calls = []

    def fake_getpgid(_pid):
        return 67890

    def fake_killpg(pgid, sig):
        killpg_calls.append((pgid, sig))
        if sig == 0:
            raise ProcessLookupError  # group is gone after the first signal

    def boom(*_a, **_k):
        raise RuntimeError("psutil exploded")

    monkeypatch.setattr(os, "getpgid", fake_getpgid)
    monkeypatch.setattr(os, "killpg", fake_killpg)
    monkeypatch.setattr(psutil, "Process", boom)

    env._kill_process(proc)  # must not raise

    # SIGTERM was delivered to the group and the alive-probe ran: the
    # escalation path completed despite the snapshot failure.
    assert killpg_calls[0] == (67890, signal.SIGTERM)
    assert (67890, 0) in killpg_calls


def test_kill_process_never_killpgs_the_callers_own_group(monkeypatch):
    """A spawner that skipped ``setsid`` leaves the child in OUR process group (the Darwin
    gateway's posix_spawn shim, #107029): ``killpg`` there would SIGKILL the gateway itself.
    Teardown must go by PID and never signal the group."""
    pytest.importorskip("psutil")

    env = object.__new__(LocalEnvironment)
    killed = []
    proc = SimpleNamespace(
        pid=12345,
        poll=lambda: None,
        wait=lambda timeout=None: 0,
        kill=lambda: killed.append(12345),
    )
    killpg_calls = []

    monkeypatch.setattr(os, "getpgid", lambda _pid: 67890)
    monkeypatch.setattr(os, "getpgrp", lambda: 67890)
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: killpg_calls.append((pgid, sig)))

    env._kill_process(proc)

    assert killpg_calls == []
    assert killed == [12345]


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group semantics")
class TestReapUntrackedGroupGuard:
    """ProcessRegistry._reap_untracked terminates through _terminate_host_pid,
    which revalidates the kernel start time captured at spawn before signalling.
    pgid == pid only proves group leadership, not identity: a reaped child can
    be recycled onto an unrelated process that leads its own group, and the old
    raw killpg arm would have tree-killed the stranger."""

    def test_group_leader_child_is_reaped(self, monkeypatch):
        """Control: a real start_new_session child whose recorded start time
        still matches is terminated."""
        from terminal_backends.process_registry import ProcessRegistry

        monkeypatch.setattr(ProcessRegistry, "_daemon_term_grace_seconds",
                            staticmethod(lambda: 0.5))
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True)
        try:
            real_start = ProcessRegistry._safe_host_start_time(proc.pid)
            assert real_start is not None, "no /proc start time on this platform?"
            session = SimpleNamespace(systemd_unit="", _owned_pgid=None, host_start_time=real_start)

            ProcessRegistry()._reap_untracked(session, proc)

            assert proc.poll() is not None, "matching-identity child must be reaped"
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def test_same_pid_new_start_time_group_leader_survives(self, monkeypatch):
        """Regression: a group leader whose recorded start time does not match
        (the recycled-PID shape: same numeric pid, different process) must NOT
        be signalled, even though getpgid(pid) == pid authorized the old arm."""
        from terminal_backends.process_registry import ProcessRegistry

        monkeypatch.setattr(ProcessRegistry, "_daemon_term_grace_seconds",
                            staticmethod(lambda: 0.5))
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True)
        try:
            real_start = ProcessRegistry._safe_host_start_time(proc.pid)
            assert real_start is not None, "no /proc start time on this platform?"
            assert os.getpgid(proc.pid) == proc.pid  # leads its group: old arm fired here
            session = SimpleNamespace(systemd_unit="", _owned_pgid=None, host_start_time=real_start + 1)
            # A stub Popen keeps the wait tail from parking 5s on the still-live child.
            stub = SimpleNamespace(pid=proc.pid, wait=lambda timeout=None: None)

            ProcessRegistry()._reap_untracked(session, stub)

            assert not _wait_for_pid_exit(proc.pid, timeout=0.5)
            assert proc.poll() is None
        finally:
            proc.kill()
            proc.wait()
