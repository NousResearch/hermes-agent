"""Foreground terminal execute must return when the inner wait loop wedges.

#94285: a hung ``_wait_for_process`` (Windows pipe/poll, blocked loop thread)
silently disabled every asyncio timer in the process. ``execute()`` now
bounds spawn+wait with ``run_bounded_sync`` so the wall-clock deadline
survives a wedged wait, and ``on_timeout`` kills the process tree.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import terminal_backends.environment as base_mod
import terminal_backends.local as local_mod
from terminal_backends import foreground_cleanup
from terminal_backends.local import LocalEnvironment


@pytest.mark.platforms("linux")
def test_retired_descendant_lookup_closes_pidfd_without_signaling(monkeypatch):
    owner = foreground_cleanup.ForegroundCleanup(4.0)
    actions = []
    finished = threading.Event()

    def is_running():
        owner.retire()  # The identity lookup may return only after the caller has left.
        return True

    monkeypatch.setattr(foreground_cleanup, "os", SimpleNamespace(
        pidfd_open=lambda pid: actions.append(("open", pid)) or 123,
        close=lambda fd: actions.append(("close", fd)),
    ))
    monkeypatch.setattr(foreground_cleanup, "signal", SimpleNamespace(
        SIGKILL=signal.SIGKILL, pidfd_send_signal=lambda *args: actions.append(("signal", args)),
    ))
    child = SimpleNamespace(pid=424242, is_running=is_running)

    def kill():
        try:
            foreground_cleanup.kill_snapshotted_child(child)
        finally:
            finished.set()

    owner.run(kill)
    assert finished.wait(3)
    assert actions == [("open", 424242), ("close", 123)]


@pytest.mark.platforms("linux")
def test_timeout_retires_cleanup_before_a_blocked_snapshot_can_signal(monkeypatch):
    """A timed-out discovery must neither restart nor target a recycled group."""
    monkeypatch.setattr(base_mod, "_EXECUTE_WAIT_BOUND_GRACE_S", 0.25)
    monkeypatch.setattr(base_mod, "_FOREGROUND_CLEANUP_BUDGET_S", 0.5)
    entered = threading.Event()
    resume = threading.Event()
    returned = threading.Event()
    killed = []
    snapshots = []
    results = []
    pgid = 424242
    original = object()
    replacement = object()
    generation = original
    proc = SimpleNamespace(pid=pgid, _hermes_pgid=pgid, _hermes_pgid_start=10,
                           poll=lambda: None, stdout=None)

    def snapshot(_pid):
        snapshots.append(threading.current_thread())
        entered.set()
        assert resume.wait(5)
        return []

    def signal_group(target, sig):
        killed.append((generation, target, sig))
        raise ProcessLookupError

    env = LocalEnvironment()
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: proc)
    monkeypatch.setattr(local_mod, "_snapshot_descendants", snapshot)
    monkeypatch.setattr(local_mod, "_leader_is_ours", lambda *_a: True)
    monkeypatch.setattr(local_mod.os, "getpgid", lambda _pid: pgid)
    monkeypatch.setattr(local_mod.os, "killpg", signal_group)
    monkeypatch.setattr("agent.deadline.kill_process_tree", lambda pid: killed.append((generation, pid, "tree")))

    def execute():
        results.append(env.execute("sleep 30", timeout=1))
        returned.set()

    caller = threading.Thread(target=execute, daemon=True)
    caller.start()
    try:
        assert entered.wait(4), "terminal timeout never entered process-tree discovery"
        assert returned.wait(2), "a blocked discovery held execute past its cleanup deadline"
        assert results[0]["returncode"] == 124
        assert results[0]["hermes_timed_out"] is True
        generation = replacement  # the kernel may now assign the same PGID to a new command
    finally:
        resume.set()
        caller.join(5)
        for worker in set(snapshots):
            worker.join(5)
    assert len(snapshots) == 1
    assert not killed, "expired cleanup signalled after the caller had returned"


@pytest.mark.platforms("linux")
def test_timeout_keeps_group_leader_unreaped_until_signal(monkeypatch):
    """A concurrent poll cannot release the numeric group ID before killpg uses it."""
    from terminal_backends.foreground_cleanup import ForegroundCleanup

    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE, start_new_session=True,
    )
    stdin = proc.stdin
    assert stdin is not None
    group_signals = []
    real_killpg = os.killpg

    def signal_group(pgid, sig):
        if pgid == proc.pid and sig == signal.SIGTERM:
            # Let the original child exit after discovery. waitid observes the
            # exit without reaping, so the competing poll is the only reaper.
            stdin.close()
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
            group_signals.append(proc.poll())
        return real_killpg(pgid, sig)

    try:
        monkeypatch.setattr(local_mod.os, "killpg", signal_group)
        ForegroundCleanup(4.0).run(lambda: local_mod._kill_process_group_posix(proc))
        assert group_signals == [None], "cleanup let a concurrent poll free the original PGID"
        assert proc.wait(timeout=2) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        stdin.close()


@pytest.mark.platforms("linux")
def test_timeout_escalates_after_the_group_leader_exits(monkeypatch):
    """A child ignoring TERM must still receive KILL after its shell exits."""
    from terminal_backends.foreground_cleanup import ForegroundCleanup

    proc = subprocess.Popen(
        ["bash", "-c", "(trap '' TERM; echo ready; exec sleep 30) & wait"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, start_new_session=True,
    )
    stdout = proc.stdout
    assert stdout is not None
    signals = []
    real_killpg = os.killpg

    def signal_group(pgid, sig):
        if pgid == proc.pid and sig != 0:
            signals.append(sig)
        return real_killpg(pgid, sig)

    try:
        assert stdout.readline() == b"ready\n"
        monkeypatch.setattr(local_mod.os, "killpg", signal_group)
        ForegroundCleanup(4.0).run(lambda: local_mod._kill_process_group_posix(proc))
        assert signals == [signal.SIGTERM, signal.SIGKILL]
    finally:
        try:
            real_killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=2)
        stdout.close()


def test_late_spawn_is_cleaned_up_after_execute_has_returned(monkeypatch):
    """A child first published after the backstop retires still has one owner."""
    env = LocalEnvironment()
    spawning, resume, killed = threading.Event(), threading.Event(), threading.Event()
    proc = SimpleNamespace(pid=424242, poll=lambda: None, stdout=None)
    targets = []

    def run_bash(*_args, **_kwargs):
        spawning.set()
        assert resume.wait(5)
        return proc

    def kill(target):
        targets.append(target)
        killed.set()

    monkeypatch.setattr(base_mod, "_EXECUTE_WAIT_BOUND_GRACE_S", 0.25)
    monkeypatch.setattr(env, "_run_bash", run_bash)
    monkeypatch.setattr(env, "_kill_process", kill)
    try:
        result = env.execute("sleep 30", timeout=1)
        assert spawning.is_set()
        assert result["returncode"] == 124
        assert not killed.is_set()
    finally:
        resume.set()
    assert killed.wait(3), "the command spawned after the backstop lost its cleanup owner"
    assert targets == [proc]


def test_execute_returns_when_wait_loop_never_returns(monkeypatch):
    """A wedged inner wait cannot hold execute() past timeout + grace."""
    monkeypatch.setattr(base_mod, "_EXECUTE_WAIT_BOUND_GRACE_S", 0.05)

    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=424242)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)

    def _hang(*_a, **_k):
        time.sleep(30)
        return {"output": "late", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _hang)
    killed: list = []
    monkeypatch.setattr(env, "_kill_process", lambda proc: killed.append(("kill", proc)))
    monkeypatch.setattr(
        "agent.deadline.kill_process_tree",
        lambda pid, **_k: killed.append(("tree", pid)),
    )
    monkeypatch.setattr(env, "_update_cwd", lambda _result, **_k: None)

    start = time.monotonic()
    result = env.execute("sleep 30", timeout=1)
    elapsed = time.monotonic() - start

    assert elapsed < 4.0, f"execute hung {elapsed:.1f}s past the 1s bound"
    assert result["returncode"] == 124
    assert "timed out" in result["output"].lower()
    assert ("kill", fake_proc) in killed
    assert killed == [("kill", fake_proc)]


def test_execute_parent_interrupt_still_kills_wait_on_deadline_worker(monkeypatch):
    """/stop targets the tool-worker tid; the deadline worker must honor it."""
    from tools.context import set_interrupt, is_interrupted

    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=None, poll=lambda: None, stdout=None)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)

    seen = {"parent": False}

    def _wait(_proc, timeout=120, *, bounded_capture=False, watch_interrupt_tid=None, **_kwargs):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            from tools.context import is_thread_interrupted

            if is_interrupted() or is_thread_interrupted(watch_interrupt_tid):
                seen["parent"] = True
                return {"output": "[Command interrupted]", "returncode": 130}
            time.sleep(0.02)
        return {"output": "missed interrupt", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _wait)
    monkeypatch.setattr(env, "_kill_process", lambda _proc: None)
    monkeypatch.setattr(env, "_update_cwd", lambda _result, **_k: None)

    parent_tid = __import__("threading").get_ident()

    def _interrupt_soon():
        time.sleep(0.05)
        set_interrupt(True, thread_id=parent_tid)

    import threading

    interrupter = threading.Thread(target=_interrupt_soon, daemon=True)
    interrupter.start()
    try:
        result = env.execute("sleep 30", timeout=5)
    finally:
        interrupter.join(timeout=5)
        set_interrupt(False, thread_id=parent_tid)

    assert seen["parent"] is True
    assert result["returncode"] == 130


def test_execute_worker_sees_caller_activity_callback(monkeypatch):
    """Heartbeats must fire on the deadline worker, not only the tool thread."""
    env = LocalEnvironment()
    fake_proc = SimpleNamespace(pid=None)
    monkeypatch.setattr(env, "_run_bash", lambda *a, **k: fake_proc)
    seen = {"cb": "unset"}

    def _wait(*_a, **_k):
        seen["cb"] = base_mod.get_activity_callback()
        return {"output": "ok", "returncode": 0}

    monkeypatch.setattr(env, "_wait_for_process", _wait)
    monkeypatch.setattr(env, "_update_cwd", lambda _r, **_k: None)

    def _cb(_msg):
        pass

    base_mod.set_activity_callback(_cb)
    try:
        result = env.execute("echo ok", timeout=5)
    finally:
        base_mod.set_activity_callback(None)

    assert result["returncode"] == 0
    assert seen["cb"] is _cb
