"""A recycled worker PID is never mistaken for our worker.

``tasks.worker_pid`` survives a reboot; the number can then belong to an unrelated process. Every
liveness decision (extend/defer the claim) and every kill (SIGTERM/SIGKILL on timeout or reclaim)
must require the spawn-time start fingerprint to match, never bare PID existence.
"""

import os
import signal
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        yield conn
    finally:
        conn.close()


def _claimed_running(conn, *, pid: int, started_at, max_runtime=None) -> str:
    tid = kb.create_task(conn, title="job", assignee="worker", max_runtime_seconds=max_runtime)
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, pid)
    old = int(time.time()) - 3600
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_started_at = ?, started_at = ?, claim_expires = ? WHERE id = ?",
                     (started_at, old, old, tid))
        conn.execute("UPDATE task_runs SET started_at = ? WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
                     (old, tid))
    return tid


def test_recycled_pid_is_reclaimed_without_being_signalled(board):
    """Our own live PID with a foreign fingerprint models a post-reboot recycle: the claim is released
    (dead worker), no signal is sent, and max-runtime enforcement does not SIGTERM the stranger either."""
    conn = board
    killed = []
    stranger_fingerprint = 1  # no live process started at tick 1
    tid = _claimed_running(conn, pid=os.getpid(), started_at=stranger_fingerprint, max_runtime=1)

    assert kbd._worker_alive(os.getpid(), stranger_fingerprint) is False
    assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: killed.append((pid, sig)))
    assert killed == []
    task = kb.get_task(conn, tid)
    assert task.status == "ready" and task.worker_pid is None

    tid2 = _claimed_running(conn, pid=os.getpid(), started_at=stranger_fingerprint)
    assert kb.release_stale_claims(conn, signal_fn=lambda pid, sig: killed.append((pid, sig))) == 1
    assert killed == []
    assert kb.get_task(conn, tid2).status == "ready"


def test_matching_fingerprint_keeps_the_live_worker(board):
    """The same PID with ITS OWN fingerprint (recorded at spawn) is our worker: the expired claim is
    extended rather than reclaimed, and the timeout path signals it."""
    from gateway.status import get_process_start_time

    conn = board
    killed = []
    tid = _claimed_running(conn, pid=os.getpid(), started_at=get_process_start_time(os.getpid()))
    assert kbd._worker_alive(os.getpid(), get_process_start_time(os.getpid())) is True
    assert kb.release_stale_claims(conn) == 0
    assert kb.get_task(conn, tid).status == "running"
    kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert "claim_extended" in kinds

    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET max_runtime_seconds = 1 WHERE id = ?", (tid,))
    kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: killed.append((pid, sig)))
    assert killed and killed[0] == (os.getpid(), signal.SIGTERM)


def test_same_pid_and_start_tick_on_another_boot_is_foreign(board, monkeypatch):
    """A row that survived a reboot: the PID AND the boot-relative start tick both match a process on
    this boot (the Linux start time is clock ticks since boot, so that recurs), but the persisted
    instantiation epoch does not. The worker is foreign: claim released, zero signals."""
    from gateway import drain_control

    conn = board
    killed = []
    live_fingerprint = kbd._process_fingerprint(os.getpid())
    assert live_fingerprint is not None and live_fingerprint.split("|", 1)[1] == str(
        __import__("gateway.status", fromlist=["x"]).get_process_start_time(os.getpid()))
    tid = _claimed_running(conn, pid=os.getpid(), started_at=live_fingerprint, max_runtime=1)
    assert kbd._worker_alive(os.getpid(), live_fingerprint) is True

    # Same PID, same start tick, different boot identity.
    other_boot = "deadbeef-boot:1|" + live_fingerprint.split("|", 1)[1]
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_started_at = ? WHERE id = ?", (other_boot, tid))
    assert kbd._worker_alive(os.getpid(), other_boot) is False
    assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: killed.append((pid, sig)))
    assert killed == []
    task = kb.get_task(conn, tid)
    assert task.status == "ready" and task.worker_pid is None

    # The same value re-derived on THIS boot still identifies our worker (the witness is stable
    # within a boot, unlike the recorded epoch of a previous one).
    drain_control.current_instantiation_epoch.cache_clear()
    assert kbd._process_fingerprint(os.getpid()) == live_fingerprint


def test_unverified_fingerprint_capture_never_authorizes_a_signal(board, monkeypatch):
    """Fingerprint capture fails for a new spawn: the row is NOT a legacy NULL row. A live PID under
    it is never SIGTERM/SIGKILLed by any reclaim/timeout path, and the claim is held (not released
    beside the live process); once the PID is gone the claim is reclaimed normally."""
    from gateway import status

    conn = board
    killed = []
    monkeypatch.setattr(status, "_get_process_start_time", lambda pid: None)
    tid = kb.create_task(conn, title="job", assignee="worker", max_runtime_seconds=1)
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    row = conn.execute("SELECT worker_started_at FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["worker_started_at"] == kbd.UNVERIFIED_WORKER_FINGERPRINT
    monkeypatch.undo()
    old = int(time.time()) - 3600
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET started_at = ?, claim_expires = ? WHERE id = ?", (old, old, tid))
        conn.execute("UPDATE task_runs SET started_at = ? WHERE id = (SELECT current_run_id FROM tasks WHERE id = ?)",
                     (old, tid))

    sig = lambda pid, s: killed.append((pid, s))
    assert kbd.enforce_max_runtime(conn, signal_fn=sig) == []
    assert kb.release_stale_claims(conn, signal_fn=sig) == 0
    assert killed == []
    assert kb.get_task(conn, tid).status == "running"
    # An explicit operator reclaim releases the claim (human override) but still sends nothing.
    assert kb.reclaim_task(conn, tid, reason="operator", signal_fn=sig) is True
    assert killed == []

    # The process is gone (a dead PID): the row is reclaimed like any dead worker, still no signal.
    tid2 = kb.create_task(conn, title="job2", assignee="worker")
    kb.claim_task(conn, tid2)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_pid = ?, worker_started_at = ?, claim_expires = ? WHERE id = ?",
                     (os.getpid(), kbd.UNVERIFIED_WORKER_FINGERPRINT, old, tid2))
    monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
    assert kb.release_stale_claims(conn, signal_fn=sig) == 1
    assert killed == [] and kb.get_task(conn, tid2).status == "ready"


def test_unreadable_fingerprint_of_a_live_worker_is_not_a_death(board, monkeypatch):
    """The recorded fingerprint cannot be read back for a while: the live worker keeps its card and gets
    no signal, whichever sweep looks. Once it is readable again the same row times out as usual."""
    from gateway import status

    conn, killed = board, []
    sig = lambda pid, s: killed.append((pid, s))
    fingerprints = (kbd._process_fingerprint(os.getpid()), status.get_process_start_time(os.getpid()))
    tids = [_claimed_running(conn, pid=os.getpid(), started_at=f, max_runtime=1) for f in fingerprints]

    with monkeypatch.context() as unreadable:
        unreadable.setattr(status, "_get_process_start_time", lambda pid: None)
        assert kbd.detect_crashed_workers(conn) == []
        assert kbd.enforce_max_runtime(conn, signal_fn=sig) == []
        assert kbd.detect_stale_running(conn, stale_timeout_seconds=1, signal_fn=sig) == []
        assert kb.release_stale_claims(conn, signal_fn=sig) == 0
        assert killed == []
        assert [kb.get_task(conn, tid).status for tid in tids] == ["running", "running"]

    assert kbd.detect_crashed_workers(conn) == []
    kbd.enforce_max_runtime(conn, signal_fn=sig)
    assert (os.getpid(), signal.SIGTERM) in killed


@pytest.mark.parametrize("escalate", ["reclaim", "timeout"])
def test_worker_that_became_unreadable_after_sigterm_is_held(board, monkeypatch, escalate):
    """The worker ignored SIGTERM and its fingerprint can no longer be read: no SIGKILL by bare number,
    and the card is not released beside the live process."""
    from gateway import status

    conn, killed = board, []
    monkeypatch.setattr(kbd.time, "sleep", lambda _s: None)
    fingerprint = kbd._process_fingerprint(os.getpid())
    tid = _claimed_running(conn, pid=os.getpid(), started_at=fingerprint, max_runtime=1)

    def sig(pid, s):
        killed.append(s)
        monkeypatch.setattr(status, "_get_process_start_time", lambda _pid: None)

    if escalate == "timeout":
        assert kbd.enforce_max_runtime(conn, signal_fn=sig) == []
    else:
        assert kbd.detect_stale_running(conn, stale_timeout_seconds=1, signal_fn=sig) == []
    assert killed == [signal.SIGTERM]
    assert kb.get_task(conn, tid).status == "running"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("unreadable", ["worker", "pid1"])
def test_failed_proc_read_does_not_crash_a_live_worker(board, monkeypatch, unreadable):
    """/proc/<pid>/stat of the worker, or PID 1's part of the boot witness after a dispatcher restart,
    cannot be read: neither is proof that the pid belongs to another process."""
    from pathlib import Path

    from gateway import drain_control

    drain_control.current_instantiation_epoch.cache_clear()
    fingerprint = kbd._process_fingerprint(os.getpid())
    tid = _claimed_running(board, pid=os.getpid(), started_at=fingerprint)
    denied = f"/proc/{os.getpid() if unreadable == 'worker' else 1}/stat"
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def guard(real):
        def read(self, *args, **kwargs):
            if str(self) == denied:
                raise PermissionError(denied)
            return real(self, *args, **kwargs)
        return read

    try:
        with monkeypatch.context() as m:
            m.setattr(Path, "read_bytes", guard(read_bytes))
            m.setattr(Path, "read_text", guard(read_text))
            drain_control.current_instantiation_epoch.cache_clear()
            assert kbd._process_fingerprint(os.getpid()) != fingerprint
            assert kbd.detect_crashed_workers(board) == []
            assert kb.get_task(board, tid).status == "running"
    finally:
        drain_control.current_instantiation_epoch.cache_clear()


@pytest.mark.parametrize(("recorded", "current", "same"), [
    ("boot:13|7", "boot:13|7", True), ("|7", "|7", True), ("boot:|7", "boot:|7", True),
    ("boot:13|7", "other:13|7", False), ("boot:13|7", "boot:14|7", False), ("boot:|7", "other:14|7", False),
    ("boot:13|7", "boot:13|8", False), ("boot:13|7", "boot:|8", False),
    ("boot:13|7", "boot:|7", None), ("boot:13|7", ":13|7", None), ("boot:13|7", "|7", None), ("boot:13|7", None, None),
])
def test_process_stamps_agree(recorded, current, same):
    from hermes_cli.kanban_owner_recovery import process_stamps_agree

    assert process_stamps_agree(recorded, current) is same


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("failed_read", ["NoSuchProcess", "ZombieProcess"])
def test_failed_psutil_read_does_not_crash_a_live_worker(board, monkeypatch, failed_read):
    """psutil raises NoSuchProcess, or answers "zombie", when it cannot read a live process: one such
    moment must not book every running worker of the host as crashed."""
    import psutil

    def status(self):
        if failed_read == "ZombieProcess":
            return psutil.STATUS_ZOMBIE  # what Process.status() makes of a ZombieProcess read error
        raise psutil.NoSuchProcess(self.pid)

    monkeypatch.setattr(psutil.Process, "status", status)
    tid = _claimed_running(board, pid=os.getpid(), started_at=kbd._process_fingerprint(os.getpid()))
    assert kbd.detect_crashed_workers(board) == []
    assert kb.get_task(board, tid).status == "running"
