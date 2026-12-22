"""``_watch_submitter`` must die when the submitter's evidence is CLEARED, not only when it
is seen dead (t_1f90d09f F1).

``reap_terminal_workers`` kills the dispatcher's submitter and then NULLs
``task_runs.worker_pid`` — the watcher's original ``row[0]`` truthiness test reads NULL as
"pid not yet recorded" (the boot case it must tolerate), so a reaped run's bound interpreter
lived on as a zombie (78 minutes of paid inference on the proven card). The watcher now
remembers the first non-null pid it saw; evidence cleared after having been seen, with that
pid dead, is death. A live remembered pid beside a NULLed column must NOT kill the watcher
(the reclaim path NULLs the column while the worker may still be alive; liveness is the
authority).

Event-synced (tests/AGENTS: no sleep-based timing): the tick counter wraps the watcher's
sqlite connection (each execute == one poll) and the liveness probe is a recording spy —
synchronization is on probe/tick/exit counts, never on wall-clock windows.
"""
import os
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.waiting import wait_until


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _sleeper():
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(0.2)  # settle so the first liveness probe sees a fully-spawned child
    return proc


def _running_card_with_recorded_submitter(conn, submitter_pid):
    tid = kb.create_task(conn, title="watched", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, submitter_pid)
    return tid, run_id


class _Harness:
    """Run ``_watch_submitter`` in-process with observable ticks, a recording liveness spy,
    and a captured ``os._exit`` (the hard-exit under test must not kill pytest)."""

    def __init__(self, monkeypatch):
        self.ticks = 0
        self.probes = []
        self.exits = []
        self._real_alive = kbd._worker_alive
        self._real_connect = sqlite3.connect
        harness = self

        class _Conn:
            def __init__(self, *a, **kw):
                self._c = harness._real_connect(*a, **kw)

            def execute(self, *a, **kw):
                harness.ticks += 1
                return self._c.execute(*a, **kw)

            def close(self):
                self._c.close()

        # Scoped to the watcher module's own ``sqlite3`` name — patching sqlite3.connect
        # globally would break hermes_cli.sqlite_safe_read's tracking-connection wrapper.
        import gateway.session_kanban as sk

        class _SkSqlite:
            Error = sqlite3.Error

            @staticmethod
            def connect(*a, **kw):
                return _Conn(*a, **kw)

        monkeypatch.setattr(sk, "sqlite3", _SkSqlite)

        def spy(pid, started_at):
            self.probes.append((pid, started_at))
            return self._real_alive(pid, started_at)

        monkeypatch.setattr(kbd, "_worker_alive", spy)
        monkeypatch.setattr(os, "_exit", lambda code: self.exits.append(code))
        # Fresh tick event per harness so teardown can END the watcher thread: a leaked
        # watcher from a prior test keeps probing and books exits into the next harness.
        self._done = threading.Event()
        import gateway.session_kanban as sk
        monkeypatch.setattr(sk, "_TURNS_DONE", self._done)

    def stop(self):
        """End the watcher loop (the daemon thread exits on its next tick)."""
        self._done.set()

    def start(self, run_id):
        from gateway.session_kanban import _watch_submitter
        _watch_submitter(Path(str(kb.kanban_db_path(board="default"))), run_id)

    def null_evidence(self, run_id):
        conn = kbc.connect()
        try:
            conn.execute("UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL "
                         "WHERE id=?", (run_id,))
            conn.commit()
        finally:
            conn.close()


def test_reaped_submitter_terminates_the_bound_interpreter(conn, monkeypatch):
    """Submitter killed + evidence NULLed (the reap): the watcher hard-exits, not lives on."""
    submitter = _sleeper()
    _tid, run_id = _running_card_with_recorded_submitter(conn, submitter.pid)
    h = _Harness(monkeypatch)
    h.start(run_id)
    # Event sync 1: the liveness probe fired — the watcher has RECORDED the pid at least once.
    wait_until(lambda: len(h.probes) >= 1, timeout=15,
               what="watcher records the non-null submitter pid")
    # Simulate the reaper: kill the submitter, then NULL the evidence (the race the old code lost).
    submitter.terminate()
    submitter.wait(timeout=5)
    h.null_evidence(run_id)
    # Event sync 2: the exit is booked by the watcher thread's own probe pass.
    wait_until(lambda: len(h.exits) >= 1, timeout=20,
               what="watcher exits after the submitter's evidence is cleared")
    h.stop()
    assert h.exits and set(h.exits) == {1}, \
        f"hard-exit(1) like the dead-pid path (got {h.exits})"


def test_live_submitter_with_cleared_evidence_is_not_killed(conn, monkeypatch):
    """A NULLed column beside a still-living remembered pid is reclaim noise, not death:
    liveness remains the sole authority (never false-kill a working attempt)."""
    submitter = _sleeper()
    h = _Harness(monkeypatch)
    try:
        _tid, run_id = _running_card_with_recorded_submitter(conn, submitter.pid)
        h.start(run_id)
        wait_until(lambda: len(h.probes) >= 1, timeout=15, what="pid recorded")
        h.null_evidence(run_id)
        # Event sync: several further probe passes with the column NULLed...
        wait_until(lambda: len(h.probes) >= 4, timeout=20,
                   what="watcher keeps probing the remembered live pid")
        assert h.exits == [], "live remembered pid: must NOT hard-exit"
        assert h.probes[-1][0] == submitter.pid, "probes carry the remembered pid, not None"
    finally:
        h.stop()
        submitter.kill()
        submitter.wait(timeout=5)


def test_boot_case_null_before_first_record_is_tolerated(conn, monkeypatch):
    """The case the docstring guards: pid not yet recorded at bind — the watcher polls
    quietly (seen stays None), never probes, never exits."""
    tid = kb.create_task(conn, title="unrecorded", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)  # worker_pid still NULL
    h = _Harness(monkeypatch)
    h.start(run_id)
    wait_until(lambda: h.ticks >= 3, timeout=20, what="watcher ticks with no pid recorded")
    h.stop()
    assert h.probes == [], "nothing recorded yet: no liveness probe (seen stays None)"
    assert h.exits == []
