"""Invariant: a worker that outlives its own terminal transition is still
reachable and gets reaped by the dispatcher (issue #111791).

``complete_task`` wipes ``tasks.worker_pid`` and the ``running``-only reclaim
sweeps never look at a ``done`` card again, so a worker that called
``kanban_complete`` and then hung (holding deleted ``state.db`` sidecar fds)
was invisible to every command. The closed ``task_runs`` row now keeps the pid
and its spawn fingerprint, and ``reap_terminal_workers`` ends such a worker on
the next tick — never a recycled PID, never a legacy row without a fingerprint.

The run's bound interpreter (``worker_bound``, a separate process session from
the launcher) is ended too: by its own ``_watch_submitter``, else by a signal.
The row's pid evidence is cleared only once it is gone or has recorded its
result, because clearing it earlier would disarm that watcher.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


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
    time.sleep(0.2)
    return proc


def _completed_card_with_worker(conn, proc, *, ended_ago: int = 600) -> tuple[str, int]:
    tid = kb.create_task(conn, title="finished", assignee="coder")
    kb.claim_task(conn, tid, claimer=kb._claimer_id())
    run_id = kb._current_run_id(conn, tid)
    kbd._set_worker_pid(conn, tid, proc.pid)
    assert kb.complete_task(conn, tid, result="done", expected_run_id=run_id) is True
    # Default: the run closed long enough ago that the reaper's grace window has passed.
    conn.execute("UPDATE task_runs SET ended_at = ended_at - ? WHERE id=?", (ended_ago, run_id))
    return tid, run_id


def test_worker_alive_after_completion_is_reaped_on_dispatch_tick(conn):
    proc = _sleeper()
    try:
        tid, run_id = _completed_card_with_worker(conn, proc)
        # The evidence the running-only sweeps lost lives on the closed run row.
        run = conn.execute("SELECT worker_pid, worker_started_at, ended_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["ended_at"] is not None and run["worker_pid"] == proc.pid and run["worker_started_at"] is not None

        result = kbd.dispatch_once(conn, spawn_fn=lambda *a, **k: 0, dry_run=True, max_spawn=0)

        assert result.reaped_terminal_workers == [tid]
        assert proc.wait(timeout=10) is not None
        run = conn.execute("SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None and run["worker_started_at"] is None
        kinds = [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (tid,))]
        assert "terminal_worker_reaped" in kinds
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_recycled_pid_and_legacy_row_are_never_signalled(conn):
    stranger = _sleeper()
    legacy = _sleeper()
    try:
        _tid, run_id = _completed_card_with_worker(conn, stranger)
        # PID reuse: the recorded fingerprint belongs to a process that no longer exists.
        conn.execute("UPDATE task_runs SET worker_started_at = worker_started_at - 1000000 WHERE id=?", (run_id,))
        _, legacy_run = _completed_card_with_worker(conn, legacy)
        conn.execute("UPDATE task_runs SET worker_started_at = NULL WHERE id=?", (legacy_run,))

        assert kbd.reap_terminal_workers(conn) == []

        assert stranger.poll() is None and legacy.poll() is None
        # Stale evidence is dropped so the row is not rescanned; the legacy row is left alone.
        assert conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()["worker_pid"] is None
        assert conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (legacy_run,)).fetchone()["worker_pid"] == legacy.pid
    finally:
        for p in (stranger, legacy):
            p.kill()
            p.wait()


def test_fresh_terminal_run_is_left_alone_until_grace_passes(conn):
    """A worker is still alive for a moment after its own kanban_complete returns
    (final turn, session persistence): a just-closed run is not signalled."""
    proc = _sleeper()
    signals = []

    def signal_fn(pid, sig):
        signals.append((pid, sig))
        os.kill(pid, sig)

    try:
        tid, run_id = _completed_card_with_worker(conn, proc, ended_ago=0)

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == []

        assert signals == [] and proc.poll() is None
        run = conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] == proc.pid  # evidence kept for a later tick
        conn.execute(
            "UPDATE task_runs SET ended_at = ended_at - ? WHERE id=?",
            (kbd.TERMINAL_WORKER_REAP_GRACE_SECONDS, run_id),
        )
        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == [tid]
        assert [pid for pid, _ in signals] == [proc.pid]
    finally:
        proc.kill()
        proc.wait()


def test_one_failing_row_does_not_abort_the_sweep(conn):
    """A signal failure on one run is logged and skipped; the other rows are still reaped."""
    broken, healthy = _sleeper(), _sleeper()
    try:
        _completed_card_with_worker(conn, broken)
        tid, _ = _completed_card_with_worker(conn, healthy)

        def signal_fn(pid, sig):
            if pid == broken.pid:
                raise RuntimeError("boom")
            healthy.kill()

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == [tid]
    finally:
        for p in (broken, healthy):
            p.kill()
            p.wait()


def _record_worker_bound(conn, tid, run_id, proc, *, fingerprint=None):
    """Bind ``proc`` as the run's interpreter, as ``bind_worker_context`` records it."""
    claim = conn.execute("SELECT claim_lock FROM task_runs WHERE id=?", (run_id,)).fetchone()["claim_lock"]
    started = fingerprint if fingerprint is not None else kbd._process_fingerprint(proc.pid)
    assert started, "fingerprint capture failed: the test would exercise the legacy path"
    kb._append_event(conn, tid, "worker_bound",
                     {"pid": proc.pid, "claim_lock": claim, "started_at": started}, run_id=run_id)


def test_bound_interpreter_outliving_the_run_is_reaped_too(conn):
    """Regression: the launcher is dead while the interpreter bound to
    the run — a separate process session — still executes. Clearing the launcher's
    evidence alone disarms ``_watch_submitter`` and strands the worker; the bound
    interpreter must be signalled before the row's evidence is cleared."""
    launcher, bound = _sleeper(), _sleeper()
    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        launcher.kill()
        launcher.wait()  # the launcher died while the bound interpreter lives on
        _record_worker_bound(conn, tid, run_id, bound)

        assert kbd.reap_terminal_workers(conn) == [tid]

        assert bound.wait(timeout=10) is not None
        run = conn.execute("SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None and run["worker_started_at"] is None
        kinds = [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (tid,))]
        assert "terminal_worker_reaped" in kinds
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_live_launcher_and_bound_interpreter_are_both_signalled(conn):
    launcher, bound = _sleeper(), _sleeper()
    signals = []

    def signal_fn(pid, sig):
        signals.append((pid, sig))
        os.kill(pid, sig)

    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        _record_worker_bound(conn, tid, run_id, bound)

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == [tid]
        assert sorted(pid for pid, _ in signals) == sorted((launcher.pid, bound.pid))
        assert launcher.wait(timeout=10) is not None and bound.wait(timeout=10) is not None
        run = conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None  # cleared only once both are gone
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_dead_launcher_and_dead_bound_interpreter_are_just_cleared(conn):
    launcher, bound = _sleeper(), _sleeper()
    signals = []

    def signal_fn(pid, sig):
        signals.append((pid, sig))

    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        _record_worker_bound(conn, tid, run_id, bound)
        for p in (launcher, bound):
            p.kill()
            p.wait()

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == []
        assert signals == []
        run = conn.execute("SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None and run["worker_started_at"] is None
        kinds = [r["kind"] for r in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (tid,))]
        assert "terminal_worker_reaped" not in kinds
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.platforms("posix")
def test_bound_pid_dying_before_the_signal_is_idempotent(conn):
    """The interpreter dies between the reaper's liveness snapshot and its signal: the
    ESRCH from the reaper's own kill delivery is absorbed and the row is still cleared."""
    launcher, bound = _sleeper(), _sleeper()

    def signal_fn(pid, sig):
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)  # reap it, so the reaper's own delivery below hits a gone pid
        os.kill(pid, sig)

    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        _record_worker_bound(conn, tid, run_id, bound)

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == [tid]
        assert launcher.poll() is not None and bound.poll() is not None

        run = conn.execute("SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] is None and run["worker_started_at"] is None
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_unverified_bound_interpreter_is_held_not_signalled(conn):
    """A bound pid whose identity cannot be proven is never signalled, and the row's
    evidence is held for a later tick instead of being cleared beside a live worker."""
    launcher, bound = _sleeper(), _sleeper()
    signals = []

    def signal_fn(pid, sig):
        signals.append((pid, sig))

    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        launcher.kill()
        launcher.wait()
        _record_worker_bound(conn, tid, run_id, bound, fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == []

        assert signals == [] and bound.poll() is None
        run = conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()
        assert run["worker_pid"] == launcher.pid  # evidence held for a later tick
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.parametrize("fingerprint", [{"started_at": ""}, {}])
def test_bound_interpreter_without_fingerprint_is_never_signalled(conn, fingerprint):
    """A worker_bound event missing started_at must never signal a bare pid."""
    launcher, bound = _sleeper(), _sleeper()
    signals = []

    def signal_fn(pid, sig):
        signals.append((pid, sig))

    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        launcher.kill()
        launcher.wait()
        kb._append_event(conn, tid, "worker_bound",
                         {"pid": bound.pid, **fingerprint}, run_id=run_id)

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == []
        assert signals == [] and bound.poll() is None
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_interpreter_that_ended_its_turns_is_left_to_shut_down(conn):
    """After ``worker_result`` no turn runs any more; the interpreter may still be saving the session."""
    launcher, bound = _sleeper(), _sleeper()
    signals = []
    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        launcher.kill()
        launcher.wait()
        _record_worker_bound(conn, tid, run_id, bound)
        kb._append_event(conn, tid, "worker_result", {"pid": bound.pid, "exit_code": 0}, run_id=run_id)

        assert kbd.reap_terminal_workers(conn, signal_fn=lambda pid, sig: signals.append(pid)) == []

        assert signals == [] and bound.poll() is None
        assert conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()["worker_pid"] is None
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_interpreter_that_ends_its_turns_during_the_wait_is_left_to_shut_down(conn, monkeypatch):
    launcher, bound = _sleeper(), _sleeper()
    signals = []
    try:
        tid, run_id = _completed_card_with_worker(conn, launcher)
        launcher.kill()
        launcher.wait()
        _record_worker_bound(conn, tid, run_id, bound)

        def finish_while_waiting(_seconds):
            if kb._latest_event(conn, tid, "worker_result", run_id) is None:
                kb._append_event(conn, tid, "worker_result", {"pid": bound.pid, "exit_code": 0}, run_id=run_id)

        monkeypatch.setattr(kbd.time, "sleep", finish_while_waiting)
        assert kbd.reap_terminal_workers(conn, signal_fn=lambda pid, sig: signals.append(pid)) == []

        assert signals == []
        monkeypatch.undo()
        assert bound.poll() is None
        assert kb._latest_event(conn, tid, "worker_result", run_id) is not None  # it did finish during the wait
        assert conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()["worker_pid"] is None
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()


_WATCHING_INTERPRETER = """
import sys, time
from pathlib import Path
from gateway.session_kanban import _watch_submitter
_watch_submitter(Path(sys.argv[1]), int(sys.argv[2]))
print("watching", flush=True)
time.sleep(120)
"""


@pytest.mark.parametrize("launcher_already_dead", [False, True])
def test_a_watching_interpreter_exits_by_itself_when_its_launcher_is_gone(conn, launcher_already_dead):
    """The interpreter's own watcher ends it once the launcher dies, as long as the run row still
    names the launcher: the reaper keeps the row until then and has no need to signal."""
    launcher, signals = _sleeper(), []

    def signal_fn(pid, sig):
        signals.append(pid)
        os.kill(pid, sig)

    tid, run_id = _completed_card_with_worker(conn, launcher)
    bound = subprocess.Popen(
        [sys.executable, "-c", _WATCHING_INTERPRETER, str(kb.kanban_db_path(board="default")), str(run_id)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, start_new_session=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    try:
        assert bound.stdout.readline().strip() == "watching"
        _record_worker_bound(conn, tid, run_id, bound)
        if launcher_already_dead:
            launcher.kill()
            launcher.wait()

        assert kbd.reap_terminal_workers(conn, signal_fn=signal_fn) == [tid]

        assert signals == ([] if launcher_already_dead else [launcher.pid])
        assert bound.wait(timeout=10) == 1  # the watcher's exit, not a signal
        assert conn.execute("SELECT worker_pid FROM task_runs WHERE id=?", (run_id,)).fetchone()["worker_pid"] is None
    finally:
        for p in (launcher, bound):
            if p.poll() is None:
                p.kill()
                p.wait()
        bound.stdout.close()
