"""Tests: reclaim paths are claim-lock-aware so they can't desync a re-claimed
task (issue #36910).

A stale crash/stale-claim/max-runtime reclaim, computed from a snapshot of an
OLD worker, used to reset ``tasks.status`` back to ``ready`` with only a
``WHERE status='running'`` guard. If the task had since been reclaimed AND
re-claimed by a NEW worker (new run, new claim_lock, live pid), that stale
UPDATE clobbered the live task: ``tasks.status='ready'`` while the new
``task_runs.status='running'`` and the worker kept executing — the board showed
the task in the Ready lane and the dispatcher could treat live work as
available. The reset is now gated on the snapshot's ``claim_lock`` (and pid),
so it only fires when the task is still owned by the worker the reclaim was
computed for.
"""

from __future__ import annotations

import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def test_stale_crash_reset_rejected_for_reclaimed_task(conn):
    """A reset carrying an OLD worker's claim_lock must NOT clobber a task
    that has since been re-claimed by a new worker."""
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="desync", assignee="w")

    # Worker A claims, then dies.
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    dead = subprocess.Popen(["true"])
    dead.wait()
    kbd._set_worker_pid(conn, tid, dead.pid)
    old = conn.execute(
        "SELECT claim_lock, worker_pid FROM tasks WHERE id=?", (tid,)
    ).fetchone()

    # Reclaim + re-claim by worker B (alive).
    conn.execute(
        "UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL, "
        "worker_pid=NULL, current_run_id=NULL WHERE id=?",
        (tid,),
    )
    conn.commit()
    kb.claim_task(conn, tid, claimer=f"{host}:B")
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        kbd._set_worker_pid(conn, tid, sleeper.pid)

        # The stale reset for worker A — same shape as the guarded UPDATE in
        # detect_crashed_workers — must reject (rowcount 0) because B owns it.
        cur = conn.execute(
            "UPDATE tasks SET status='ready', claim_lock=NULL, "
            "claim_expires=NULL, worker_pid=NULL "
            "WHERE id=? AND status='running' AND worker_pid=? AND claim_lock IS ?",
            (tid, old["worker_pid"], old["claim_lock"]),
        )
        conn.commit()
        assert cur.rowcount == 0, "stale reclaim wrongly clobbered the re-claimed task"

        final = conn.execute(
            "SELECT status, claim_lock FROM tasks WHERE id=?", (tid,)
        ).fetchone()
        assert final["status"] == "running"
        assert final["claim_lock"] == f"{host}:B"
    finally:
        sleeper.terminate()


def test_genuine_crash_still_reclaims(conn):
    """When the claim_lock still matches the dead worker, the crash reclaim
    fires normally — the guard must not break the legitimate path."""
    host = kb._claimer_id().split(":", 1)[0]
    tid = kb.create_task(conn, title="legit", assignee="w")
    kb.claim_task(conn, tid, claimer=f"{host}:A")
    dead = subprocess.Popen(["true"])
    dead.wait()
    kbd._set_worker_pid(conn, tid, dead.pid)
    # Rewind started_at so the launch grace window doesn't skip the check.
    conn.execute("UPDATE tasks SET started_at = started_at - 9999 WHERE id=?", (tid,))
    conn.execute(
        "UPDATE task_runs SET started_at = started_at - 9999 WHERE task_id=?", (tid,)
    )
    conn.commit()
    kbd._record_worker_exit(dead.pid, 1 << 8)  # nonzero exit → crash

    crashed = kbd.detect_crashed_workers(conn)
    assert tid in crashed
    final = conn.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()
    assert final["status"] in ("ready", "blocked", "todo")


@pytest.mark.parametrize("outcome", ["timed_out", "crashed", "reclaimed"])
@pytest.mark.parametrize("max_retries", [1, 2])
def test_reclaim_accounts_before_a_successor_can_claim(conn, monkeypatch, outcome, max_retries):
    tid = kb.create_task(conn, title="reclaim accounting", assignee="w",
                         max_retries=max_retries, max_runtime_seconds=1)
    old = kb.claim_task(conn, tid, claimer=f"{kb._host_prefix()}old")
    assert old is not None
    old_run_id = old.current_run_id
    successor_lock = f"{kb._host_prefix()}successor"
    pid = 12345
    monkeypatch.setattr(kb, "_pid_alive", lambda _: False)
    monkeypatch.setattr(kbd, "_process_fingerprint", lambda _: "old-worker")
    kbd._set_worker_pid(conn, tid, pid, run_id=old_run_id, claim_lock=old.claim_lock)
    conn.execute("UPDATE tasks SET started_at = started_at - 60, claim_expires = 1 WHERE id = ?", (tid,))
    conn.execute("UPDATE task_runs SET started_at = started_at - 60 WHERE id = ?", (old_run_id,))
    conn.commit()

    def signal_dead_worker(target_pid, _signum):
        assert target_pid == pid
        raise ProcessLookupError

    def snapshot(db):
        return (
            dict(db.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()),
            [dict(row) for row in db.execute("SELECT * FROM task_runs WHERE task_id = ? ORDER BY id", (tid,))],
            [dict(row) for row in db.execute("SELECT * FROM task_events WHERE task_id = ? ORDER BY id", (tid,))],
        )

    write_txn = kb.write_txn
    at_claim_boundary = []
    with kbc.connect_closing() as contender:
        @contextmanager
        def claim_at_reclaim_commit(db, **kwargs):
            with write_txn(db, **kwargs):
                yield
            if db is not conn or db.in_transaction or at_claim_boundary:
                return
            run = contender.execute("SELECT outcome FROM task_runs WHERE id = ?", (old_run_id,)).fetchone()
            if run["outcome"] != outcome:
                return
            # A separate writer acts at the first commit that exposes the
            # closed run, before the original sweep resumes after that commit.
            claimed = kb.claim_task(contender, tid, claimer=successor_lock)
            at_claim_boundary.append((claimed, snapshot(contender)))

        monkeypatch.setattr(kb, "write_txn", claim_at_reclaim_commit)
        if outcome == "timed_out":
            assert kbd.enforce_max_runtime(conn, signal_fn=signal_dead_worker) == [tid]
        elif outcome == "crashed":
            assert kbd.detect_crashed_workers(conn) == [tid]
        else:
            assert kb.release_stale_claims(conn, signal_fn=signal_dead_worker) == 1

        [(claimed, before)] = at_claim_boundary
        assert snapshot(contender) == before
        task, runs, events = before
        assert task["consecutive_failures"] == 1
        assert task["last_failure_error"]
        assert runs[0]["id"] == old_run_id
        assert runs[0]["outcome"] == outcome
        assert runs[0]["ended_at"] is not None
        assert [(e["kind"], e["run_id"]) for e in events if e["kind"] == outcome] == [
            (outcome, old_run_id),
        ]
        gave_up = [e for e in events if e["kind"] == "gave_up"]
        if max_retries == 1:
            assert claimed is None
            assert task["status"] == "blocked"
            assert task["current_run_id"] is None and task["claim_lock"] is None
            assert len(runs) == 1
            assert len(gave_up) == 1
        else:
            assert claimed is not None
            assert task["status"] == "running"
            assert task["claim_lock"] == successor_lock
            assert task["current_run_id"] == claimed.current_run_id != old_run_id
            assert len(runs) == 2
            assert runs[1]["id"] == claimed.current_run_id
            assert runs[1]["status"] == "running" and runs[1]["ended_at"] is None
            assert runs[1]["claim_lock"] == successor_lock
            assert not gave_up
