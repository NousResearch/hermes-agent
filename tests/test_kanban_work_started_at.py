"""Tests for the work_started_at runtime-timer feature (kanban task t_fc0bacd3).

Verifies Blake's 2026-12-23 AUDIT spec (SMALLER version):

* enforce_max_runtime measures ``now - work_started_at``; NULL = not timed
  against the cap.
* ``kanban_start_work`` stamps (and re-stamps) ``work_started_at``.
* The first heartbeat after claim defaults ``work_started_at`` if NULL.
* Migration adds ``work_started_at`` to legacy ``task_runs``.
* A child waiting on a parent handoff is never timed while waiting.
"""

import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _connect(tmp_path: Path) -> sqlite3.Connection:
    return kbc.connect(tmp_path / "kanban.db")


def _claim(conn: sqlite3.Connection, *, max_runtime_seconds: int = 60):
    """Create + claim a task; return (task_id, run)."""
    tid = kb.create_task(
        conn, title="t", assignee="worker", max_runtime_seconds=max_runtime_seconds,
    )
    claimed = kb.claim_task(conn, tid)
    assert claimed is not None
    run = kb.latest_run(conn, tid)
    assert run is not None
    return tid, run


def _set_worker_pid_and_work_started(conn, tid: str, *, pid: int = 999999, work_started_at=None):
    """Set worker_pid (so the task passes the enforce_max_runtime worker filter)
    and optionally work_started_at, on the active run."""
    conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (pid, tid))
    if work_started_at is not None:
        conn.execute(
            "UPDATE task_runs SET work_started_at = ? WHERE id = ?",
            (work_started_at, kb.latest_run(conn, tid).id),
        )
    conn.commit()


def _signalfn():
    called = []

    def fn(pid, sig):
        called.append((pid, sig))

    return fn, called


class TestEnforceMaxRuntime:
    def test_claimed_not_started_is_not_killed(self, tmp_path: Path):
        """Run claimed 10 min ago with no work started and cap 60s is NOT killed."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is None
            # Give it a worker pid so it passes the enforce_max_runtime worker
            # filter; the ONLY reason it must not be killed is work_started_at
            # being NULL.
            _set_worker_pid_and_work_started(conn, tid)
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == []
            assert called == []  # nothing signalled
            assert kb.get_task(conn, tid).status == "running"
        finally:
            conn.close()

    def test_work_started_90s_ago_with_60s_cap_is_killed(self, tmp_path: Path):
        """Work started 90s ago with a 60s cap IS killed."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            _set_worker_pid_and_work_started(
                conn, tid, work_started_at=int(time.time()) - 90,
            )
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == [tid]
            assert called == [(999999, 15)]  # SIGTERM
            run = kb.latest_run(conn, tid)
            assert run.outcome == "timed_out"
        finally:
            conn.close()

    def test_reset_restarts_the_clock(self, tmp_path: Path):
        """Calling kanban_start_work again resets work_started_at to now."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            _set_worker_pid_and_work_started(
                conn, tid, work_started_at=int(time.time()) - 90,
            )
            kb.start_work(conn, tid)  # work_started_at -> now
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is not None
            # Now re-check: elapsed ~0 < 60, not killed.
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == []
            assert called == []
            assert kb.get_task(conn, tid).status == "running"
        finally:
            conn.close()

    def test_work_started_59s_ago_with_60s_cap_is_not_killed(self, tmp_path: Path):
        """Work started 59s ago (under the 60s cap) is NOT killed."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            _set_worker_pid_and_work_started(
                conn, tid, work_started_at=int(time.time()) - 59,
            )
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == []
            assert called == []
            assert kb.get_task(conn, tid).status == "running"
        finally:
            conn.close()

    def test_null_cap_task_not_evaluated(self, tmp_path: Path):
        """A running task with no max_runtime_seconds is never timed out."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=None)
            _set_worker_pid_and_work_started(
                conn, tid, work_started_at=int(time.time()) - 90,
            )
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == []
            assert called == []
        finally:
            conn.close()


class TestStartWork:
    def test_start_work_stamps_and_resets(self, tmp_path: Path):
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is None

            kb.start_work(conn, tid)
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is not None
            first = run.work_started_at

            time.sleep(1.5)
            kb.start_work(conn, tid)  # reset
            run = kb.latest_run(conn, tid)
            assert run.work_started_at > first
        finally:
            conn.close()

    def test_start_work_returns_false_when_not_running(self, tmp_path: Path):
        conn = _connect(tmp_path)
        try:
            tid = kb.create_task(conn, title="t", assignee="worker")
            # never claimed -> no active run
            assert kb.start_work(conn, tid) is False
        finally:
            conn.close()


class TestHeartbeatDefault:
    def test_first_heartbeat_defaults_work_started_at(self, tmp_path: Path):
        """A worker that never calls kanban_start_work is stamped on its first heartbeat."""
        conn = _connect(tmp_path)
        try:
            tid, _ = _claim(conn, max_runtime_seconds=60)
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is None

            # No worker pid needed for heartbeat_worker; it just touches last_heartbeat_at.
            assert kbd.heartbeat_worker(conn, tid) is True
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is not None

            # A second heartbeat does not move it (COALESCE keeps the first stamp).
            first = run.work_started_at
            time.sleep(0.05)
            assert kbd.heartbeat_worker(conn, tid) is True
            run = kb.latest_run(conn, tid)
            assert run.work_started_at == first
        finally:
            conn.close()


class TestMigration:
    def test_migration_adds_work_started_at_to_legacy_db(self, tmp_path: Path):
        db = tmp_path / "kanban.db"
        # Seed a legacy task_runs schema WITHOUT work_started_at.
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL,
                created_at INTEGER NOT NULL, claim_lock TEXT, claim_expires INTEGER,
                worker_pid INTEGER, max_runtime_seconds INTEGER,
                last_heartbeat_at INTEGER, started_at INTEGER, current_run_id INTEGER
            );
            CREATE TABLE task_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL, profile TEXT, step_key TEXT,
                status TEXT NOT NULL, claim_lock TEXT, claim_expires INTEGER,
                worker_pid INTEGER, max_runtime_seconds INTEGER,
                worker_started_at INTEGER,
                last_heartbeat_at INTEGER, started_at INTEGER NOT NULL, ended_at INTEGER,
                outcome TEXT, summary TEXT, metadata TEXT, error TEXT
            );
            """
        )
        conn.commit()
        conn.close()

        # Migrate: init_db runs SCHEMA_SQL (CREATE IF NOT EXISTS skips existing)
        # then _migrate_add_optional_columns, which adds work_started_at.
        kbc.init_db(db)

        conn = kbc.connect(db)
        try:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(task_runs)")}
            assert "work_started_at" in cols, cols
            # Fresh rows opened by claim get NULL work_started_at.
            tid = kb.create_task(conn, title="t", assignee="worker")
            kb.claim_task(conn, tid)
            run = kb.latest_run(conn, tid)
            assert run.work_started_at is None
        finally:
            conn.close()


class TestParentHandoff:
    def test_child_waiting_on_parent_is_not_timed(self, tmp_path: Path):
        """A child waiting on an incomplete parent has no run row and is never timed."""
        conn = _connect(tmp_path)
        try:
            parent_id = kb.create_task(conn, title="parent", assignee="worker")
            child_id = kb.create_task(
                conn, title="child", assignee="worker", parents=[parent_id],
                max_runtime_seconds=60,
            )
            assert kb.get_task(conn, child_id).status == "todo"
            # Claim rejects (parents not done) -> no run opened -> cannot be timed.
            assert kb.claim_task(conn, child_id) is None
            signal_fn, called = _signalfn()
            timed_out = kbd.enforce_max_runtime(conn, signal_fn=signal_fn)
            assert timed_out == []
            assert called == []
            assert kb.get_task(conn, child_id).status == "todo"
        finally:
            conn.close()
