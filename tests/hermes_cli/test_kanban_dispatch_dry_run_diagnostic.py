"""t_3b7938c5 — ``hermes kanban dispatch --dry-run`` must not stall silently behind a board writer.

Fixture-proven cause (2026-12-25, /home/justin/.hermes/kanban/workspaces/t_3b7938c5):
every Kanban connect opened a one-shot legacy-backfill ``BEGIN IMMEDIATE``
(``_migrate_add_optional_columns`` → ``_backfill_legacy_inflight_runs``) even when
the board had nothing to backfill, and the reclaim phase opens more write txns
before any dry-run/cap handling. With the 120 s busy_timeout, ONE long writer
stalled ``dispatch --dry-run --max 1 --json`` for 50+ s with zero output — the
exact incident (caller timeout at 30 s, exit 124, 0 bytes).

Guards landed with the fix:
1. ``_backfill_legacy_inflight_runs`` opens its write txn only when legacy
   rows actually exist (modern boards never take the write lock at connect).
2. A slow ``BEGIN IMMEDIATE``/``COMMIT`` boundary logs a warning naming the
   wait, the boundary and the board (``HERMES_KANBAN_SLOW_TXN_WARN_MS``, 2 s).
3. ``dispatch --dry-run`` bounds its write-lock wait
   (``HERMES_KANBAN_DRY_RUN_BUSY_WAIT_MS``, default 15 s) and fails with one
   clear line + rc 3 instead of hanging on a busy board.
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
import threading
import time

import pytest


@pytest.fixture()
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "profiles" / "default").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    return home


def _holder(db_path, hold_s: float) -> threading.Thread:
    """Background thread that holds an open BEGIN IMMEDIATE on *db_path*."""
    started = threading.Event()

    def run():
        h = sqlite3.connect(str(db_path), isolation_level=None)
        h.execute("PRAGMA busy_timeout=5000")
        h.execute("BEGIN IMMEDIATE")
        started.set()
        time.sleep(hold_s)
        h.execute("COMMIT")
        h.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert started.wait(5), "write-lock holder never started"
    return t


# ---------------------------------------------------------------- fix 1 ----
def test_backfill_opens_no_write_txn_on_modern_board(kanban_home):
    """A board with no pre-runs legacy rows must not touch the write lock at
    connect time — this BEGIN IMMEDIATE is what stalled the incident dry-run
    50 s before dispatch logic even started."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing() as conn:
        seen: list[str] = []
        conn.set_trace_callback(lambda sql: seen.append(sql))
        kbc._backfill_legacy_inflight_runs(conn)
        assert not any("BEGIN IMMEDIATE" in s.upper() for s in seen), (
            "modern board opened a write txn in the legacy backfill"
        )

        # Legacy shape (running row with no task_runs row) still backfills.
        tid = kb.create_task(conn, title="legacy in-flight", assignee="ops")
        conn.execute(
            "UPDATE tasks SET status='running', current_run_id=NULL, "
            "claim_lock='host:1', worker_pid=4242 WHERE id=?",
            (tid,),
        )
        seen.clear()
        kbc._backfill_legacy_inflight_runs(conn)
        assert any("BEGIN IMMEDIATE" in s.upper() for s in seen), (
            "legacy rows must still open the backfill write txn"
        )
        assert kb.get_task(conn, tid).current_run_id is not None


# ---------------------------------------------------------------- fix 2 ----
def test_slow_begin_boundary_logs_why(kanban_home, monkeypatch, caplog):
    """A BEGIN IMMEDIATE that waits out the warn threshold must name the
    boundary, the wait and the board — no more silent 30 s mysteries."""
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_KANBAN_SLOW_TXN_WARN_MS", "50")
    db = kb_db_path(kanban_home)
    with kbc.connect_closing() as conn:
        holder = _holder(db, 0.4)
        t0 = time.perf_counter()
        with caplog.at_level(logging.WARNING):
            with kbc.write_txn(conn):
                pass
        waited = time.perf_counter() - t0
        holder.join(10)

    assert waited > 0.1, "BEGIN did not actually wait on the held lock"
    text = caplog.text
    assert "BEGIN IMMEDIATE" in text
    assert "write lock" in text
    assert str(db) in text


def kb_db_path(home) -> str:
    from hermes_cli import kanban_db as kb

    return str(kb.kanban_db_path())


# ---------------------------------------------------------------- fix 3 ----
def test_dry_run_bails_out_bounded_when_write_lock_held(kanban_home, monkeypatch, capsys):
    """With the write lock held by a live writer, dry-run dispatch reports one
    clear busy line and a non-zero rc WITHIN its bound instead of hanging on
    the 120 s busy_timeout (the incident symptom: 30 s, silent, no report)."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_KANBAN_DRY_RUN_BUSY_WAIT_MS", "250")

    with kbc.connect_closing() as conn:
        # No assignee -> the lane loop can never claim/spawn; the reclaim
        # phase (the incident stall point) still runs its write txns.
        kb.create_task(conn, title="ready work", assignee=None)
        db = kb_db_path(kanban_home)
        _holder(db, 4.0)  # outlives the dry-run bound even including boundary retries

        args = argparse.Namespace(dry_run=True, max=1, failure_limit=2, json=True)
        t0 = time.perf_counter()
        rc = kb_cli._cmd_dispatch(args)
        waited = time.perf_counter() - t0

    assert rc != 0, "dry-run must fail visibly when the write lock stays busy"
    assert waited < 3.5, f"dry-run was not bounded: waited {waited:.1f}s"
    err = capsys.readouterr().err
    assert "write lock" in err


def test_non_dry_dispatch_keeps_long_busy_wait(kanban_home, monkeypatch, capsys):
    """The bound is diagnostic-only: a real (non-dry) CLI dispatch still rides
    out a transient writer with the full busy_timeout and succeeds."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_KANBAN_DRY_RUN_BUSY_WAIT_MS", "250")

    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="ready work", assignee=None)
        db = kb_db_path(kanban_home)
        _holder(db, 0.6)  # transient: shorter than the default 120 s busy_timeout

        args = argparse.Namespace(dry_run=False, max=0, failure_limit=2, json=True)
        rc = kb_cli._cmd_dispatch(args)
    # max=0 -> resolve_dispatch_caps may clamp; we only require it didn't error
    # out on lock contention: rc 0 (report printed) proves it waited through.
    assert rc == 0
    out = capsys.readouterr().out
    assert "write lock" not in out


# ------------------------------------------------- fix 2 (connect path) ----
# The first fix removed only the backfill BEGIN IMMEDIATE. A fresh-process
# connect (exactly the incident consumer) then stalled in the ONE-SHOT EVENT-
# KIND RENAME loop of _migrate_add_optional_columns: a zero-match autocommit
# UPDATE still takes the WAL write lock at statement start, and connect applies
# the default 120 s busy_timeout BEFORE any dry-run bound can be set. Stack
# dumps pinned every 6 s sample at that UPDATE (fixture, 74.5 s under a 75 s
# holder, rc 0 after the holder released — the dry-run bound never engaged).


def _seed_legacy_kind_event(db_path: str, kind: str = "ready") -> None:
    c = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        c.execute(
            "INSERT INTO task_events(task_id, kind, payload, created_at) "
            "VALUES('t_probe', ?, '{}', 1)",
            (kind,),
        )
    finally:
        c.close()


def test_migrate_pass_renames_only_when_legacy_kinds_exist(kanban_home):
    """Modern board: the connect-time init pass must issue ZERO
    ``UPDATE task_events SET kind`` statements — each one is a write-lock
    request even when no row matches. Legacy kind present: the rename still
    runs and still rewrites the row (semantics unchanged)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    with kbc.connect_closing() as conn:
        seen: list[str] = []
        conn.set_trace_callback(lambda sql: seen.append(sql))
        kbc._migrate_add_optional_columns(conn)
        assert not any("UPDATE task_events SET kind" in s for s in seen), (
            "modern board ran the rename UPDATE loop at connect — a zero-match "
            "autocommit UPDATE still queues behind any board writer (t_3b7938c5)"
        )

        _seed_legacy_kind_event(kb_db_path(kanban_home), "spawn_auto_blocked")
        seen.clear()
        kbc._migrate_add_optional_columns(conn)
        assert any("UPDATE task_events SET kind" in s for s in seen), (
            "legacy event kinds must still run the rename loop"
        )
        kinds = {r[0] for r in conn.execute("SELECT DISTINCT kind FROM task_events")}
        assert "spawn_auto_blocked" not in kinds and "gave_up" in kinds


def test_connect_honours_bounded_busy_timeout(kanban_home):
    """A connect that must write (legacy rename pending) with the write lock
    held surfaces ``database is locked`` within the granted bound instead of
    riding the default 120 s busy_timeout silently."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    db = kb.kanban_db_path()
    with kbc.connect_closing() as conn:
        pass  # schema init
    _seed_legacy_kind_event(str(db), "ready")
    holder = _holder(str(db), 3.0)
    # Simulate a fresh process: force the init/migration pass to run again.
    kbc._INITIALIZED_PATHS.discard(str(db.resolve()))
    t0 = time.perf_counter()
    with pytest.raises(sqlite3.OperationalError):
        with kbc.connect_closing(busy_timeout_ms=250):
            pass
    waited = time.perf_counter() - t0
    holder.join(10)
    assert waited < 2.0, f"connect ignored its busy bound: waited {waited:.1f}s"


def test_dry_run_fresh_process_connect_busy_fails_bounded(kanban_home, monkeypatch, capsys):
    """End-to-end incident replay: a FRESH process (init pass unmemoized)
    running ``dispatch --dry-run`` against a write-locked board exits non-zero
    with one clear busy line inside the bound — never the silent 30 s nothing
    of 2026-12-22."""
    from hermes_cli import kanban as kb_cli
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_KANBAN_DRY_RUN_BUSY_WAIT_MS", "250")

    db = kb.kanban_db_path()
    with kbc.connect_closing() as conn:
        kb.create_task(conn, title="ready work", assignee=None)
    kbc._INITIALIZED_PATHS.discard(str(db.resolve()))  # fresh-process init pass
    _holder(str(db), 4.0)  # outlives the bound including boundary retries

    args = argparse.Namespace(dry_run=True, max=1, failure_limit=2, json=True)
    t0 = time.perf_counter()
    rc = kb_cli._cmd_dispatch(args)
    waited = time.perf_counter() - t0

    assert rc != 0, "dry-run must fail visibly when the write lock stays busy"
    assert waited < 3.5, f"dry-run was not bounded at connect: waited {waited:.1f}s"
    err = capsys.readouterr().err
    assert "write lock" in err
