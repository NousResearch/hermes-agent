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
