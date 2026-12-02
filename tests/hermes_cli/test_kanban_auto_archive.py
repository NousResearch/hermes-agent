"""Unit tests for `hermes kanban auto-archive` (t_4e7e30d0).

Spec: Anforderungen.md of t_75e57be4. Covers the acceptance criteria called
out explicitly in the ticket: exact 14-day boundary, tasks newer than the
threshold, already-archived tasks (idempotency), multiple boards, per-board
error isolation, and the selection/write race (AC 9).
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_auto_archive as kaa

DAY = 86400


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    return tmp_path


def _done_task(conn, *, completed_at: int, title: str = "done task") -> str:
    tid = kb.create_task(conn, title=title)
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET status='done', completed_at=? WHERE id=?",
            (completed_at, tid),
        )
    return tid


def _status(conn, tid: str) -> str:
    return conn.execute("SELECT status FROM tasks WHERE id=?", (tid,)).fetchone()["status"]


def _events(conn, tid: str, kind: str) -> list:
    return conn.execute(
        "SELECT payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id",
        (tid, kind),
    ).fetchall()


# --- AC 5: exact 14-day boundary ---------------------------------------------

def test_task_exactly_at_14_day_boundary_is_archived(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 14 * DAY)
    report = kaa.run_board_auto_archive("default", threshold_seconds=14 * DAY, now=now)
    assert report["archived"] == 1
    assert tid in report["archived_ids"]
    with kbc.connect_closing() as conn:
        assert _status(conn, tid) == "archived"
        # Exactly one archived event, tagged with the auto-archiver actor (AC 10).
        events = _events(conn, tid, "archived")
        assert len(events) == 1


def test_task_one_second_younger_than_threshold_is_not_archived(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 14 * DAY + 1)
    report = kaa.run_board_auto_archive("default", threshold_seconds=14 * DAY, now=now)
    assert report["archived"] == 0
    with kbc.connect_closing() as conn:
        assert _status(conn, tid) == "done"


# --- AC 4: newer-than-threshold tasks must never be archived -----------------

def test_task_newer_than_threshold_is_not_archived(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 2 * DAY)
    report = kaa.run_auto_archive(threshold_days=14, now=now)
    assert report["total_archived"] == 0
    with kbc.connect_closing() as conn:
        assert _status(conn, tid) == "done"


# --- AC 8: already-archived tasks are never re-processed (idempotency) -------

def test_already_archived_task_is_not_reprocessed(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="old and gone")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='archived', completed_at=? WHERE id=?",
                (now - 30 * DAY, tid),
            )
    report = kaa.run_board_auto_archive("default", threshold_seconds=14 * DAY, now=now)
    assert report["archived"] == 0
    assert report["checked"] == 0  # not status='done' -> excluded from selection
    with kbc.connect_closing() as conn:
        assert _status(conn, tid) == "archived"
        assert len(_events(conn, tid, "archived")) == 0  # no new event re-fired


def test_two_consecutive_runs_are_idempotent(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 15 * DAY)
    first = kaa.run_auto_archive(threshold_days=14, now=now)
    second = kaa.run_auto_archive(threshold_days=14, now=now)
    assert first["total_archived"] == 1
    assert second["total_archived"] == 0
    assert second["total_checked"] == 0
    with kbc.connect_closing() as conn:
        assert len(_events(conn, tid, "archived")) == 1


# --- AC 3: status-driven detection, not a text heuristic ---------------------

def test_todo_task_with_done_in_title_is_not_archived(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="mark this done please")
    report = kaa.run_board_auto_archive("default", threshold_seconds=14 * DAY, now=now)
    assert report["checked"] == 0
    with kbc.connect_closing() as conn:
        # A parent-free task is auto-promoted todo -> ready; what matters here
        # is that it never reaches 'done'/'archived' via a title text match.
        assert _status(conn, tid) in ("todo", "ready")


# --- AC 1: multiple boards are each scanned, archived boards are skipped ----

def test_multiple_boards_are_all_processed(board):
    kb.create_board("alpha")
    kb.create_board("beta")
    now = int(time.time())
    ids = {}
    for slug in ("default", "alpha", "beta"):
        with kbc.connect_closing(board=slug) as conn:
            ids[slug] = _done_task(conn, completed_at=now - 20 * DAY, title=f"{slug} done")

    summary = kaa.run_auto_archive(threshold_days=14, now=now)
    seen_boards = {r["board"] for r in summary["boards"]}
    assert {"default", "alpha", "beta"} <= seen_boards
    assert summary["total_archived"] == 3
    for slug, tid in ids.items():
        with kbc.connect_closing(board=slug) as conn:
            assert _status(conn, tid) == "archived"


def test_archived_boards_are_excluded_from_the_scan(board):
    kb.create_board("retired")
    from hermes_cli import kanban_db_boards as kbb

    kbb.write_board_metadata("retired", archived=True)
    summary = kaa.run_auto_archive(threshold_days=14, now=int(time.time()))
    assert "retired" not in {r["board"] for r in summary["boards"]}


# --- AC 12: a failing board doesn't stop the others --------------------------

def test_board_error_is_isolated_and_others_still_process(board, monkeypatch):
    kb.create_board("broken")
    now = int(time.time())
    with kbc.connect_closing() as conn:
        good_tid = _done_task(conn, completed_at=now - 20 * DAY)

    real_connect_closing = kbc.connect_closing

    def flaky_connect_closing(*args, **kw):
        if kw.get("board") == "broken":
            raise RuntimeError("simulated: DB locked")
        return real_connect_closing(*args, **kw)

    monkeypatch.setattr(kaa.kbc, "connect_closing", flaky_connect_closing)
    summary = kaa.run_auto_archive(threshold_days=14, now=now)

    broken_report = next(r for r in summary["boards"] if r["board"] == "broken")
    default_report = next(r for r in summary["boards"] if r["board"] == "default")
    assert broken_report["error"] is not None
    assert default_report["error"] is None
    assert default_report["archived"] == 1
    assert summary["total_errors"] == 1
    with kbc.connect_closing() as conn:
        assert _status(conn, good_tid) == "archived"


# --- AC 9: race between selection and the archiving write --------------------

def test_task_reactivated_between_selection_and_write_is_not_archived(board, monkeypatch):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 20 * DAY)

    real_archive = kaa._archive_if_still_done

    def racing_archive(conn, task_id):
        if task_id == tid:
            # Simulate a concurrent worker reactivating the task right before
            # our own archiving write lands.
            with kb.write_txn(conn):
                conn.execute("UPDATE tasks SET status='running' WHERE id=?", (task_id,))
        return real_archive(conn, task_id)

    monkeypatch.setattr(kaa, "_archive_if_still_done", racing_archive)
    report = kaa.run_board_auto_archive("default", threshold_seconds=14 * DAY, now=now)

    assert report["archived"] == 0
    assert report["skipped"] == 1
    assert report["skip_reasons"][tid] == "conflict"
    with kbc.connect_closing() as conn:
        # Never silently overwritten back to archived; the reactivation won.
        assert _status(conn, tid) == "running"
        assert len(_events(conn, tid, "archived")) == 0


# --- dry-run never mutates ----------------------------------------------------

def test_dry_run_reports_without_archiving(board):
    now = int(time.time())
    with kbc.connect_closing() as conn:
        tid = _done_task(conn, completed_at=now - 20 * DAY)
    summary = kaa.run_auto_archive(threshold_days=14, now=now, dry_run=True)
    assert summary["total_archived"] == 1
    with kbc.connect_closing() as conn:
        assert _status(conn, tid) == "done"


def test_negative_threshold_days_rejected(board):
    with pytest.raises(ValueError, match="threshold_days"):
        kaa.run_auto_archive(threshold_days=-1)


# --- CLI surface --------------------------------------------------------------

def test_cmd_auto_archive_cli_json(board, capsys):
    import argparse

    from hermes_cli import kanban_ops

    now = int(time.time())
    with kbc.connect_closing() as conn:
        _done_task(conn, completed_at=now - 20 * DAY)
    args = argparse.Namespace(threshold_days=14, dry_run=False, json=True)
    rc = kanban_ops._cmd_auto_archive(args)
    assert rc == 0
    out = capsys.readouterr().out
    assert '"total_archived": 1' in out
