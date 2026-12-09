"""Kanban worker client self-registers its PID when the dispatcher dies before _set_worker_pid.

Regression for duplicate card execution after dispatcher SIGKILL mid-tick:
``kanban_worker_client`` replaced ``cli_single_query`` as the dispatcher's worker subprocess,
leaving a live worker with ``worker_pid IS NULL`` whenever the dispatcher died between
``_default_spawn`` and ``_set_worker_pid``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_worker_client
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kbc.connect()
    try:
        yield conn, kb.kanban_db_path()
    finally:
        conn.close()


def _set_worker_env(monkeypatch, db_path: Path, task, *, claim_lock: str | None = None, run_id: int | None = None):
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
    monkeypatch.setenv("HERMES_KANBAN_TASK", task.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id if run_id is None else run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock if claim_lock is None else claim_lock)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))


def test_worker_client_adopts_unrecorded_pid_before_owner_submit(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="unrecorded worker", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=2)
    assert claimed is not None and claimed.worker_pid is None
    _set_worker_env(monkeypatch, db_path, claimed)

    observed = {}

    async def fake_run(params, board_db):
        with kbc.connect_closing(Path(board_db)) as check_conn:
            task_row = check_conn.execute(
                "SELECT worker_pid, worker_started_at FROM tasks WHERE id = ?",
                (tid,),
            ).fetchone()
            run_row = check_conn.execute(
                "SELECT worker_pid, worker_started_at FROM task_runs WHERE id = ?",
                (claimed.current_run_id,),
            ).fetchone()
            observed["task_pid"] = task_row["worker_pid"]
            observed["task_started_at"] = task_row["worker_started_at"]
            observed["run_pid"] = run_row["worker_pid"]
            observed["run_started_at"] = run_row["worker_started_at"]
            check_conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
            check_conn.commit()
            observed["reclaimed_mid_run"] = kb.release_stale_claims(check_conn)
            observed["status_after_sweep"] = kb.get_task(check_conn, tid).status
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fake_run)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert observed["task_pid"] == os.getpid()
    assert observed["run_pid"] == os.getpid()
    assert observed["task_started_at"] and observed["run_started_at"] == observed["task_started_at"]
    assert observed["reclaimed_mid_run"] == 0
    assert observed["status_after_sweep"] == "running"
    kinds = [e.kind for e in kb.list_events(conn, tid)]
    assert "worker_registered" in kinds
    assert "claim_extended" in kinds
    assert f"{KANBAN_WORKER_EXIT_TRAILER}0" in err


def test_worker_client_exits_without_trailer_when_run_reclaimed_before_start(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="late orphan", assignee="default")
    first = kb.claim_task(conn, tid, ttl_seconds=2)
    assert first is not None
    conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
    conn.commit()
    assert kb.release_stale_claims(conn) == 1
    second = kb.claim_task(conn, tid, ttl_seconds=60)
    assert second is not None and second.current_run_id != first.current_run_id

    _set_worker_env(monkeypatch, db_path, first)
    called = []

    async def fail_if_called(params, board_db):
        called.append((params, board_db))
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fail_if_called)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == []
    assert KANBAN_WORKER_EXIT_TRAILER not in err
    current = kb.get_task(conn, tid)
    assert current.current_run_id == second.current_run_id
    assert current.worker_pid is None


def test_worker_client_rejects_mismatched_claim_lock(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="mismatched lock", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=60)
    assert claimed is not None
    _set_worker_env(monkeypatch, db_path, claimed, claim_lock="other-host:99999")

    called = []

    async def fail_if_called(params, board_db):
        called.append(params)
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fail_if_called)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == []
    assert KANBAN_WORKER_EXIT_TRAILER not in err
    assert kb.get_task(conn, tid).worker_pid is None


def test_worker_client_skips_registration_event_when_dispatcher_already_recorded_pid(board, monkeypatch, capsys):
    conn, db_path = board
    tid = kb.create_task(conn, title="already recorded", assignee="default")
    claimed = kb.claim_task(conn, tid, ttl_seconds=60)
    assert claimed is not None
    kbd._set_worker_pid(conn, tid, os.getpid(), run_id=claimed.current_run_id, claim_lock=claimed.claim_lock)
    _set_worker_env(monkeypatch, db_path, claimed)

    called = []

    async def fake_run(params, board_db):
        called.append(params["task_id"])
        return 0

    monkeypatch.setattr(kanban_worker_client, "run", fake_run)
    assert kanban_worker_client.main() == 0
    _, err = capsys.readouterr()

    assert called == [tid]
    assert f"{KANBAN_WORKER_EXIT_TRAILER}0" in err
    assert not [e for e in kb.list_events(conn, tid) if e.kind == "worker_registered"]
