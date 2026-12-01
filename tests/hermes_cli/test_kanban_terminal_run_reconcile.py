"""Regression coverage for terminal tasks with a leaked open attempt row."""

from __future__ import annotations

from pathlib import Path

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def test_terminal_task_open_run_is_closed_without_losing_worker_evidence(
    tmp_path, monkeypatch,
):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = kb.create_task(conn, title="terminal task", assignee="alice")
        claimed = kb.claim_task(conn, task_id, claimer="Battlestation:fixture")
        assert claimed is not None
        run_id = conn.execute(
            "SELECT current_run_id FROM tasks WHERE id=?", (task_id,)
        ).fetchone()[0]
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='done',result='closed by owner',completed_at=? WHERE id=?",
                (1, task_id),
            )
            kb._append_event(
                conn, task_id, "worker_result",
                {"pid": 12345, "exit_code": 0, "last_output": "terminal receipt"},
                run_id=run_id,
            )

        repaired = kbd.reconcile_terminal_run_rows(conn)
        assert repaired == [f"{task_id}:{run_id}"]
        task = conn.execute(
            "SELECT status,current_run_id,claim_lock,worker_pid FROM tasks WHERE id=?",
            (task_id,),
        ).fetchone()
        run = conn.execute(
            "SELECT status,outcome,ended_at,worker_pid FROM task_runs WHERE id=?",
            (run_id,),
        ).fetchone()
        assert (task["status"], task["current_run_id"], task["claim_lock"], task["worker_pid"]) == (
            "done", None, None, None,
        )
        assert (run["status"], run["outcome"]) == ("done", "completed")
        assert run["ended_at"] is not None
        assert conn.execute(
            "SELECT 1 FROM task_events WHERE task_id=? AND run_id=? AND kind='terminal_run_reconciled'",
            (task_id, run_id),
        ).fetchone() is not None
    finally:
        conn.close()
