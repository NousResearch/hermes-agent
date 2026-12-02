"""Regression tests for #162079: summary-only completion and archived task result backfill."""

import json

from hermes_cli import kanban_db, kanban_db_connect


def test_complete_task_records_summary_when_result_omitted(tmp_path):
    conn = kanban_db_connect.connect(tmp_path / "tasks.db")
    task_id = kanban_db.create_task(conn, title="Summary only")

    assert kanban_db.complete_task(conn, task_id, result="   ", summary="Completed via summary") is True
    task = kanban_db.get_task(conn, task_id)
    assert task.result == "Completed via summary"

    ev = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed' ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    payload = json.loads(ev["payload"])
    assert payload["result_len"] == len("Completed via summary")


def test_complete_task_prefers_explicit_result_over_summary(tmp_path):
    conn = kanban_db_connect.connect(tmp_path / "tasks.db")
    task_id = kanban_db.create_task(conn, title="Explicit result")

    assert kanban_db.complete_task(
        conn, task_id, result="Explicit result", summary="Handoff summary",
    ) is True
    task = kanban_db.get_task(conn, task_id)
    assert task.result == "Explicit result"


def test_edit_task_backfills_result_on_archived_task(tmp_path):
    conn = kanban_db_connect.connect(tmp_path / "tasks.db")
    task_id = kanban_db.create_task(conn, title="Archived task")
    conn.execute("UPDATE tasks SET status = 'archived', result = NULL WHERE id = ?", (task_id,))
    conn.commit()

    assert kanban_db.edit_task(conn, task_id, result="Backfilled reason") is True
    task = kanban_db.get_task(conn, task_id)
    assert task.result == "Backfilled reason"
