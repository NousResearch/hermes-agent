"""``hermes kanban restore``: the one path back from ``archived`` (#165353).

``archived`` stays terminal for the dispatcher: a restore lands the card on the
parent gate (``todo``), keeps its history, and clears the state that belonged to
the phase being left instead of resurrecting the old status.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_restore import MISSING, NOT_ARCHIVED, RESTORED, restore_task


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.discard(str(kb.kanban_db_path(board="default").resolve()))
    kb.init_db()
    return home


def _status(conn, task_id: str) -> str:
    return conn.execute(
        "SELECT status FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()[0]


def _events(conn, task_id: str, kind: str) -> list:
    return [e for e in kb.list_events(conn, task_id) if e.kind == kind]


def test_restore_returns_an_archived_card_to_todo(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="gone", assignee="worker")
        assert kb.archive_task(conn, task_id)
        assert _status(conn, task_id) == "archived"

    out = kc.run_slash(f"restore {task_id}")

    assert "Restored" in out
    with kbc.connect_closing() as conn:
        # ``todo``, not whatever the card held before the archive: the parent
        # gate is the one phase that cannot spawn work by itself.
        assert _status(conn, task_id) == "todo"
        assert [e.payload for e in _events(conn, task_id, "restored")] == [
            {"prior_status": "archived", "new_status": "todo"}
        ]


def test_restore_keeps_history_and_reaches_ready_through_the_gate(kanban_home):
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="parent")
        child = kb.create_task(conn, title="child", assignee="worker")
        kb.link_tasks(conn, parent_id=parent, child_id=child)
        kb.add_comment(conn, child, "worker", "keep me")
        assert kb.archive_task(conn, child)
        kb.archive_task(conn, parent)  # an archived parent no longer gates
        archived_events = len(_events(conn, child, "archived"))

        assert restore_task(conn, child) == RESTORED
        assert _status(conn, child) == "todo"

        kb.recompute_ready(conn)  # the usual promotion pass, not the restore
        assert _status(conn, child) == "ready"

        assert [c.body for c in kb.list_comments(conn, child)] == ["keep me"]
        assert len(_events(conn, child, "archived")) == archived_events


def test_restore_waits_on_an_open_parent(kanban_home):
    with kbc.connect_closing() as conn:
        parent = kb.create_task(conn, title="parent")
        child = kb.create_task(conn, title="child")
        kb.link_tasks(conn, parent_id=parent, child_id=child)
        assert kb.archive_task(conn, child)

        assert restore_task(conn, child) == RESTORED
        kb.recompute_ready(conn)

        assert _status(conn, child) == "todo"  # upstream is still unfinished


def test_restore_clears_the_terminal_stamp_and_the_retry_budget(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="flaky", assignee="worker")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = 12345, "
                "consecutive_failures = 3, last_failure_error = 'boom' WHERE id = ?",
                (task_id,),
            )
        assert kb.archive_task(conn, task_id)

        assert restore_task(conn, task_id) == RESTORED

        row = conn.execute(
            "SELECT status, completed_at, consecutive_failures, last_failure_error, "
            "claim_lock, claim_expires, worker_pid, worker_started_at, current_run_id "
            "FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
    assert row["status"] == "todo"
    assert row["completed_at"] is None
    assert row["consecutive_failures"] == 0
    assert row["last_failure_error"] is None
    for field in (
        "claim_lock",
        "claim_expires",
        "worker_pid",
        "worker_started_at",
        "current_run_id",
    ):
        assert row[field] is None, field


def test_restore_of_a_live_card_is_a_no_op(kanban_home):
    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="live", assignee="worker")

        out = kc.run_slash(f"restore {task_id}")

        assert "nothing to restore" in out
        assert restore_task(conn, task_id) == NOT_ARCHIVED
        assert _status(conn, task_id) == "ready"  # untouched, not re-gated
        assert _events(conn, task_id, "restored") == []


def test_restore_reports_an_unknown_card(kanban_home):
    with kbc.connect_closing() as conn:
        assert restore_task(conn, "t_missing") == MISSING

    assert "no such task" in kc.run_slash("restore t_missing")


def test_restore_is_refused_for_a_delegated_child(kanban_home):
    """Restoring is a board mutation, so the delegated-child fence must cover it."""
    from agent.delegation_context import delegated_child_context

    with kbc.connect_closing() as conn:
        task_id = kb.create_task(conn, title="fenced", assignee="worker")
        assert kb.archive_task(conn, task_id)

    with delegated_child_context("child-session"):
        out = kc.run_slash(f"restore {task_id}")

    assert "cannot mutate Kanban tasks via the CLI" in out
    with kbc.connect_closing() as conn:
        assert _status(conn, task_id) == "archived"
