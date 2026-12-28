"""Regression tests for ``kanban_db.recompute_ready`` when a SQLite BEFORE UPDATE
trigger (``block_unapproved_promotion``) cancels a promotion with ``RAISE(IGNORE)``.

When ``UPDATE tasks SET status = ...`` is ignored by ``RAISE(IGNORE)``, SQLite
reports ``cur.rowcount == 0``. ``recompute_ready`` must neither count the task
as promoted nor append a phantom ``promoted`` event to ``task_events``.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _install_promotion_guard(conn: sqlite3.Connection) -> None:
    """A user-installed BEFORE UPDATE trigger that vetoes promotions made by
    anyone other than this table's resolver: the shape a doubt-gate takes when
    it lives in the board's own SQLite file."""
    conn.execute(
        """
        CREATE TABLE approved_tasks (
            task_id TEXT PRIMARY KEY,
            approved_by TEXT NOT NULL,
            note TEXT,
            approved_at INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TRIGGER block_unapproved_promotion BEFORE UPDATE OF status ON tasks
        WHEN NEW.status = 'ready' AND OLD.status NOT IN ('ready', 'running')
         AND NOT EXISTS (SELECT 1 FROM approved_tasks a WHERE a.task_id = NEW.id)
        BEGIN SELECT RAISE(IGNORE); END
        """
    )


def _promoted_event_count(conn: sqlite3.Connection, task_id: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id = ? AND kind = 'promoted'",
        (task_id,),
    ).fetchone()
    return int(row[0])


def test_trigger_ignore_on_todo_does_not_count_or_log_promoted(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        _install_promotion_guard(conn)
        tid = kb.create_task(conn, title="unapproved todo task")
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (tid,))
        conn.commit()
        assert kb.get_task(conn, tid).status == "todo"
        assert _promoted_event_count(conn, tid) == 0

        for _ in range(3):
            promoted = kb.recompute_ready(conn)
            assert promoted == 0
            assert kb.get_task(conn, tid).status == "todo"
            assert _promoted_event_count(conn, tid) == 0


def test_trigger_ignore_on_blocked_does_not_count_or_log_promoted(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        _install_promotion_guard(conn)
        tid = kb.create_task(conn, title="unapproved auto-recoverable blocked task")
        # Non-sticky blocked state with consecutive_failures < failure_limit so
        # recompute_ready enters the blocked UPDATE branch and meets the trigger.
        conn.execute(
            "UPDATE tasks SET status = 'blocked', consecutive_failures = 1 WHERE id = ?",
            (tid,),
        )
        conn.commit()
        assert kb.get_task(conn, tid).status == "blocked"
        assert _promoted_event_count(conn, tid) == 0

        for _ in range(3):
            promoted = kb.recompute_ready(conn)
            assert promoted == 0
            assert kb.get_task(conn, tid).status == "blocked"
            assert _promoted_event_count(conn, tid) == 0


def test_approved_task_promotes_and_logs_event(kanban_home: Path) -> None:
    with kbc.connect() as conn:
        _install_promotion_guard(conn)
        todo_id = kb.create_task(conn, title="approved todo task")
        unapproved_id = kb.create_task(conn, title="still unapproved todo task")
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id IN (?, ?)", (todo_id, unapproved_id))
        conn.execute(
            "INSERT INTO approved_tasks (task_id, approved_by, note, approved_at) VALUES (?, ?, ?, ?)",
            (todo_id, "operator", "approved for this test", int(time.time())),
        )
        conn.commit()

        promoted = kb.recompute_ready(conn)
        assert promoted == 1
        assert kb.get_task(conn, todo_id).status == "ready"
        assert _promoted_event_count(conn, todo_id) == 1
        assert kb.get_task(conn, unapproved_id).status == "todo"
        assert _promoted_event_count(conn, unapproved_id) == 0


def test_trigger_ignore_on_scheduled_wake_does_not_count_or_log(kanban_home: Path) -> None:
    """``recompute_ready`` also wakes due ``scheduled`` parks; a vetoed wake must
    leave no event, and the park must still wake once approved."""
    with kbc.connect() as conn:
        _install_promotion_guard(conn)
        tid = kb.create_task(conn, title="unapproved scheduled task")
        conn.execute("UPDATE tasks SET status = 'scheduled', scheduled_until = 1 WHERE id = ?", (tid,))
        conn.commit()
        events_before = len(kb.list_events(conn, tid))

        for _ in range(3):
            assert kb.recompute_ready(conn) == 0
        assert kb.get_task(conn, tid).status == "scheduled"
        assert len(kb.list_events(conn, tid)) == events_before

        conn.execute(
            "INSERT INTO approved_tasks (task_id, approved_by, approved_at) VALUES (?, 'operator', 0)",
            (tid,),
        )
        conn.commit()
        assert kb.recompute_ready(conn) == 1
        assert kb.get_task(conn, tid).status == "ready"
        assert [e.kind for e in kb.list_events(conn, tid)][events_before:] == ["unblocked"]
