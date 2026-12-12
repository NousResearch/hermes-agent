"""The dispatcher calls ``spawn_fn(task, workspace, board=board)`` exactly once per claim."""

from __future__ import annotations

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
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.mark.parametrize("error", [ValueError("task has no assignee"), TypeError("bad goal_max_turns")])
def test_an_error_inside_spawn_is_not_retried_without_the_board(kanban_home, all_assignees_spawnable, error):
    """A ``ValueError``/``TypeError`` raised INSIDE ``spawn_fn`` is a spawn failure, never a cue to call
    it again without ``board`` (which would place the worker on the default board instead of the one
    the task was claimed from)."""
    boards = []

    def spawn_refuses(task, workspace, board=None):
        boards.append(board)
        raise error

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        kbd.dispatch_once(conn, spawn_fn=spawn_refuses, failure_limit=5)
        outcomes = [r["outcome"] for r in conn.execute("SELECT outcome FROM task_runs WHERE task_id = ?", (tid,))]
    assert len(boards) == 1, f"spawn_fn ran {len(boards)} times"
    assert outcomes == ["spawn_failed"]
