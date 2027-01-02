"""The dispatcher calls ``spawn_fn(task, workspace, board=board)`` exactly once per claim, through the real
kanban store and dispatcher with the assignee a real profile. ``spawn_fn`` is the dispatcher's own injection
point for starting a worker; the test's one raises, as a spawn that fails does."""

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
def test_an_error_inside_spawn_is_not_retried_without_the_board(kanban_home, error):
    """A ``ValueError``/``TypeError`` raised INSIDE ``spawn_fn`` is a spawn failure, never a cue to call
    it again without ``board`` (which would place the worker on the default board instead of the one
    the task was claimed from)."""
    boards = []

    def spawn_refuses(task, workspace, board=None):
        boards.append(board)
        raise error

    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="worker")
        kbd.dispatch_once(conn, spawn_fn=spawn_refuses, failure_limit=5)
        outcomes = [r["outcome"] for r in conn.execute("SELECT outcome FROM task_runs WHERE task_id = ?", (tid,))]
    assert len(boards) == 1, f"spawn_fn ran {len(boards)} times"
    assert outcomes == ["spawn_failed"]
