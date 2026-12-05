"""A kanban board fixture cannot seed the operator's live board.

Leak (2026-12-05): the auto-decompose tests seeded placeholder cards (``body="body"``,
``triage=True``, ``assignee="default"``) and created boards ``work`` / ``clientb`` *for real*.
Their fixtures isolated ``HERMES_HOME`` only, and ``hermes_cli.kanban_db._board_path`` resolves
``HERMES_KANBAN_DB`` first - a pin exported into every dispatched worker and delegated child. The
fixture rows landed on the live board, the sweeper specified them, and workers were dispatched on
invented work.

These tests run with that pin deliberately set (the leaky shape) and prove the
``kanban_board_home`` isolation still holds: every board path lands under the test's temp home and
the pinned DB gains no rows.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from tests.gateway.kanban_isolation import assert_kanban_paths_isolated, kanban_paths


@pytest.fixture()
def pinned_live_board(monkeypatch, tmp_path_factory):
    """The env a test run inherits inside a dispatched worker.

    ``HERMES_KANBAN_DB`` pins the board file and the fence markers make even an explicit
    ``board=`` resolve through that pin - which is how ``create_board`` / ``set_current_board``
    reached the live kanban root.
    """
    root = tmp_path_factory.mktemp("pinned-live-board")
    db = root / "kanban.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_pinned")
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", str(root))
    return root, db


def _task_count(db: Path) -> int:
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        return conn.execute("select count(*) from tasks").fetchone()[0]


def test_fixture_ignores_a_pinned_live_board(pinned_live_board, kanban_board_home):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    live_root, live_db = pinned_live_board

    # 1. The fixture re-pinned every board path under its own temp home.
    assert kb.kanban_db_path() == kanban_board_home / "kanban.db"
    paths = kanban_paths()
    assert all(
        Path(path).resolve().is_relative_to(kanban_board_home.resolve()) for path in paths.values()
    ), paths

    # 2. The exact calls that leaked: board creation, current-board switch, placeholder card.
    kb.create_board("work")
    kb.set_current_board("work")
    with kbc.connect_closing(board="default") as conn:
        placeholder = kb.create_task(
            conn, title="another card", body="body", triage=True, assignee="default"
        )
    with kbc.connect_closing() as conn:  # no board= -> the current board ("work")
        current_board_task = kb.create_task(
            conn, title="recapture card", body="body", triage=True, assignee="default"
        )

    assert kb.get_current_board() == "work"
    assert kb.board_dir("work").resolve().is_relative_to(kanban_board_home.resolve())
    with kbc.connect_closing(board="default") as conn:
        assert kb.get_task(conn, placeholder) is not None
    with kbc.connect_closing(board="work") as conn:
        assert kb.get_task(conn, current_board_task) is not None

    # 3. The pinned live board and its root stayed untouched.
    assert live_db.exists() is False, f"fixture seeded the pinned live board at {live_db}"
    assert (live_root / "kanban").exists() is False


def test_guard_fails_loudly_on_a_pinned_live_board(pinned_live_board, tmp_path):
    """The isolation assertion is the loud failure - not a silent write to the live board."""
    with pytest.raises(AssertionError, match="outside its temp home"):
        assert_kanban_paths_isolated(tmp_path)
