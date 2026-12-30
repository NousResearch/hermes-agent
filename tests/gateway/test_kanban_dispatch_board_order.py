"""The shared caps are spent in board order, so the sweep must visit the most urgent board first."""

from __future__ import annotations

from unittest.mock import MagicMock

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as boards
from hermes_cli import kanban_db_connect as kbc


def _board(slug, *tasks):
    boards.create_board(slug)
    conn = kbc.connect(board=slug)
    try:
        for assignee, priority in tasks:
            kb.create_task(conn, title="t", assignee=assignee, priority=priority)
    finally:
        conn.close()


def _dispatcher():
    return kwd._KanbanDispatcher(MagicMock(), MagicMock())


def test_highest_priority_board_goes_first_and_ties_keep_name_order(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _board("aaa", ("w", 0))
    _board("bbb", ("w", 90))
    _board("ccc", ("w", 0))
    _board("ddd")  # nothing ready: goes last
    _board("eee", (None, 99))  # unassigned cards are never spawned, so they do not count

    assert _dispatcher()._board_dispatch_order(["aaa", "bbb", "ccc", "ddd", "eee"]) == [
        "bbb", "aaa", "ccc", "ddd", "eee",
    ]


def test_unreadable_board_keeps_a_place_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _board("aaa", ("w", 5))
    assert _dispatcher()._board_dispatch_order(["missing-board", "aaa"])[0] == "aaa"
