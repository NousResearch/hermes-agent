"""A fenced worker's cross-board ``board=`` call must name the fence, not lie.

Card t_1da3efda: a dispatched worker (``HERMES_KANBAN_TASK`` set, its board
pinned via ``HERMES_KANBAN_DB``) calling ``kanban_show``/``kanban_comment``
with ``board=<other>`` used to get "task <id> not found" / "unknown task" —
the tool silently looked on the worker's OWN board because the resolver
resolves through the pin for fenced callers (PR#131913 side-effect screen,
pinned by tests/hermes_cli/test_kanban_board_path_priority.py). That error
was a lie: the card exists on <other>; the lookup never went there.

These tests pin the honest failure: an error naming the fence and the pinned
board, never a "not found"-style miss — and non-fenced cross-board tool use
must keep working exactly as before.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

FENCE_ENV = (
    "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
    "HERMES_KANBAN_RUN_ID", "HERMES_KANBAN_CLAIM_LOCK",
    "HERMES_DELEGATED_CHILD_CONTEXT",
)


@pytest.fixture(autouse=True)
def _clean_fence_env(monkeypatch):
    """Tests own their fence env; ambient worker pins must not leak in."""
    for key in FENCE_ENV:
        monkeypatch.delenv(key, raising=False)


def _two_boards(monkeypatch, tmp_path):
    """Board A (worker's own, one running card) + board B (one card to find)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    kb._INITIALIZED_PATHS.clear()
    kbc._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("board-a")
    kb.create_board("board-b")

    conn = kbc.connect(board="board-a")
    try:
        own_tid = kb.create_task(conn, title="own card", assignee="code-monkey",
                                 workspace_kind="scratch")
        claim = kb.claim_task(conn, own_tid)
        assert claim is not None
    finally:
        conn.close()

    conn = kbc.connect(board="board-b")
    try:
        other_tid = kb.create_task(conn, title="card on B", assignee="ops",
                                   workspace_kind="scratch")
    finally:
        conn.close()
    return kb, own_tid, other_tid


def _pin_worker_to_board_a(monkeypatch, kb, own_tid):
    """The exact env the dispatcher injects into a worker for board A."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path(board="board-a")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "board-a")
    monkeypatch.setenv("HERMES_KANBAN_TASK", own_tid)
    monkeypatch.setenv("HERMES_PROFILE", "code-monkey")


def _error_of(result_json: str) -> str:
    payload = json.loads(result_json)
    assert isinstance(payload.get("error"), str), f"expected an error payload, got {payload!r}"
    return payload["error"]


def test_dispatched_worker_cross_board_board_arg_names_the_fence(monkeypatch, tmp_path):
    """board=<other> from a fenced worker: error names the fence AND the pinned
    board, never a "not found"-style miss, and writes nothing to any board."""
    kb, own_tid, other_tid = _two_boards(monkeypatch, tmp_path)
    _pin_worker_to_board_a(monkeypatch, kb, own_tid)

    from tools import kanban_tools as kt

    show_result = kt._handle_show({"task_id": other_tid, "board": "board-b"})
    show_err = _error_of(show_result)
    assert "not found" not in show_err.lower(), (
        f"the tool lied: {show_err!r} — the card exists on board-b; the lookup "
        "never left the pinned board")
    assert "fenc" in show_err.lower(), f"error must name the fence: {show_err!r}"
    assert "board-a" in show_err, f"error must name the pinned board: {show_err!r}"
    assert "relay" in show_err.lower(), f"error must name a sanctioned route: {show_err!r}"

    comment_result = kt._handle_comment(
        {"task_id": other_tid, "board": "board-b", "body": "handoff note"})
    comment_err = _error_of(comment_result)
    assert "not found" not in comment_err.lower()
    assert "unknown task" not in comment_err.lower()
    assert "fenc" in comment_err.lower(), f"error must name the fence: {comment_err!r}"
    assert "board-a" in comment_err, f"error must name the pinned board: {comment_err!r}"

    # Fail-fast means NOTHING was written anywhere: no comment landed on board B's
    # card, and none leaked into the worker's own pinned board either.
    from hermes_cli import kanban_db_connect as kbc
    for board in ("board-a", "board-b"):
        conn = kbc.connect(board=board)
        try:
            assert kb.list_comments(conn, other_tid) == [], f"refused call mutated {board}"
        finally:
            conn.close()

    # A malformed slug still gets the slug validation, not the fence error: the
    # fence check re-uses the resolver's own validator and keeps it first in line.
    bad_err = _error_of(kt._handle_show({"task_id": other_tid, "board": "Bad Slug!"}))
    assert "invalid board slug" in bad_err, bad_err
    assert "fenc" not in bad_err.lower(), bad_err


def test_dispatched_worker_own_board_explicit_arg_still_works(monkeypatch, tmp_path):
    """board=<pinned> from the same fenced worker is a no-op override, not a
    refusal: same-board ids must resolve identically with and without the
    explicit board param (pm's evidence line, 2026-12-12)."""
    kb, own_tid, _other = _two_boards(monkeypatch, tmp_path)
    _pin_worker_to_board_a(monkeypatch, kb, own_tid)

    from tools import kanban_tools as kt

    without = json.loads(kt._handle_show({"task_id": own_tid}))
    with_arg = json.loads(kt._handle_show({"task_id": own_tid, "board": "board-a"}))
    assert "error" not in without, without
    assert "error" not in with_arg, with_arg
    assert without["task"]["id"] == own_tid
    assert with_arg["task"]["id"] == own_tid


def test_non_fenced_session_cross_board_board_arg_still_returns_the_card(monkeypatch, tmp_path):
    """Control legs: the identical board='board-b' call from a session with no
    fence marker must still return the card — non-fenced cross-board tool use
    must not regress. Leg 1: no board env at all. Leg 2: board pins present but
    no HERMES_KANBAN_TASK / delegation marker (the CLI-trumps-pin shape)."""
    kb, _own_tid, other_tid = _two_boards(monkeypatch, tmp_path)
    from tools import kanban_tools as kt

    clean = json.loads(kt._handle_show({"task_id": other_tid, "board": "board-b"}))
    assert "error" not in clean, clean
    assert clean["task"]["id"] == other_tid

    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path(board="board-a")))
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "board-a")
    monkeypatch.setenv("HERMES_PROFILE", "pm")
    pinned = json.loads(kt._handle_show({"task_id": other_tid, "board": "board-b"}))
    assert "error" not in pinned, pinned
    assert pinned["task"]["id"] == other_tid

    written = json.loads(kt._handle_comment(
        {"task_id": other_tid, "board": "board-b", "body": "cross-board note"}))
    assert "error" not in written, written
    assert written["ok"] is True
