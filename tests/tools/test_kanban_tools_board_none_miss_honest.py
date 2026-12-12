"""A board-less kanban miss must name the board it actually searched.

Card t_daf908d9 (sibling of t_1da3efda / PR #351, different lane): with no
``board=`` argument the resolver answers from whatever the machine-global
pointer ``<hermes home>/kanban/current`` names. When the card is not there,
the tool used to say a bare "unknown task <id>" / "task <id> not found" —
which reads like the card does not exist anywhere, when the honest sentence
is "board B (chosen by the current-pointer file) was searched and the card
is not on it; pass board=<slug> to search another board".

These tests pin the honest failure for the board=None lane — error text only.
The resolver (``kanban_db_path`` / ``_board_path`` / ``get_current_board``)
keeps byte-identical return values (its priority contract is frozen,
unedited, by tests/hermes_cli/test_kanban_board_path_priority.py), the hint
never fires for explicit-board misses, ``HERMES_KANBAN_BOARD``-selected
lookups, pinned sessions, or malformed ids, and it never probes any other
board's database.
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
def _clean_board_env(monkeypatch):
    """Tests own their board env; ambient worker pins must not leak in."""
    for key in FENCE_ENV:
        monkeypatch.delenv(key, raising=False)


def _two_boards_with_pointer_on_b(monkeypatch, tmp_path):
    """Card A lives on board-a; the machine-global current-pointer names
    board-b; nothing sets ``HERMES_KANBAN_DB``/``HERMES_KANBAN_BOARD`` — the
    exact shape of pm's hit (island-of-misfit-cards pointer, gpud card)."""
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
        tid_a = kb.create_task(conn, title="card on A", assignee="ops",
                               workspace_kind="scratch")
    finally:
        conn.close()
    conn = kbc.connect(board="board-b")
    try:
        kb.create_task(conn, title="card on B", assignee="ops",
                       workspace_kind="scratch")
    finally:
        conn.close()

    pointer = kb.set_current_board("board-b")
    assert pointer.read_text(encoding="utf-8").strip() == "board-b"
    return kb, tid_a, pointer


def _error_of(result_json: str) -> str:
    payload = json.loads(result_json)
    assert isinstance(payload.get("error"), str), f"expected an error payload, got {payload!r}"
    return payload["error"]


def _wrap_connect_paths(monkeypatch) -> list[str]:
    """Record every DB path any connect() opens during the call — the
    'no other board was consulted' instrument."""
    from hermes_cli import kanban_db_connect as kbc

    opened: list[str] = []
    real_connect = kbc.connect

    def spy_connect(db_path=None, *, board=None):
        from hermes_cli import kanban_db as kb
        path = db_path if db_path is not None else kb.kanban_db_path(board=board)
        opened.append(str(path))
        return real_connect(db_path, board=board)

    monkeypatch.setattr(kbc, "connect", spy_connect)
    return opened


def test_board_none_miss_names_searched_board_pointer_and_remedy(monkeypatch, tmp_path):
    """The core honesty leg: kanban_comment with no board=, pointer=board-b,
    card on board-a. The error must keep its original miss phrase containing
    the task id AND name board-b, the pointer path, and the board= remedy."""
    _kb, tid_a, pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    from tools import kanban_tools as kt

    err = _error_of(kt._handle_comment({"task_id": tid_a, "body": "relay note"}))

    assert f"unknown task {tid_a}" in err, (
        f"the matcher phrase containing the task id must survive: {err!r}")
    assert "board-b" in err, f"error must name the board actually searched: {err!r}"
    assert str(pointer) in err, f"error must name the pointer file that chose it: {err!r}"
    assert "board=" in err, f"error must name the board=<slug> remedy: {err!r}"
    # A miss on the searched board, not a claim the card exists elsewhere.
    assert "board-a" not in err, f"error must not mention boards it never searched: {err!r}"


def test_board_none_miss_consults_only_the_resolved_board(monkeypatch, tmp_path):
    """No cross-board probing: every DB opened during the board=None miss is
    the resolved board's; other boards are neither read nor claimed about."""
    kb, tid_a, _pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    opened = _wrap_connect_paths(monkeypatch)
    from tools import kanban_tools as kt

    comment_err = _error_of(kt._handle_comment({"task_id": tid_a, "body": "relay note"}))
    assert "board-b" in comment_err, comment_err

    board_b_db = str(kb.kanban_db_path(board="board-b"))
    assert opened, "connect spy captured nothing"
    assert all(p == board_b_db for p in opened), (
        f"the miss probed other boards: {opened!r}")

    # Same instrument on the read lane (tool-layer miss class): kanban_show.
    opened.clear()
    show_err = _error_of(kt._handle_show({"task_id": tid_a}))
    assert f"task {tid_a} not found" in show_err, show_err
    assert "board-b" in show_err and str(_pointer) in show_err and "board=" in show_err
    assert all(p == board_b_db for p in opened), (
        f"the miss probed other boards: {opened!r}")


def test_malformed_id_still_reports_a_plain_miss(monkeypatch, tmp_path):
    """Control leg (holds before AND after): an id that CANNOT exist — not the
    kanban shape (``t_`` + 8 hex, ``_new_task_id``) — gets the bare miss with no
    hint, even on the pointer-driven board=None lane. And for a well-formed id
    that happens to exist on no board (t_deadbeef), the hint stays strictly
    factual: it names the ONE board searched and claims nothing about the
    others. (Distinguishing "absent everywhere" from "on another board" would
    need cross-board probing, which decision (3) forbids — the shape gate is
    the one signal the failed lookup holds without probing.)"""
    _kb, _tid_a, _pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    from tools import kanban_tools as kt

    for junk in ("t_nonexistent000", "42", "not-a-task"):
        err = _error_of(kt._handle_comment({"task_id": junk, "body": "hi"}))
        assert err == f"kanban_comment: unknown task {junk}", (junk, err)
        show_err = _error_of(kt._handle_show({"task_id": junk}))
        assert show_err == f"task {junk} not found", (junk, show_err)

    err = _error_of(kt._handle_comment({"task_id": "t_deadbeef", "body": "hi"}))
    assert err.startswith("kanban_comment: unknown task t_deadbeef"), err
    assert "board-a" not in err, f"must not mention boards never searched: {err!r}"
    assert "exists" not in err.lower(), f"must claim nothing about where the card is: {err!r}"


def test_explicit_board_miss_keeps_current_wording(monkeypatch, tmp_path):
    """Control leg: an explicit board= miss is already unambiguous (the
    caller named the board) — wording must NOT change."""
    _kb, _tid_a, _pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    from tools import kanban_tools as kt

    ghost = "t_deadbeef"
    err = _error_of(kt._handle_comment({"task_id": ghost, "board": "board-b",
                                        "body": "hi"}))
    assert err == f"kanban_comment: unknown task {ghost}", err

    show_err = _error_of(kt._handle_show({"task_id": ghost, "board": "board-a"}))
    assert show_err == f"task {ghost} not found", show_err


def test_pinned_session_gets_no_hint(monkeypatch, tmp_path):
    """Control leg: with ``HERMES_KANBAN_DB`` pinned the lookup IS an honest
    miss on the pinned board — the hint gate (no pin exists) keeps the plain
    wording so no existence information can leak through a new door."""
    kb, _tid_a, _pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path(board="board-a")))
    from tools import kanban_tools as kt

    ghost = "t_deadbeef"
    err = _error_of(kt._handle_comment({"task_id": ghost, "body": "hi"}))
    assert err == f"kanban_comment: unknown task {ghost}", err


def test_env_selected_board_gets_no_hint(monkeypatch, tmp_path):
    """Control leg: ``HERMES_KANBAN_BOARD`` outranks the pointer file in
    ``get_current_board``, so a miss in that lane was NOT chosen by the pointer
    — and the pointer here names another LIVE board (board-b), which any
    fallback sentence would falsely deny. The env selection is caller intent:
    wording stays byte-identical to main."""
    kb, _tid_a, pointer = _two_boards_with_pointer_on_b(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "board-a")

    # A real card that exists — on the board the pointer names, NOT the one
    # the env selects: the honest pointer story would be tempting and wrong.
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect(board="board-b")
    try:
        tid_b = kb.create_task(conn, title="card on B2", assignee="ops",
                               workspace_kind="scratch")
    finally:
        conn.close()

    from tools import kanban_tools as kt
    err = _error_of(kt._handle_comment({"task_id": tid_b, "body": "hi"}))
    assert err == f"kanban_comment: unknown task {tid_b}", err
    show_err = _error_of(kt._handle_show({"task_id": tid_b}))
    assert show_err == f"task {tid_b} not found", show_err
    assert str(pointer) not in err and str(pointer) not in show_err


def test_missing_pointer_falls_through_honestly(monkeypatch, tmp_path):
    """With NO pointer file the resolver answers 'default'. The error must
    name board 'default' and the remedy, but must NOT blame a pointer file
    that was never consulted."""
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

    conn = kbc.connect(board="board-a")
    try:
        tid_a = kb.create_task(conn, title="card on A", assignee="ops",
                               workspace_kind="scratch")
    finally:
        conn.close()
    assert not kb.current_board_path().exists()

    from tools import kanban_tools as kt
    err = _error_of(kt._handle_comment({"task_id": tid_a, "body": "hi"}))

    assert f"unknown task {tid_a}" in err, err
    assert "default" in err, f"must name the board actually searched: {err!r}"
    assert "board=" in err, err
    # The pointer path may appear ONLY inside the fallback clause that says it
    # does NOT name a live board — never as the thing that chose the board.
    assert "does not name a live board" in err, (
        f"must own the fallback instead of blaming the pointer: {err!r}")
    assert "chosen by" not in err, err
