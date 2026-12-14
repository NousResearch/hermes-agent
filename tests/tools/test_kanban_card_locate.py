"""K-A10 tool-surface contracts: global card-id resolution + compact output.

An orchestrator (no ``HERMES_KANBAN_TASK``, no ``HERMES_KANBAN_DB``) calling a
kanban tool with only ``task_id`` no longer has to know which board holds the
card; a dispatched worker keeps its board pinned. ``compact`` bounds the
show/list payloads.
"""
from __future__ import annotations

import json

import pytest


@pytest.fixture
def two_boards(monkeypatch, tmp_path):
    """Two boards, one card on ``beta``; no worker/task env in scope."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-orchestrator")
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
                "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("alpha")
    kb.create_board("beta")
    with kbc.connect_closing(board="beta") as conn:
        tid = kb.create_task(conn, title="card on beta")
        kb.block_task(conn, tid, reason="probe block")
    return tid


def _show(args: dict) -> dict:
    from tools import kanban_tools as kt
    return json.loads(kt._handle_show(args))


def test_show_resolves_unique_board(two_boards):
    payload = _show({"task_id": two_boards})
    assert payload["task"]["title"] == "card on beta"
    assert payload["board"] == "beta"


def test_show_ambiguous_ids_rejected(two_boards, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing(board="alpha") as conn:
        conn.execute(
            "INSERT INTO tasks (id, title, body, status, priority, created_at,"
            " workspace_kind, claim_lock) VALUES (?, ?, '', 'ready', 0,"
            " strftime('%s','now'), 'scratch', NULL)", (two_boards, "shared id"))
        conn.commit()
    payload = _show({"task_id": two_boards})
    assert payload.get("task") is None
    error = payload.get("error", "")
    assert "alpha" in error and "beta" in error and "nothing changed" in error


def test_show_unknown_id_rejected(two_boards):
    payload = _show({"task_id": "t_deadbeef"})
    assert payload.get("task") is None
    assert "no such task" in payload.get("error", "")


def test_show_compact_bounds_payload(two_boards):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing(board="beta") as conn:
        for i in range(6):
            kb.add_comment(conn, two_boards, "orch", f"note {i}")
        for i in range(6):
            kb.add_comment(conn, two_boards, "orch", f"extra {i}")
            conn.execute(
                "INSERT INTO task_runs (task_id, status, started_at) VALUES (?, 'done',"
                " strftime('%s','now'))", (two_boards,))
        conn.commit()

    full = _show({"task_id": two_boards})
    assert "worker_context" in full
    assert len(full["comments"]) == 12

    compact = _show({"task_id": two_boards, "compact": True})
    assert compact["compact"] is True
    assert "worker_context" not in compact
    assert len(compact["comments"]) == 3
    assert len(compact["runs"]) == 3
    assert len(compact["events"]) == 5


def test_list_compact_returns_routing_fields(two_boards):
    from tools import kanban_tools as kt
    rows = json.loads(kt._handle_list({"compact": True, "board": "beta"}))["tasks"]
    assert rows and rows[0]["title"] == "card on beta"
    assert set(rows[0]) == {
        "id", "title", "status", "assignee", "priority", "tenant",
        "parent_count", "child_count"}


def test_worker_fence_keeps_pinned_board(two_boards, monkeypatch):
    """A dispatched worker on another board cannot reach the beta card."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_home() / "pinned.db"))
    with kbc.connect_closing() as conn:
        mine = kb.create_task(conn, title="my own card")
    monkeypatch.setenv("HERMES_KANBAN_TASK", mine)
    payload = _show({"task_id": two_boards})
    assert payload.get("task") is None
    # The pin holds: the worker only ever sees its own board's cards.
    assert "not found" in payload.get("error", "")
    assert payload.get("board") in (None, "default")


def test_comment_resolves_unique_board(two_boards):
    from tools import kanban_tools as kt
    out = kt._handle_comment({"task_id": two_boards, "body": "resolved across boards"})
    payload = json.loads(out)
    assert payload.get("error") is None, payload
    assert payload["board"] == "beta"


def test_unblock_resolves_unique_board(two_boards):
    from tools import kanban_tools as kt
    payload = json.loads(kt._handle_unblock({"task_id": two_boards}))
    assert payload.get("error") is None, payload
    assert payload["board"] == "beta"
    assert payload["status"] in ("ready", "todo")