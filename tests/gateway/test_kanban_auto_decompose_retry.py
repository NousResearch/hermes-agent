"""A card the auto-decomposer cannot decompose is not billed again on every dispatcher tick."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_db_graph import decompose_triage_task

GRAPH = json.dumps({"fanout": True, "tasks": [{"title": "child"}]})
SINGLE = json.dumps({"fanout": False, "title": "clear", "body": "spec"})


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "home"))
    kb.init_db()
    state = SimpleNamespace(billed=[], reply="not json", now=1_000_000.0)

    def call_llm(**kwargs):
        state.billed.append(kwargs["messages"][-1]["content"].split("Task id: ")[1].split()[0])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=state.reply))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    monkeypatch.setattr("time.time", lambda: state.now)
    # A new dispatcher per tick: only the board survives a gateway restart.
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    state.tick = lambda per_tick=5: kwd._KanbanDispatcher(kb, settings).auto_decompose_tick(per_tick)
    with kbc.connect_closing() as conn:
        state.conn = conn
        yield state


def test_failed_card_waits_longer_each_time_then_recovers(board):
    doomed = kb.create_task(board.conn, title="doomed", triage=True)
    for wait in (300, 600, 1200, 2400, 3600, 3600):
        before = len(board.billed)
        board.tick()
        board.now += wait - 1
        board.tick()
        assert len(board.billed) == before + 1
        board.now += 1
    board.tick()

    # A waiting card takes no slot from fresh intake, and an edit releases it at once.
    board.reply = SINGLE
    fresh = kb.create_task(board.conn, title="fresh", triage=True)
    assert board.tick(1) == 1 and board.billed[-1] == fresh
    kb.edit_task(board.conn, doomed, body="clearer")
    assert board.tick() == 1
    assert kb.get_task(board.conn, doomed).status != "triage"


def test_card_that_left_triage_for_a_moment_is_tried_again(board):
    from hermes_cli.kanban_triage.retry import record_failure

    card = kb.create_task(board.conn, title="moved and moved back", triage=True)
    assert record_failure(card, "moved out of triage", retry=False) is None
    board.reply = SINGLE
    assert board.tick() == 1


def test_root_that_owns_a_graph_is_billed_once_until_it_changes(board):
    root = kb.create_task(board.conn, title="root", triage=True)
    children = decompose_triage_task(board.conn, root, root_assignee=None, children=[{"title": "child"}])
    with kb.write_txn(board.conn):
        board.conn.execute("UPDATE tasks SET status = 'triage' WHERE id = ?", (root,))
        kb._append_event(board.conn, root, "status", {"status": "triage"})
    board.reply = GRAPH
    for _ in range(3):
        board.tick()
        board.now += 86400
    assert board.billed == [root] and kb.parent_ids(board.conn, root) == children

    board.reply = SINGLE
    kb.edit_task(board.conn, root, body="do this part yourself")
    assert board.tick() == 1
