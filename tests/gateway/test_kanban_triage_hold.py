"""A card parked by the unblock-loop breaker waits for a person: sweeps skip it, naming it releases it."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban as cli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from plugins.kanban.dashboard import plugin_api as board_ui

REPLIES = {
    "single": json.dumps({"fanout": False, "title": "clear", "body": "spec"}),
    "graph": json.dumps({"fanout": True, "tasks": [{"title": "child"}]}),
}


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "home"))
    for name in ("HERMES_KANBAN_TASK", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    kb.init_db()
    state = SimpleNamespace(billed=0, reply=REPLIES["single"], during_call=lambda: None)

    def call_llm(**_kwargs):
        state.billed += 1
        state.during_call()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=state.reply))])

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    state.tick = lambda: kwd._KanbanDispatcher(kb, settings).auto_decompose_tick(5)
    with kbc.connect_closing() as conn:
        state.conn = conn
        yield state


def _block(conn, tid):
    assert kb.claim_task(conn, tid) and kb.block_task(conn, tid, reason="need the owner's OK", kind="needs_input")


def _held(conn):
    tid = kb.create_task(conn, title="needs a person", assignee="default")
    _block(conn, tid)
    assert kb.unblock_task(conn, tid)
    _block(conn, tid)
    assert kb.get_task(conn, tid).status == "triage"
    return tid


def _kanban(*argv):
    parser = cli.argparse.ArgumentParser()
    cli.build_parser(parser.add_subparsers())
    return cli.kanban_command(parser.parse_args(["kanban", *argv]))


@pytest.mark.parametrize("reply", REPLIES)
def test_nothing_unattended_takes_a_held_card(board, monkeypatch, reply):
    board.reply = REPLIES[reply]
    held = _held(board.conn)
    before = kb.get_task(board.conn, held)

    board.tick()
    _kanban("specify", "--all")
    _kanban("decompose", "--all")
    assert not kb.unblock_task(board.conn, held)  # what the kanban_unblock tool calls
    other = _held(board.conn)
    _kanban("unblock", held, other)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for verb in ("specify", "decompose", "unblock"):
        assert _kanban(verb, held) == 1
    monkeypatch.delenv("HERMES_CRON_SESSION")
    kb.recompute_ready(board.conn)
    assert (board.billed, kb.get_task(board.conn, held)) == (0, before)

    # The breaker can trip while the model is still answering for the same card.
    late = kb.create_task(board.conn, title="late", assignee="default")
    _block(board.conn, late)
    assert kb.unblock_task(board.conn, late)
    with kb.write_txn(board.conn):
        board.conn.execute("UPDATE tasks SET status = 'triage' WHERE id = ?", (late,))

    def trip():
        with kb.write_txn(board.conn):
            board.conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (late,))
        _block(board.conn, late)

    board.during_call = trip
    assert board.tick() == 0 and board.billed == 1
    assert kb.get_task(board.conn, late).status == "triage" and not kb.child_ids(board.conn, late)


@pytest.mark.parametrize("release", [
    lambda conn, tid: _kanban("unblock", tid) == 0,
    lambda conn, tid: _kanban("specify", tid) == 0,
    lambda conn, tid: _kanban("decompose", tid) == 0,
    lambda conn, tid: board_ui.specify_task_endpoint(tid, board_ui.SpecifyBody(), board=None)["ok"],
    lambda conn, tid: board_ui.decompose_task_endpoint(tid, board_ui.DecomposeBody(), board=None)["ok"],
    lambda conn, tid: board_ui._drag_to(conn, tid, "ready"),
], ids=["unblock", "specify", "decompose", "board-specify", "board-decompose", "board-ready"])
def test_a_person_releases_a_held_card_by_naming_it(board, release):
    held = _held(board.conn)
    assert release(board.conn, held)
    assert kb.get_task(board.conn, held).status == "ready"
    _block(board.conn, held)  # nothing changed: the card waits again (a rewrite only resets its block count)
    assert board.tick() == 0 and kb.get_task(board.conn, held).status in ("triage", "blocked")