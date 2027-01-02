"""A board can require named completion evidence; other boards are unaffected."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.create_board("research")
    _set_rule(["dataset_receipt"])
    return home


def _set_rule(keys):
    path = kb.board_metadata_path("research")
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["completion_check"] = {"required_metadata": keys}
    path.write_text(json.dumps(meta), encoding="utf-8")


def _status(conn, task_id):
    return conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()["status"]


def _running_card_with_child(conn):
    parent = kb.create_task(conn, title="collect dataset", assignee="researcher")
    child = kb.create_task(conn, title="analyse dataset", assignee="analyst", parents=[parent])
    assert kb.claim_task(conn, parent, claimer=kb._claimer_id()) is not None
    return parent, child


def test_research_board_refuses_until_receipt_then_accepts_once(home):
    # The connection, not the ambient current board, decides which rule applies.
    with kbc.connect_closing(board="research") as conn:
        card, child = _running_card_with_child(conn)
        with pytest.raises(ValueError, match="dataset_receipt"):
            kb.complete_task(conn, card, summary="dataset collected", metadata={"rows": 10})
        assert _status(conn, card) == "running"
        assert _status(conn, child) == "todo"
        kinds = [r["kind"] for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ?", (card,))]
        assert "completion_blocked_board_check" in kinds and "completed" not in kinds
        # A dispatcher tick with nothing to do is not a completion either.
        kbd.dispatch_once(conn, dry_run=True)
        assert _status(conn, card) == "running"
        assert _status(conn, child) == "todo"

        receipt = {"dataset_receipt": "sha256:4be1", "rows": 10}
        assert kb.complete_task(conn, card, summary="dataset collected", metadata=receipt) is True
        assert _status(conn, card) == "done"
        assert _status(conn, child) == "ready"
        assert kb.complete_task(conn, card, summary="again", metadata=receipt) is False

    with kbc.connect_closing(board="default") as conn:
        card, _ = _running_card_with_child(conn)
        assert kb.complete_task(conn, card, summary="no rule on this board") is True


def test_commit_rechecks_run_and_current_rule(home):
    from hermes_cli import kanban_board_completion_check as bcc

    with kbc.connect_closing(board="research") as conn:
        card, child = _running_card_with_child(conn)
        receipt = {"dataset_receipt": "sha256:4be1"}
        checked = bcc.prepare(conn, card, receipt)
        # The run that was checked is no longer the task's run at commit time.
        assert kb.reclaim_task(conn, card, reason="operator reclaim") is True
        assert kb.claim_task(conn, card, claimer=kb._claimer_id()) is not None
        with kbc.write_txn(conn):
            assert bcc.recheck(conn, card, checked, receipt) is False

        # The board tightened its rule after the pre-check: commit refuses and rolls back.
        checked = bcc.prepare(conn, card, receipt)
        _set_rule(["dataset_receipt", "license"])
        with pytest.raises(bcc.BoardCompletionCheckError, match="license"):
            with kbc.write_txn(conn):
                bcc.recheck(conn, card, checked, receipt)
        assert _status(conn, card) == "running"
        assert _status(conn, child) == "todo"
