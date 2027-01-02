"""``/goal handoff`` moves a chat goal onto one goal-mode Kanban card, and only one loop keeps running."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.goal_command import dispatch_goal_command, is_goal_control
from hermes_cli.goals import manager as goals


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_HOME", "HERMES_KANBAN_BOARD"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    goals._DB_CACHE.clear()
    kb.create_board("research")
    meta_path = kb.board_metadata_path("research")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(meta | {"create_policy": {"assignees": ["analyst"]}}), encoding="utf-8")
    yield home
    goals._DB_CACHE.clear()


def _goal(session_id: str) -> goals.GoalManager:
    mgr = goals.GoalManager(session_id=session_id, default_max_turns=10)
    mgr.set("Survey solar panel suppliers\nverify: a table of five suppliers with prices")
    mgr.add_subgoal("cite a source for every price")
    mgr.state.turns_used = 3
    goals.save_goal(session_id, mgr.state)
    return mgr


def _run(mgr, arg):
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


def _cards(board: str) -> list:
    with kbc.connect_closing(board=board) as conn:
        return [kb.get_task(conn, row["id"]) for row in conn.execute("SELECT id FROM tasks")]


def test_reviewed_handoff_creates_one_card_and_retries_idempotently(home):
    mgr = _goal("handoff-chat")
    assert is_goal_control("handoff analyst --yes")

    preview = _run(mgr, "handoff analyst")
    assert not preview.error and "--yes" in preview.output and "7 turns" in preview.output
    assert _cards("default") == [] and mgr.state.status == "active"

    done = _run(mgr, "handoff analyst --yes")
    [card] = _cards("default")
    assert not done.error and done.clear_pending == "pause" and card.id in done.output
    assert card.goal_mode and card.goal_max_turns == 7 and card.assignee == "analyst"
    assert "five suppliers" in card.body and "cite a source" in card.body
    assert goals.load_goal("handoff-chat").status == "paused"
    assert _run(mgr, "resume").error and goals.load_goal("handoff-chat").status == "paused"
    assert card.id in _run(mgr, "status").output and "/goal resume" not in _run(mgr, "status").output

    # The reply was lost and the pause never landed: the retry finishes the suspension, creates nothing.
    state = goals.load_goal("handoff-chat")
    state.status, state.paused_reason = "active", None
    goals.save_goal("handoff-chat", state)
    retried = _run(goals.GoalManager(session_id="handoff-chat"), "handoff analyst --yes")
    assert not retried.error and card.id in retried.output
    assert [c.id for c in _cards("default")] == [card.id]
    assert goals.load_goal("handoff-chat").status == "paused"


def test_foreign_board_needs_consent_and_refusal_keeps_goal_active(home):
    mgr = _goal("foreign-chat")

    unconsented = _run(mgr, "handoff analyst --board research --yes")
    assert "--consent-board" in unconsented.output and _cards("research") == []

    refused = _run(mgr, "handoff intern --board research --yes --consent-board")
    assert refused.error and "intern" in refused.output and _cards("research") == []
    assert goals.load_goal("foreign-chat").status == "active"

    created = _run(mgr, "handoff analyst --board research --yes --consent-board")
    assert not created.error and len(_cards("research")) == 1 and _cards("default") == []
    assert goals.load_goal("foreign-chat").status == "paused"
