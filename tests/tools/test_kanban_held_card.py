"""The board tools must honour the block-loop hold: a model cannot release a held triage card."""

from __future__ import annotations

import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_triage.hold import HELD_REASON


@pytest.fixture
def held_card(monkeypatch, tmp_path):
    """Orchestrator context with one card the breaker parked in triage."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_PROFILE", "test-orchestrator")
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID",
                "HERMES_KANBAN_CLAIM_LOCK", "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loops", assignee="default")
        for _ in range(kb.BLOCK_RECURRENCE_LIMIT):
            assert kb.claim_task(conn, tid) is not None
            assert kb.block_task(conn, tid, reason="stuck", kind="capability")
            if kb.get_task(conn, tid).status == "blocked":
                assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "triage"
    return tid


@pytest.mark.parametrize("tool,extra", [
    ("_handle_promote", {}),
    ("_handle_decompose", {"children": [{"title": "child"}]}),
])
def test_a_held_card_is_refused_and_stays_in_triage(held_card, tool, extra):
    from tools import kanban_tools as kt

    out = json.loads(getattr(kt, tool)({"task_id": held_card, **extra}))

    assert out.get("ok") is not True, out
    assert HELD_REASON in out["error"], out
    with kbc.connect() as conn:
        assert kb.get_task(conn, held_card).status == "triage"
        assert kb.child_ids(conn, held_card) == [] and kb.parent_ids(conn, held_card) == []
