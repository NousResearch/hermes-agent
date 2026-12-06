"""A lost tool response after a persisted kanban_complete must not turn the worker's retry into an error."""
from contextlib import closing
from pathlib import Path
import json

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    db = home / "drill.db"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    monkeypatch.setattr(Path, "home", lambda: home)
    for name in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_RUN_ID", "HERMES_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)
    kbc.init_db(db)
    with closing(kbc.connect(db)) as conn:
        assert Path(conn.execute("PRAGMA database_list").fetchone()[2]) == db
        yield conn, db


def create(conn, key="delivery-1", **kwargs):
    return kb.create_task(conn, title="synthetic authorized work", assignee="drill",
                          workspace_kind="dir", idempotency_key=key, **kwargs)


def test_lost_completion_ack_returns_persisted_receipt(board, monkeypatch):
    conn, _ = board
    from tools.registry import registry
    from tools import kanban_tools  # registers the real handlers
    tid = create(conn)
    owner = kb.claim_task(conn, tid, claimer="synthetic-owner")
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(owner.current_run_id))
    handler = registry.get_entry("kanban_complete").handler
    args = {"summary": "action already verified", "metadata": {"proof": "local-sink"}}
    first = json.loads(handler(args))
    assert first.get("ok"), first
    events_before = len(kb.list_events(conn, tid))
    second = json.loads(handler(args))
    assert second.get("ok"), second
    assert second.get("already_completed") is True
    assert second["run_id"] == first["run_id"]
    assert len(kb.list_events(conn, tid)) == events_before
    assert len(kb.list_runs(conn, tid)) == 1


@pytest.mark.parametrize("run_offset", [1, -1])
def test_another_attempt_cannot_receive_successful_completion_receipt(board, monkeypatch, run_offset):
    conn, _ = board
    from tools.registry import registry
    from tools import kanban_tools  # registers the real handlers
    tid = create(conn)
    owner = kb.claim_task(conn, tid, claimer="synthetic-owner")
    assert kb.complete_task(conn, tid, summary="verified", expected_run_id=owner.current_run_id)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(owner.current_run_id + run_offset))
    out = json.loads(registry.get_entry("kanban_complete").handler({"summary": "late"}))
    assert out.get("error"), out
    assert kb.latest_run(conn, tid).summary == "verified"
