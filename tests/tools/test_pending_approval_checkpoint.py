"""R slice 2: a queued pending approval must leave a durable, resumable trace.

The approval queue lives in process memory (``_pending`` in ``tools/approval.py``),
so an approval nobody answered dies with the process: the turn is lost and the
user is asked again from scratch. The checkpoint is the durable half of that
story -- it must carry exactly the payload a resume needs, under a
deterministic id, and it must never break the approval path when the state
database is not there.
"""
from __future__ import annotations

import pytest

from hermes_state import SessionDB


@pytest.fixture()
def db(tmp_path):
    return SessionDB(tmp_path / "state.db")


def test_queue_pending_approval_persists_a_resumable_checkpoint(db, monkeypatch):
    monkeypatch.setattr("hermes_state_registry.acquire", lambda db_path=None: db)

    from tools.approval import queue_pending_approval

    queue_pending_approval(
        "sess-42",
        {
            "command": "git status",
            "pattern_key": "Bash(git status)",
            "description": "read-only git",
        },
    )

    rows = db.list_run_checkpoints(session_id="sess-42")
    assert len(rows) == 1, "the pending approval left no checkpoint"
    row = rows[0]
    assert row["status"] == "resumable"
    assert row["state"]["command"] == "git status"
    assert row["state"]["pattern_key"] == "Bash(git status)"
    assert row["state"]["description"] == "read-only git"


def test_queue_pending_approval_is_idempotent_for_the_same_pattern(db, monkeypatch):
    monkeypatch.setattr("hermes_state_registry.acquire", lambda db_path=None: db)

    from tools.approval import queue_pending_approval

    pending = {
        "command": "git status",
        "pattern_key": "Bash(git status)",
        "description": "read-only git",
    }
    queue_pending_approval("sess-42", pending)
    queue_pending_approval("sess-42", pending)

    rows = db.list_run_checkpoints(session_id="sess-42")
    assert len(rows) == 1, "the same pending approval owns one checkpoint"
    assert rows[0]["resume_count"] == 0


def test_queue_pending_approval_survives_a_broken_state_database(monkeypatch):
    def boom(db_path=None):
        raise RuntimeError("state database unavailable")

    monkeypatch.setattr("hermes_state_registry.acquire", boom)

    from tools.approval import queue_pending_approval

    # The approval path must keep working even when nothing can be persisted.
    queue_pending_approval(
        "sess-43",
        {"command": "ls", "pattern_key": "Bash(ls)", "description": "list"},
    )
