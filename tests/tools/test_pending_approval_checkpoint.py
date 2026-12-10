"""R slice 2: a queued pending approval must leave a durable, resumable trace.

The approval queue lives in process memory (``_pending`` in ``approval/gate.py``),
so an approval nobody answered dies with the process: the turn is lost and the
user is asked again from scratch. The checkpoint is the durable half of that
story -- it must carry exactly the payload a resume needs, under a
deterministic id, and it must never break the approval path when the state
database is not there.
"""
from __future__ import annotations

import time

import pytest

from persistence_assembly import open_persistence, profile_scope


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    handle = open_persistence(profile_scope(home=tmp_path))
    store = handle._bound_store().holder()
    yield store
    handle.close()


def _wait_for_rows(db, session_id, expected, timeout=5.0):
    """The durable trace is written by a background worker, so wait for it."""
    deadline = time.monotonic() + timeout
    rows = []
    while time.monotonic() < deadline:
        rows = db.list_run_checkpoints(session_id=session_id)
        if len(rows) >= expected:
            return rows
        time.sleep(0.02)
    return rows


def test_queue_pending_approval_persists_a_resumable_checkpoint(db):
    from approval.gate import queue_pending_approval

    queue_pending_approval(
        "sess-42",
        {
            "command": "git status",
            "pattern_key": "Bash(git status)",
            "description": "read-only git",
        },
    )

    rows = _wait_for_rows(db, "sess-42", 1)
    assert len(rows) == 1, "the pending approval left no checkpoint"
    row = rows[0]
    assert row["status"] == "resumable"
    assert row["state"]["command"] == "git status"
    assert row["state"]["pattern_key"] == "Bash(git status)"
    assert row["state"]["description"] == "read-only git"


def test_queue_pending_approval_is_idempotent_for_the_same_pattern(db):
    from approval.gate import queue_pending_approval

    pending = {
        "command": "git status",
        "pattern_key": "Bash(git status)",
        "description": "read-only git",
    }
    queue_pending_approval("sess-42", pending)
    queue_pending_approval("sess-42", pending)

    rows = _wait_for_rows(db, "sess-42", 1)
    assert len(rows) == 1, "the same pending approval owns one checkpoint"
    assert rows[0]["resume_count"] == 0


def test_queue_pending_approval_survives_a_broken_state_database(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("state database unavailable")

    monkeypatch.setattr("persistence_assembly.open_persistence", boom)

    from approval.gate import queue_pending_approval

    # The approval path must keep working even when nothing can be persisted.
    queue_pending_approval(
        "sess-43",
        {"command": "ls", "pattern_key": "Bash(ls)", "description": "list"},
    )


def test_queue_pending_approval_does_not_wait_for_the_durable_trace(monkeypatch):
    """The approval path carries a fail-closed deadline.

    The guard that answers an unanswered approval has to do it in seconds,
    not in seconds plus a database round trip, so the durable trace must be
    written off that path.
    """

    def slow_persist(session_id, approval):
        time.sleep(2.0)

    monkeypatch.setattr(
        "hermes_state_run_checkpoints.persist_pending_approval", slow_persist
    )

    from approval.gate import queue_pending_approval

    started = time.perf_counter()
    queue_pending_approval(
        "sess-44",
        {"command": "ls", "pattern_key": "Bash(ls)", "description": "list"},
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.5, f"the approval path waited {elapsed:.2f}s for the durable trace"
