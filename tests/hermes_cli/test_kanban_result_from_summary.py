"""``complete_task`` persists ``summary`` as ``result`` when ``result`` is empty.

A close that carried only ``summary`` used to land with ``result`` NULL and
``result_len: 0`` on its ``completed`` event: the evidence gate accepts a
stripped summary, so the close went through, but the card itself read mute.
An explicit ``result`` still wins, and a close with neither field is still
refused by ``EmptyCompletionError``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

MOTIVO = "APPROVE published on PR #1 at the exact head abc123; suite 3/3; CI green."


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _claimed_task(conn) -> str:
    tid = kb.create_task(conn, title="demo", assignee="coder")
    assert kb.claim_task(conn, tid, claimer=kb._claimer_id()) is not None
    return tid


def _row(conn, tid):
    return conn.execute(
        "SELECT status, result FROM tasks WHERE id = ?", (tid,)
    ).fetchone()


def _completed_payload(conn, tid) -> dict:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'completed'",
        (tid,),
    ).fetchone()
    assert row is not None, "no completed event"
    return json.loads(row["payload"]) if row["payload"] else {}


def test_summary_only_becomes_the_result(conn):
    tid = _claimed_task(conn)
    assert kb.complete_task(conn, tid, summary=MOTIVO) is True
    row = _row(conn, tid)
    assert row["status"] == "done"
    assert row["result"] == MOTIVO
    assert _completed_payload(conn, tid)["result_len"] == len(MOTIVO)


def test_explicit_result_is_stored_verbatim(conn):
    tid = _claimed_task(conn)
    assert kb.complete_task(conn, tid, result="explicit reason") is True
    assert _row(conn, tid)["result"] == "explicit reason"


def test_result_wins_over_summary(conn):
    tid = _claimed_task(conn)
    assert kb.complete_task(conn, tid, summary=MOTIVO, result="explicit reason") is True
    assert _row(conn, tid)["result"] == "explicit reason"
    # The handoff keeps the summary: only the card's ``result`` falls back.
    run = conn.execute(
        "SELECT summary FROM task_runs WHERE task_id = ? ORDER BY id DESC", (tid,)
    ).fetchone()
    assert run is not None and run["summary"] == MOTIVO


def test_whitespace_result_falls_back_to_summary(conn):
    tid = _claimed_task(conn)
    assert kb.complete_task(conn, tid, summary=MOTIVO, result="   ") is True
    assert _row(conn, tid)["result"] == MOTIVO


def test_close_without_evidence_is_still_refused(conn):
    tid = _claimed_task(conn)
    with pytest.raises(kb.EmptyCompletionError):
        kb.complete_task(conn, tid)
    row = _row(conn, tid)
    assert row["status"] == "running"
    assert not row["result"]
    kinds = [
        r["kind"]
        for r in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id", (tid,)
        ).fetchall()
    ]
    assert "completion_blocked_empty_result" in kinds
    assert "completed" not in kinds


def test_whitespace_summary_alone_is_still_refused(conn):
    tid = _claimed_task(conn)
    with pytest.raises(kb.EmptyCompletionError):
        kb.complete_task(conn, tid, summary="   ")
    assert _row(conn, tid)["status"] == "running"
