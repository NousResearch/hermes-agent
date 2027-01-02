"""Tests for specify_triage_task — the DB-layer atomic promotion
from the triage column to todo. LLM-free by design."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_triage.promote import specify_triage_task


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        triage=True,
    )


def test_specify_rejects_blank_title(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn, title="rough")
    with kbc.connect() as conn, pytest.raises(ValueError):
        specify_triage_task(conn, tid, title="   ", body="ok")


def test_specify_records_audit_comment_only_when_author_given(kanban_home):
    # With author → comment added.
    with kbc.connect() as conn:
        tid1 = _create_triage(conn, title="a")
        specify_triage_task(
            conn, tid1, title="A-spec", body="b", author="ace"
        )
        comments1 = kb.list_comments(conn, tid1)
    assert len(comments1) == 1
    assert "Specified" in comments1[0].body
    assert comments1[0].author == "ace"

    # Without author → no comment (silent).
    with kbc.connect() as conn:
        tid2 = _create_triage(conn, title="b")
        specify_triage_task(conn, tid2, title="B-spec", body="b")
        comments2 = kb.list_comments(conn, tid2)
    assert comments2 == []


def _park_after_failed_dispatch(conn):
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.kanban_triage.hold import is_loop_parked

    tid = kb.create_task(conn, title="needs a decision", assignee="default")
    assert kb.claim_task(conn, tid)
    assert kb.block_task(conn, tid, reason="waiting for input", kind="needs_input")
    assert kb.unblock_task(conn, tid)
    assert kb.claim_task(conn, tid)
    assert not dispatch._record_task_failure(
        conn, tid, "provider authentication failed", outcome="spawn_failed",
        failure_limit=2, release_claim=True, end_run=True,
    )
    # A reasonless block from ready does not synthesize a newer run.
    assert kb.get_task(conn, tid).status == "ready"
    assert kb.block_task(conn, tid, kind="needs_input")
    assert is_loop_parked(conn, tid)
    assert dispatch.check_respawn_guard(conn, tid) == "blocker_auth"
    return tid


@pytest.mark.parametrize("decompose", [False, True])
def test_only_explicit_recovery_restores_retry_budget(kanban_home, decompose):
    from hermes_cli import kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_graph import decompose_triage_task

    with kbc.connect_closing() as conn:
        tid = _park_after_failed_dispatch(conn)
        runs = kb.list_runs(conn, tid)

        def promote(explicit):
            if decompose:
                return decompose_triage_task(
                    conn, tid, root_assignee="default", children=[{"title": "check input"}],
                    allow_loop_parked=explicit,
                )
            return specify_triage_task(conn, tid, body="revised", allow_loop_parked=explicit)

        assert not promote(False)
        held = kb.get_task(conn, tid)
        assert held.status == "triage" and held.consecutive_failures == 1
        assert held.last_failure_error and held.block_recurrences == kb.BLOCK_RECURRENCE_LIMIT
        assert promote(True)
        task = kb.get_task(conn, tid)
        assert task.status == ("todo" if decompose else "ready")
        assert task.block_kind is None and task.block_recurrences == 0
        assert task.consecutive_failures == 0 and task.last_failure_error is None
        assert dispatch.check_respawn_guard(conn, tid) is None
        assert kb.list_runs(conn, tid) == runs
        assert [e.kind for e in kb.list_events(conn, tid)].count("triage_escalation_recovered") == 1
        if not decompose:
            assert kb.claim_task(conn, tid)
            assert not dispatch._record_task_failure(
                conn, tid, "provider authentication failed", outcome="spawn_failed",
                failure_limit=2, release_claim=True, end_run=True,
            )
            assert dispatch.check_respawn_guard(conn, tid) == "blocker_auth"


def test_failed_specification_rolls_back_recovery(kanban_home, monkeypatch):
    from hermes_cli.kanban_triage.hold import is_loop_parked

    with kbc.connect_closing() as conn:
        tid = _park_after_failed_dispatch(conn)
        before = kb.get_task(conn, tid)
        append = kb._append_event

        def fail_after_release(conn, task_id, kind, *args, **kwargs):
            if kind == "specified":
                raise RuntimeError("cannot record specification")
            return append(conn, task_id, kind, *args, **kwargs)

        monkeypatch.setattr(kb, "_append_event", fail_after_release)
        with pytest.raises(RuntimeError, match="cannot record specification"):
            specify_triage_task(conn, tid, body="revised", allow_loop_parked=True)
        assert is_loop_parked(conn, tid)
        assert kb.get_task(conn, tid) == before
