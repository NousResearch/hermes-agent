"""Idempotent decompose guard: zero-cost pre-check, durable attempts/backoff,
and the kernel paths that let auto-decompose park a triage card (#109566).

The aux LLM is mocked — every test asserts on what was *billed* (the mock's
call count) and on durable rows (tasks/task_events), never on log strings.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_graph as graph
from hermes_cli import kanban_decompose as decomp
from hermes_cli import kanban_decompose_state as dstate
from hermes_cli import kanban_diagnostics as kd
from hermes_cli import kanban_specify as spec


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _triage(conn, **kw) -> str:
    return kb.create_task(conn, title=kw.pop("title", "rough idea"), body="do the thing",
                          triage=True, **kw)


def _decomposed_root_with_children(conn) -> tuple[str, list[str]]:
    tid = _triage(conn, title="ship it")
    kids = graph.decompose_triage_task(
        conn, tid, root_assignee="orchestrator",
        children=[{"title": "child", "body": "spec", "assignee": "worker", "parents": []}],
        author="seed",
    )
    assert kids
    return tid, kids


def _move_back_to_triage(conn, tid: str) -> None:
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'triage' WHERE id = ?", (tid,))


# ---------------------------------------------------------------------------
# Pre-check: 0 aux calls
# ---------------------------------------------------------------------------


def test_already_decomposed_triage_card_costs_zero_aux_calls(kanban_home):
    with kbc.connect() as conn:
        tid, _kids = _decomposed_root_with_children(conn)
        _move_back_to_triage(conn, tid)

    mock = MagicMock(return_value=_fake_aux_response('{"fanout": false}'))
    with patch("agent.auxiliary_client.call_llm", mock):
        outcome = decomp.decompose_task(tid, author="me")

    assert outcome.ok is False
    assert outcome.kind == "terminal" and outcome.code == "already_decomposed"
    assert mock.call_count == 0, "the pre-check must refuse before the paid aux call"


def test_block_loop_parked_triage_card_costs_zero_aux_calls(kanban_home):
    with kbc.connect() as conn:
        tid = _triage(conn, title="looping card")
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "block_loop_detected",
                             {"kind": "needs_input", "recurrences": 2, "source_status": "ready"})
            conn.execute("UPDATE tasks SET block_kind = 'needs_input', block_recurrences = 2 "
                         "WHERE id = ?", (tid,))

    mock = MagicMock(return_value=_fake_aux_response('{"fanout": false}'))
    with patch("agent.auxiliary_client.call_llm", mock):
        outcome = decomp.decompose_task(tid, author="me")

    assert outcome.ok is False
    assert outcome.kind == "terminal" and outcome.code == "block_loop"
    assert mock.call_count == 0


def test_fresh_triage_card_still_decomposes(kanban_home):
    """Control: the pre-check refuses only permanent bars — a fresh card still runs."""
    with kbc.connect() as conn:
        tid = _triage(conn, title="fresh idea")

    payload = ('{"fanout": true, "rationale": "split", "tasks": ['
               '{"title": "child one", "body": "spec", "assignee": null, "parents": []}]}')
    mock = MagicMock(return_value=_fake_aux_response(payload))
    with patch("agent.auxiliary_client.call_llm", mock):
        outcome = decomp.decompose_task(tid, author="me")

    assert outcome.ok is True, outcome.reason
    assert mock.call_count == 1


def test_transient_failure_is_typed_retryable(kanban_home):
    with kbc.connect() as conn:
        tid = _triage(conn, title="provider down")

    def boom(**_kwargs):
        raise RuntimeError("503 upstream")

    with patch("agent.auxiliary_client.call_llm", boom):
        outcome = decomp.decompose_task(tid, author="me")

    assert outcome.ok is False
    assert outcome.kind == "transient"
    assert "LLM error" in outcome.reason


# ---------------------------------------------------------------------------
# Durable attempt streak: backoff, restart, reset
# ---------------------------------------------------------------------------


def test_attempt_backoff_grows_exponentially(kanban_home, monkeypatch):
    monkeypatch.setattr(dstate.random, "random", lambda: 0.0)
    delays = [dstate.decompose_backoff_seconds(n) for n in (1, 2, 3)]
    assert delays == [dstate.DECOMPOSE_BACKOFF_BASE_SECONDS,
                      2 * dstate.DECOMPOSE_BACKOFF_BASE_SECONDS,
                      4 * dstate.DECOMPOSE_BACKOFF_BASE_SECONDS]


def test_record_failure_persists_next_at_and_exhausts_budget(kanban_home, monkeypatch):
    monkeypatch.setattr(dstate.random, "random", lambda: 0.0)
    with kbc.connect() as conn:
        tid = _triage(conn, title="poison")

    first = dstate.record_decompose_failure(tid, "LLM error: Timeout", now=1_000)
    assert first.attempts == 1 and not first.exhausted
    assert first.next_at == 1_000 + dstate.DECOMPOSE_BACKOFF_BASE_SECONDS
    assert dstate.decompose_retry_after(tid, now=1_001) == first.next_at - 1_001

    # A fresh connection (the "restart") reads the same durable streak.
    second = dstate.record_decompose_failure(tid, "malformed", now=first.next_at)
    assert second.attempts == 2 and not second.exhausted
    assert second.next_at - first.next_at > first.next_at - 1_000

    third = dstate.record_decompose_failure(tid, "malformed", now=second.next_at)
    assert third.attempts == dstate.DECOMPOSE_ATTEMPT_LIMIT
    assert third.exhausted is True
    assert dstate.decompose_retry_after(tid, now=second.next_at) == 0


def test_success_resets_attempt_history(kanban_home):
    events = [
        {"kind": "created", "created_at": 1, "payload": {"status": "triage"}},
        {"kind": "decompose_attempt_failed", "created_at": 2,
         "payload": {"attempt": 1, "reason": "boom", "next_at": 302}},
        {"kind": "decomposed", "created_at": 3, "payload": {"child_ids": []}},
        {"kind": "decompose_attempt_failed", "created_at": 4,
         "payload": {"attempt": 1, "reason": "boom again", "next_at": 404}},
    ]
    state = dstate.decompose_attempts_from_events(events)
    assert state.attempts == 1, "a committed decomposition restarts the streak"


def test_unblock_resets_the_streak_and_park_resets_on_unblock(kanban_home):
    with kbc.connect() as conn:
        tid = _triage(conn, title="parked")
        for i in range(dstate.DECOMPOSE_ATTEMPT_LIMIT):
            dstate.record_decompose_failure(tid, "boom", now=1 + i)
        assert kb.block_task(conn, tid, reason="gave up", kind="needs_input",
                             resume_status="triage") is True
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        # A triage-origin park unblocks back to triage so the decomposer retries.
        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "triage"
        assert dstate.decompose_attempt_state(tid).attempts == 0


# ---------------------------------------------------------------------------
# Kernel: parking a triage card, unblocking a loop park
# ---------------------------------------------------------------------------


def test_block_task_on_triage_card_parks_blocked_not_triage(kanban_home):
    """Even a loop-parked triage card (block_kind + recurrences at the limit)
    parks to blocked — the breaker must not bounce it back to triage."""
    with kbc.connect() as conn:
        tid = _triage(conn, title="loop park")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET block_kind = 'needs_input', block_recurrences = 2 "
                         "WHERE id = ?", (tid,))
        assert kb.block_task(conn, tid, reason="refused", kind="needs_input",
                             resume_status="ready") is True
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        events = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
        assert events[-1].payload["source_status"] == "triage"
        assert events[-1].payload["resume_status"] == "ready"
        # A block-loop resume goes straight back to work (#122271).
        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "ready"


def test_park_expected_status_never_blocks_a_card_that_left_triage(kanban_home):
    """A triage park carries expected_status='triage': a card promoted to ready
    meanwhile is left alone (no accidental block of an actively runnable card)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="already promoted", assignee="worker")
    with kbc.connect() as conn:
        assert kb.block_task(conn, tid, reason="stale decompose refusal", kind="needs_input",
                             resume_status="triage", expected_status="triage") is False
        assert kb.get_task(conn, tid).status == "ready"


def test_unblock_accepts_loop_parked_triage_card_but_not_fresh_intake(kanban_home):
    """#122271: a card the block-loop breaker parked in triage is requeueable;
    a fresh triage idea is not 'blocked' and stays refused."""
    with kbc.connect() as conn:
        fresh = _triage(conn, title="fresh intake")
        assert kb.unblock_task(conn, fresh) is False
        assert kb.get_task(conn, fresh).status == "triage"

        parked = _triage(conn, title="loop park")
        with kb.write_txn(conn):
            kb._append_event(conn, parked, "block_loop_detected",
                             {"kind": "needs_input", "recurrences": 2, "source_status": "ready"})
            conn.execute("UPDATE tasks SET block_kind = 'needs_input', block_recurrences = 2 "
                         "WHERE id = ?", (parked,))
        assert kb.unblock_task(conn, parked) is True
        assert kb.get_task(conn, parked).status == "ready"


# ---------------------------------------------------------------------------
# specify --all skips loop parks; decompose sees them (to park them)
# ---------------------------------------------------------------------------


def test_specify_sweep_skips_block_loop_parked_cards(kanban_home):
    with kbc.connect() as conn:
        fresh = _triage(conn, title="fresh")
        looped = _triage(conn, title="looped")
        with kb.write_txn(conn):
            kb._append_event(conn, looped, "block_loop_detected",
                             {"kind": "needs_input", "recurrences": 2, "source_status": "ready"})

    assert spec.list_triage_ids() == [fresh]
    # The decomposer still lists it: its typed refusal is what parks the card.
    assert set(decomp.list_triage_ids()) == {fresh, looped}


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _decompose_diags(task, events, now=2_000):
    return [d for d in kd.compute_task_diagnostics(task, events, [], now=now, config={})
            if d.kind == "decompose_refused"]


def _ev(ev_kind, ts, **payload):
    return {"kind": ev_kind, "created_at": ts, "payload": payload or None}


def test_diagnostic_flags_triage_card_already_decomposed():
    task = {"id": "t_1", "title": "x", "status": "triage"}
    events = [_ev("created", 10, status="triage"), _ev("decomposed", 20, child_ids=[])]
    diags = _decompose_diags(task, events)
    assert len(diags) == 1
    assert diags[0].data["reason_code"] == "already_decomposed"
    assert diags[0].severity == "warning"
    # A card still in triage cannot be unblocked; the hint must not promise it.
    assert not any("unblock" in a.payload.get("command", "") for a in diags[0].actions)
    assert "parks it blocked" in diags[0].detail


def test_diagnostic_parked_already_decomposed_points_to_work_requeue():
    task = {"id": "t_6", "title": "x", "status": "blocked"}
    events = [
        _ev("decomposed", 20, child_ids=[]),
        _ev("blocked", 30, kind="needs_input", source_status="triage", resume_status="ready",
            reason="task already has a committed decomposition (decomposed event); "
                   "refusing to call the decomposer again"),
    ]
    diags = _decompose_diags(task, events)
    assert len(diags) == 1
    assert diags[0].data["reason_code"] == "parked"
    assert any(a.kind == "cli_hint" and "unblock" in a.payload.get("command", "")
               for a in diags[0].actions)
    assert "will not be re-decomposed" in diags[0].detail
    assert "retry decomposition" not in diags[0].detail


def test_diagnostic_flags_block_loop_parked_triage_card():
    task = {"id": "t_2", "title": "x", "status": "triage"}
    events = [_ev("created", 10, status="triage"),
              _ev("block_loop_detected", 20, kind="needs_input", recurrences=2)]
    diags = _decompose_diags(task, events)
    assert len(diags) == 1
    assert diags[0].data["reason_code"] == "block_loop"


def test_diagnostic_flags_card_parked_by_decompose():
    task = {"id": "t_3", "title": "x", "status": "blocked"}
    events = [_ev("blocked", 30, kind="needs_input", source_status="triage",
                  reason="auto-decompose failed 3 times in a row; last error: boom")]
    diags = _decompose_diags(task, events)
    assert len(diags) == 1
    assert diags[0].data["reason_code"] == "parked"
    assert any(a.kind == "cli_hint" and "unblock" in a.payload.get("command", "")
               for a in diags[0].actions)


def test_diagnostic_clears_for_eligible_or_ordinary_blocked():
    fresh = {"id": "t_4", "title": "x", "status": "triage"}
    assert _decompose_diags(fresh, [_ev("created", 10, status="triage")]) == []

    blocked = {"id": "t_5", "title": "x", "status": "blocked"}
    ordinary = [_ev("blocked", 30, kind="needs_input", source_status="ready", reason="need info")]
    assert _decompose_diags(blocked, ordinary) == []
