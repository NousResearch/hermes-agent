"""Auto-decompose guard at the dispatcher tick boundary (#109566).

Behavioral: each test drives the REAL ``auto_decompose_tick`` against a real
board DB (temp HERMES_HOME) with only ``call_llm`` mocked, then asserts on the
number of billed aux calls and on durable rows (task status, events, comments,
diagnostics). A fresh ``_KanbanDispatcher`` per tick doubles as a gateway
restart: the attempt streak must survive it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_graph as graph
from hermes_cli import kanban_decompose_state as dstate
from hermes_cli import kanban_diagnostics as kd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def tick_env(kanban_home, monkeypatch):
    """One board named 'default', a controllable clock for backoff, zero jitter."""
    monkeypatch.setattr(kwd, "_board_slugs", lambda _kb: ["default"])
    clock = [1_000_000]
    monkeypatch.setattr(dstate, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(dstate.random, "random", lambda: 0.0)
    return clock


def _dispatcher():
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


def _run_tick() -> int:
    return asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 5))


def _triage(title: str = "rough idea") -> str:
    with kbc.connect() as conn:
        return kb.create_task(conn, title=title, body="do the thing", triage=True)


def _aux_reply(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def test_poison_card_bills_at_most_limit_times_then_parks_with_diagnostic(
    tick_env, caplog,
):
    """A card whose decompose always fails transiently: K calls max, durable
    backoff between them (skipping does not spend calls), then blocked +
    needs_input + comment + WARNING + diagnostic, and the next tick is free."""
    clock = tick_env
    tid = _triage("poison idea")
    calls: list[int] = []

    def boom(**_kwargs):
        calls.append(1)
        raise RuntimeError("503 upstream")

    with caplog.at_level(logging.WARNING), \
            patch("agent.auxiliary_client.call_llm", side_effect=boom):
        for expected in range(1, dstate.DECOMPOSE_ATTEMPT_LIMIT):
            _run_tick()
            assert len(calls) == expected
            # Second tick inside the backoff window: no call, streak kept.
            _run_tick()
            assert len(calls) == expected
            state = dstate.decompose_attempt_state(tid)
            assert state.attempts == expected
            clock[0] = state.next_at
        _run_tick()
        assert len(calls) == dstate.DECOMPOSE_ATTEMPT_LIMIT

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        events = kb.list_events(conn, tid)
        comments = kb.list_comments(conn, tid)
    assert (task.status, task.block_kind) == ("blocked", "needs_input")
    assert any("Auto-decomposer parked" in c.body for c in comments)
    assert any(e.kind == "blocked" and (e.payload or {}).get("source_status") == "triage"
               for e in events)
    diags = [d for d in kd.compute_task_diagnostics(task, events, [], config={})
             if d.kind == "decompose_refused"]
    assert diags and diags[0].data["reason_code"] == "parked"
    assert any(r.levelno >= logging.WARNING and "parked blocked" in r.getMessage()
               for r in caplog.records), "parking must be a WARNING, not a debug line"

    # Next tick: the card is out of triage — zero aux calls.
    with patch("agent.auxiliary_client.call_llm", side_effect=boom):
        _run_tick()
    assert len(calls) == dstate.DECOMPOSE_ATTEMPT_LIMIT


def test_already_decomposed_triage_card_costs_zero_aux_calls_and_parks(tick_env):
    tid = _triage("fanned out")
    with kbc.connect() as conn:
        kids = graph.decompose_triage_task(
            conn, tid, root_assignee="orchestrator",
            children=[{"title": "child", "body": "spec", "assignee": "worker", "parents": []}],
            author="seed",
        )
        assert kids
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'triage' WHERE id = ?", (tid,))

    mock = MagicMock(return_value=_aux_reply('{"fanout": false}'))
    with patch("agent.auxiliary_client.call_llm", mock):
        _run_tick()
        _run_tick()

    assert mock.call_count == 0
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
    assert (task.status, task.block_kind) == ("blocked", "needs_input")


def test_already_decomposed_park_unblocks_to_ready_and_next_tick_leaves_it_alone(tick_env):
    """The operator exit is real: park -> blocked/needs_input -> unblock -> ready,
    and the next tick neither re-parks the card nor calls the aux LLM."""
    tid = _triage("fanned out")
    with kbc.connect() as conn:
        kids = graph.decompose_triage_task(
            conn, tid, root_assignee="orchestrator",
            children=[{"title": "child", "body": "spec", "assignee": "worker", "parents": []}],
            author="seed",
        )
        assert kids
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'triage' WHERE id = ?", (tid,))

    mock = MagicMock(return_value=_aux_reply('{"fanout": false}'))
    with patch("agent.auxiliary_client.call_llm", mock):
        _run_tick()
        with kbc.connect() as conn:
            task = kb.get_task(conn, tid)
            assert (task.status, task.block_kind) == ("blocked", "needs_input")
            blocked = [e for e in kb.list_events(conn, tid) if e.kind == "blocked"]
            assert (blocked[-1].payload or {}).get("resume_status") == "ready"
            # Operator exit: unblock requeues the card for work, not back to
            # triage; parent-gating still holds — the root waits on its children.
            assert kb.unblock_task(conn, tid) is True
            assert kb.get_task(conn, tid).status == "todo"
        # The following tick must not return it to triage or re-park it.
        _run_tick()

    assert mock.call_count == 0
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "todo"


def test_block_loop_park_costs_zero_aux_calls_and_unblocks_to_ready(tick_env):
    tid = _triage("looping card")
    with kbc.connect() as conn:
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "block_loop_detected",
                             {"kind": "needs_input", "recurrences": 2, "source_status": "ready"})
            conn.execute("UPDATE tasks SET block_kind = 'needs_input', block_recurrences = 2 "
                         "WHERE id = ?", (tid,))

    mock = MagicMock(return_value=_aux_reply('{"fanout": false}'))
    with patch("agent.auxiliary_client.call_llm", mock):
        _run_tick()

    assert mock.call_count == 0
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        assert (task.status, task.block_kind) == ("blocked", "needs_input")
        # The loop park resumes to the pre-loop phase, not triage (#122271).
        assert kb.unblock_task(conn, tid) is True
        assert kb.get_task(conn, tid).status == "ready"


def test_stale_not_triage_outcome_does_not_park_the_card(tick_env):
    """A card that left triage while decompose ran must not be blocked for it."""
    tid = _triage("raced")
    with kbc.connect() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready', assignee = 'worker' WHERE id = ?",
                         (tid,))
    outcome = SimpleNamespace(
        ok=False, reason="task is not in triage (status='ready')", kind="terminal",
        code="not_triage", fanout=False, child_ids=None, new_title=None,
    )
    fake = SimpleNamespace(decompose_task=lambda _tid, author=None: outcome)
    assert kwd._KanbanDispatcher._decompose_one(fake, "default", tid) == 0
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "ready"


def test_success_after_a_failed_attempt_resets_the_streak(tick_env):
    clock = tick_env
    tid = _triage("eventually fine")

    with patch("agent.auxiliary_client.call_llm", side_effect=RuntimeError("503 transient")):
        _run_tick()
    state = dstate.decompose_attempt_state(tid)
    assert state.attempts == 1
    clock[0] = state.next_at

    payload = json.dumps({
        "fanout": True, "rationale": "split",
        "tasks": [{"title": "child one", "body": "spec", "assignee": None, "parents": []}],
    })
    mock = MagicMock(return_value=_aux_reply(payload))
    with patch("agent.auxiliary_client.call_llm", mock):
        _run_tick()

    assert mock.call_count == 1
    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        events = kb.list_events(conn, tid)
    assert task.status == "todo"
    assert any(e.kind == "decomposed" for e in events)
    assert dstate.decompose_attempts_from_events(events).attempts == 0
