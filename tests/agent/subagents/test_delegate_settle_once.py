"""Every accepted fan-out task settles once: recovery of a whole batch, late cost after a session reset, the
outcome read racing a finishing unit, a failed launch, and a finished unit letting go of its call (#171421)."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

import agent.subagents.spawn as dt
from agent.subagents import background as bg
from tests.agent.subagents.test_delegate_batch_limits import _Child, _entry, _install, _parent, _tasks
from tests.waiting import wait_until


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **k: (None, [], []))
    bg._reset_for_tests()
    yield
    bg._reset_for_tests()
    with _active_subagents_lock:
        for sid in [s for s in _active_subagents if s.startswith("sa-")]:
            _active_subagents.pop(sid, None)


def _row(delegation_id, task, result, state="completed"):
    return SimpleNamespace(delegation_id=delegation_id, task=task, result=result, state=state,
                           dispatched_at=1.0, completed_at=2.0)


# ── recovery of a whole batch ──────────────────────────────────────────────────────────────
def test_owner_exit_settles_every_task_of_a_whole_batch():
    state = next(iter(sorted(bg._FAILED_TASK_STATES)))
    row = _row("deleg_r", {"is_batch": True, "goals": ["a", "b", "c"]}, {"error": "owner exited"}, state=state)
    assert [index for index, *_ in bg._finished_tasks(row)] == [0, 1, 2]
    split = _row("deleg_r-2", {"is_batch": True, "goals": ["a", "b", "c"], "task_indexes": [1, 2]},
                 {"error": "owner exited"}, state=state)
    assert [index for index, *_ in bg._finished_tasks(split)] == [1, 2]


# ── late cost after a session reset ──────────────────────────────────────────────────────────────────────────
def _session(epoch=0):
    return SimpleNamespace(session_estimated_cost_usd=0.0, session_cost_source="none",
                           session_cost_status="unknown", _session_reset_epoch=epoch)


def _reset(parent):
    parent._session_reset_epoch += 1
    parent.session_estimated_cost_usd, parent.session_cost_source, parent.session_cost_status = 0.0, "none", "unknown"


def test_late_child_cost_is_charged_only_to_the_session_that_dispatched_it():
    from agent.subagents.results import settle_child_cost

    # joined, then the parent reset, then the worker exits with more spend
    parent, child = _session(), SimpleNamespace(session_estimated_cost_usd=0.10, _delegate_parent_epoch=0)
    settle_child_cost(child, parent, 0.10)
    assert parent.session_estimated_cost_usd == pytest.approx(0.10)
    _reset(parent)
    child.session_estimated_cost_usd = 0.35
    settle_child_cost(child)
    assert (parent.session_estimated_cost_usd, parent.session_cost_source) == (0.0, "none")

    # first joined only after the reset (a detached failure, a queued unit started after the switch)
    parent, child = _session(), SimpleNamespace(session_estimated_cost_usd=0.31, _delegate_parent_epoch=0)
    _reset(parent)
    settle_child_cost(child, parent, 0.31)
    assert (parent.session_estimated_cost_usd, parent.session_cost_status) == (0.0, "unknown")

    # no reset: settled exactly once
    parent, child = _session(), SimpleNamespace(session_estimated_cost_usd=0.20, _delegate_parent_epoch=0)
    settle_child_cost(child, parent, 0.20)
    child.session_estimated_cost_usd = 0.35
    settle_child_cost(child)
    settle_child_cost(child)
    assert parent.session_estimated_cost_usd == pytest.approx(0.35)
    assert (parent.session_cost_source, parent.session_cost_status) == ("subagent", "estimated")


# ── the outcome read vs a unit finishing between its queries ─────────────────────────────────────────────────
def test_a_unit_finishing_between_the_outcome_queries_keeps_its_call(monkeypatch):
    goals = ["a", "b"]
    first = _row("deleg_race-1", {"is_batch": True, "goals": goals, "task_indexes": [0]},
                 {"results": [{"task_index": 0, "status": "completed"}]})
    second = _row("deleg_race-2", {"is_batch": True, "goals": goals, "task_indexes": [1]},
                  {"results": [{"task_index": 1, "status": "completed"}]})
    reads = iter([(first,), (second, first)])
    monkeypatch.setattr(bg, "_finished_rows", lambda *a, **k: next(reads))
    monkeypatch.setattr(bg, "_running_task_indexes", lambda *a, **k: {})  # deleg_race-2 finished before this read
    _failed, outcomes = bg.delegation_outcomes_for_session(parent_session_id="p")
    assert [(o["delegation_id"], o["task_index"], o["status"]) for o in outcomes] == [
        ("deleg_race-1", 0, "completed"), ("deleg_race-2", 1, "completed")]


# ── a launch that raises leaves no queued rows ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("background", [False, True])
def test_a_failed_launch_releases_every_queued_child(monkeypatch, background):
    from agent.subagents import batch as batch_mod
    from agent.subagents.registry import _active_subagents

    closed = []

    def build(**kw):
        child = _Child(kw["task_index"])
        child.close = lambda: closed.append(kw["task_index"])
        return child

    _install(monkeypatch, {"max_concurrent_children": 2}, lambda task_index, **kw: _entry(task_index))
    monkeypatch.setattr(dt, "_build_child_agent", build)

    def boom(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(batch_mod, "_unit_fields" if background else "_run_children_parallel", boom)
    parent = _parent()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        dt.delegate_task(tasks=_tasks(2), background=background, parent_agent=parent)
    assert not [s for s in _active_subagents if s.startswith("sa-")]
    assert sorted(closed) == [0, 1]


def test_a_finished_unit_stays_listed_but_no_longer_holds_its_call(monkeypatch):
    """Up to 50 finished units stay listed for status queries; none of them may keep its call alive. Once a unit is
    terminal its row still reports the outcome, and its children (which reach the parent and credentials) can be collected; while it is still finalizing, a stop by id still finds them."""
    import gc
    import weakref

    from tests.tools.test_async_delegation import _drain_for

    children = []

    def build(**kw):
        child = _Child(kw["task_index"])
        children.append(weakref.ref(child))
        return child

    from agent.subagents.batch import _handed_off

    publishing, publish = threading.Event(), threading.Event()
    real_push, owned_while_finalizing = bg._push_completion_event, []

    def held_push(record, *a, **kw):  # the unit is still live (finalizing) until its completion is published
        owned_while_finalizing.append([_handed_off(ref()) for ref in children])
        publishing.set()
        assert publish.wait(30)  # bound: hang protection only
        return real_push(record, *a, **kw)

    monkeypatch.setattr(bg, "_push_completion_event", held_push)
    _install(monkeypatch, {"max_concurrent_children": 2}, lambda task_index, **kw: _entry(task_index))
    monkeypatch.setattr(dt, "_build_child_agent", build)
    handle = json.loads(dt.delegate_task(tasks=_tasks(2), background=True, parent_agent=_parent()))
    did = handle["delegation_id"]
    assert publishing.wait(30)
    publish.set()
    assert owned_while_finalizing == [[True, True]], "stop-by-id lost the unit before it settled"
    assert _drain_for(did, timeout=30) is not None
    row = wait_until(lambda: next((r for r in bg.list_async_delegations()
                                   if r["delegation_id"] == did and r["status"] not in bg._LIVE_STATES), None))
    assert row["status"] == "completed", row
    assert len(children) == 2
    from agent.subagents.registry import _active_subagents
    for i in range(2):  # this fake runner skips the real child run, which unregisters its child when it ends
        _active_subagents.pop(f"sa-{i}", None)
    gc.collect()
    assert [ref() for ref in children] == [None, None], "a finished unit still holds its children"
