"""Every accepted fan-out task settles once: recovery without keys, refused starts at scale, stops of waiting
units, late cost after a session reset, the outcome read racing a finishing unit, prompt-cache followers vs
call slots, and a failed launch (#171421 review round)."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

import agent.subagents.spawn as dt
from agent.subagents import background as bg
from tests.agent.subagents.test_delegate_waves import _Child, _entry, _install, _parent, _tasks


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


# ── recovery of a whole batch without task keys ──────────────────────────────────────────────────────────────
def test_owner_exit_settles_every_task_of_a_whole_batch():
    state = next(iter(sorted(bg._FAILED_TASK_STATES)))
    row = _row("deleg_r", {"is_batch": True, "goals": ["a", "b", "c"]}, {"error": "owner exited"}, state=state)
    assert [index for index, *_ in bg._finished_tasks(row)] == [0, 1, 2]
    split = _row("deleg_r-2", {"is_batch": True, "goals": ["a", "b", "c"], "task_indexes": [1, 2]},
                 {"error": "owner exited"}, state=state)
    assert [index for index, *_ in bg._finished_tasks(split)] == [1, 2]


# ── refused starts drain in a loop ───────────────────────────────────────────────────────────────────────────
def test_a_long_run_of_refused_lane_starts_drains_without_growing_the_stack():
    refused = []

    def refuse(waited, k):
        refused.append(k)
        raise RuntimeError("cannot schedule new futures after shutdown")

    assert bg._join_lane("slot-drain", 1, "u0", lambda waited: None)
    for k in range(1, 3001):
        assert not bg._join_lane("slot-drain", 1, f"u{k}", lambda waited, k=k: refuse(waited, k))
    bg._leave_lane("u0")
    assert refused == list(range(1, 3001))
    assert "slot-drain" not in bg._lanes and not [d for d in bg._lane_of if d.startswith("u")]


# ── stopping a unit that waits in its call's lane ────────────────────────────────────────────────────────────
def _queued_pair(monkeypatch):
    """Two detached units (independent completions) behind one slot: unit 1 runs task 0, unit 2 waits."""
    first_may_finish, launched = threading.Event(), []

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        launched.append(task_index)
        assert task_index != 0 or first_may_finish.wait(30)
        return _entry(task_index)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 2, "independent_completions": True},
             run)
    parent = _parent()
    handle = json.loads(dt.delegate_task(tasks=_tasks(2), background=True, parent_agent=parent))
    assert handle["status"] == "dispatched" and len(handle["units"]) == 2, handle
    return parent, handle, first_may_finish, launched


@pytest.mark.parametrize("how", ["stop_by_id", "session_end"])
def test_a_stopped_waiting_unit_settles_at_once_as_cancelled(monkeypatch, how):
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_one

    parent, handle, first_may_finish, launched = _queued_pair(monkeypatch)
    waiting = handle["units"][1]["delegation_id"]
    try:
        if how == "stop_by_id":
            stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-1", parent_agent=parent))
            assert "never start" in stop["note"], stop
        else:
            bg.interrupt_for_session(parent_session_id="waves-parent")
        done = _drain_one(timeout=5)  # unit 1 is still running: only the stopped unit can have settled
        assert done is not None and done["delegation_id"] == waiting, done
        (entry,) = done["results"]
        assert entry["status"] == "cancelled" and entry["not_started"] is True, entry
        assert "sa-1" not in _active_subagents
        assert {r["delegation_id"]: r["status"] for r in bg.list_async_delegations()}[waiting] != "running"
        assert waiting not in bg._lane_of
    finally:
        first_may_finish.set()
    assert _drain_one(timeout=30) is not None
    assert launched == [0]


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


# ── prompt-cache followers vs the call's slots ───────────────────────────────────────────────────────────────
def test_cache_followers_wait_for_their_leader_without_holding_its_slot(monkeypatch):
    """Two groups, two slots, a 1.5 s stagger, leaders reaching the slot gate late: followers must not take both
    slots and leave the leaders to wait out the stagger."""
    from agent.subagents.waves import WaveGate
    from tests.tools.test_async_delegation import _drain_one

    t0, started = time.monotonic(), {}

    def build(**kw):
        i = kw["task_index"]
        child = _Child(i)
        child._use_prompt_caching, child._credential_pool = True, None
        child.provider, child.base_url, child.api_mode, child.tools, child.api_key = "p", "u", "chat", None, None
        child.ephemeral_system_prompt = f"group {i % 2}"
        return child

    def run(task_index, **kw):
        started[task_index] = time.monotonic() - t0
        return _entry(task_index)

    acquire = WaveGate._acquire

    def late_leaders(self, unit, i, child, parent):
        if i in (0, 1):
            time.sleep(0.3)
        return acquire(self, unit, i, child, parent)

    monkeypatch.setattr(WaveGate, "_acquire", late_leaders)
    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 4, "independent_completions": True,
                           "prefix_stagger_seconds": 1.5}, run)
    monkeypatch.setattr(dt, "_build_child_agent", build)
    tasks = [{**t, "group": "ab"[i % 2]} for i, t in enumerate(_tasks(4))]
    handle = json.loads(dt.delegate_task(tasks=tasks, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    results = [_drain_one(timeout=30), _drain_one(timeout=30)]
    assert all(r is not None for r in results)
    assert sorted(started) == [0, 1, 2, 3]
    assert started[0] < 1.0 and started[1] < 1.0, started  # leaders never wait out the stagger cap


def test_a_stopped_queued_leader_still_opens_its_cohort(monkeypatch):
    from agent.subagents.prefix_gate import PrefixCacheGate

    leader, follower = SimpleNamespace(), SimpleNamespace(_interrupt_requested=False)
    gate = PrefixCacheGate([leader], 5.0)
    monkeypatch.setattr(gate, "leader_of", lambda child: leader if child is follower else None)
    # the leader's slot is refused: its waved start returns a not-started entry without running
    assert gate.run(leader, lambda: {"status": "cancelled", "not_started": True}) == {
        "status": "cancelled", "not_started": True}
    t = time.monotonic()
    assert gate.run(follower, lambda: "ran") == "ran"
    assert time.monotonic() - t < 1.0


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

    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 2}, lambda task_index, **kw: _entry(task_index))
    monkeypatch.setattr(dt, "_build_child_agent", build)

    def boom(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(batch_mod, "_unit_fields" if background else "_run_children_parallel", boom)
    parent = _parent()
    with pytest.raises(RuntimeError, match="can't start new thread"):
        dt.delegate_task(tasks=_tasks(2), background=background, parent_agent=parent)
    assert not [s for s in _active_subagents if s.startswith("sa-")]
    assert sorted(closed) == [0, 1]
