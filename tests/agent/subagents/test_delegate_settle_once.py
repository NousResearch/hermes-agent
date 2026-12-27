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
    """Two groups, two slots, a prompt-cache stagger, and both followers reaching the cache wait before their leaders
    ask for a slot: while the followers wait they hold no slot, each leader takes a free slot and starts while its
    follower is still waiting (never after the stagger lets the follower go), and a follower starts only after its
    leader. Ordering is forced with events, not wall-clock; the stagger only bounds a broken run."""
    from agent.subagents.prefix_gate import PrefixCacheGate
    from agent.subagents.waves import WaveGate
    from tests.tools.test_async_delegation import _drain_one

    leaders, followers = {0, 1}, {2, 3}
    lock, followers_parked = threading.Lock(), threading.Event()
    gates, index_of, waiting, started, log = [], {}, set(), [], []

    def owners():  # children holding one of the call's slots right now (read under each gate's own lock)
        held = set()
        for g in gates:
            with g._cond:
                held |= {i for unit in g._running.values() for i in unit} | set(g._held)
        return sorted(held)

    def build(**kw):
        i = kw["task_index"]
        child = _Child(i)
        child._use_prompt_caching, child._credential_pool = True, None
        child.provider, child.base_url, child.api_mode, child.tools, child.api_key = "p", "u", "chat", None, None
        child.ephemeral_system_prompt = f"group {i % 2}"
        index_of[id(child)] = i
        return child

    def run(task_index, **kw):
        with lock:
            started.append(task_index)
            log.append(("start", task_index, owners(), sorted(waiting)))
        return _entry(task_index)

    real_wait, real_acquire = PrefixCacheGate._wait, WaveGate._acquire

    def follower_waits(self, child, leader, parent):
        i = index_of[id(child)]
        with lock:
            waiting.add(i)
            log.append(("wait", i, owners(), sorted(waiting)))
            if followers <= waiting:
                followers_parked.set()
        try:
            return real_wait(self, child, leader, parent)
        finally:
            with lock:
                waiting.discard(i)

    def leaders_after_followers(self, unit, i, child, parent):
        with lock:
            if self not in gates:
                gates.append(self)
        if i in leaders:  # leaders reach the slot gate only once both followers are in their cache wait
            log.append(("leader-released", i, followers_parked.wait(30)))  # bound: hang protection only
        return real_acquire(self, unit, i, child, parent)

    monkeypatch.setattr(PrefixCacheGate, "_wait", follower_waits)
    monkeypatch.setattr(WaveGate, "_acquire", leaders_after_followers)
    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 4, "independent_completions": True,
                           "prefix_stagger_seconds": 10}, run)
    monkeypatch.setattr(dt, "_build_child_agent", build)
    tasks = [{**t, "group": "ab"[i % 2]} for i, t in enumerate(_tasks(4))]
    handle = json.loads(dt.delegate_task(tasks=tasks, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    results = [_drain_one(timeout=60), _drain_one(timeout=60)]
    assert all(r is not None for r in results)
    assert sorted(started) == [0, 1, 2, 3], log
    assert [e for e in log if e[0] == "leader-released"] and all(e[2] for e in log if e[0] == "leader-released"), log
    for kind, i, held, still_waiting in [e for e in log if e[0] in ("wait", "start")]:
        if kind == "wait":  # a follower waiting for its cache leader holds no slot
            assert not set(held) & followers, log
        elif i in leaders:  # a leader starts in a free slot while its own follower still waits for it
            assert not set(held) & followers and (i + 2) in still_waiting, log
    assert started.index(0) < started.index(2) and started.index(1) < started.index(3), log


def test_a_stopped_queued_leader_still_opens_its_cohort(monkeypatch):
    from agent.subagents.prefix_gate import PrefixCacheGate

    leader, follower = SimpleNamespace(), SimpleNamespace(_interrupt_requested=False)
    gate = PrefixCacheGate([leader], 5.0)
    monkeypatch.setattr(gate, "leader_of", lambda child: leader if child is follower else None)
    # the leader's slot is refused: its waved start returns a not-started entry without running
    assert gate.run(leader, lambda: {"status": "cancelled", "not_started": True}) == {
        "status": "cancelled", "not_started": True}
    # the refused leader opened its cohort, so the follower never waits on it (no clock: a wait would call done.wait)
    done = gate._done[id(leader)]
    assert done.is_set()

    def waited(*_a, **_k):
        raise AssertionError("the follower waited for a leader whose cohort is already open")

    monkeypatch.setattr(done, "wait", waited)
    assert gate.run(follower, lambda: "ran") == "ran"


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


# ── per-child cancellation of pending children (5034188611 decision) ─────────────────────────────────────────
def _pending_call(monkeypatch, config, tasks, build=None):
    """A background call whose task 0 blocks until released. The fake run keeps the real run's first step (a stop
    that landed first means it never starts). Returns (parent, handle, release_first, launched, closed, started)."""
    from agent.subagents.registry import _claim_queued_start

    release_first, launched, closed, started = threading.Event(), [], [], {}

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        if not _claim_queued_start(getattr(child, "_subagent_id", None), child):
            return dt._stopped_before_start(task_index, child, parent_agent)
        launched.append(task_index)
        started[task_index] = time.monotonic()
        assert task_index != 0 or release_first.wait(30)
        return _entry(task_index)

    def built(**kw):
        child = (build or (lambda **k: _Child(k["task_index"])))(**kw)
        child.close = lambda: closed.append(kw["task_index"])
        return child

    _install(monkeypatch, config, run)
    monkeypatch.setattr(dt, "_build_child_agent", built)
    parent = _parent()
    handle = json.loads(dt.delegate_task(tasks=tasks, background=True, parent_agent=parent))
    assert handle["status"] == "dispatched", handle
    return parent, handle, release_first, launched, closed, started


def _recorded(delegation_id):
    with bg._records_lock:
        return dict((bg._records.get(delegation_id) or {}).get("_finished_children") or {})


@pytest.mark.parametrize("how", ["stop_by_id", "unit_stop"])
def test_a_stopped_child_queued_behind_a_running_sibling_settles_at_once(monkeypatch, how):
    """One unit, one worker: tasks 1 and 2 wait in the unit's executor queue behind task 0. A stop settles them
    now (cancelled, never started, released once, recorded on the unit's row), not when task 0's worker frees."""
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_one

    parent, handle, release_first, launched, closed, _ = _pending_call(
        monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3}, _tasks(3))
    did = handle["delegation_id"]
    stopped = [1] if how == "stop_by_id" else [1, 2]
    try:
        wait_until(lambda: launched == [0])
        if how == "stop_by_id":
            dt.delegate_task(action="stop", subagent_id="sa-1", parent_agent=parent)
        else:  # the unit's own stop (session end) signals every child; task 0 keeps running here
            bg.interrupt_for_session(parent_session_id="waves-parent")
        wait_until(lambda: all(f"sa-{i}" not in _active_subagents for i in stopped), what="still queued")
        wait_until(lambda: {i: e["status"] for i, e in _recorded(did).items()} == {i: "cancelled" for i in stopped})
        assert launched == [0] and sorted(closed) == stopped
    finally:
        release_first.set()
    done = _drain_one(timeout=30)
    assert done is not None and done["delegation_id"] == did, done
    by_index = {e["task_index"]: e for e in done["results"]}
    assert sorted(by_index) == [0, 1, 2]
    for i in stopped:
        assert by_index[i]["status"] == "cancelled" and by_index[i]["not_started"] is True, by_index[i]
    assert launched == [i for i in (0, 1, 2) if i not in stopped]
    assert sorted(closed) == stopped  # the never-started teardown ran exactly once per stopped child


def _waiting_split(monkeypatch, deaf=False):
    """Two units behind one slot: unit 1 runs task 0 (group a), unit 2 (group b: tasks 1, 2) waits in the lane."""
    def build(**kw):  # deaf: a child whose interrupt hook ignores the stop (only the stop flag is set)
        child = _Child(kw["task_index"])
        if deaf:
            child.interrupt = lambda message=None: None
        return child

    tasks = [{**t, "group": g} for t, g in zip(_tasks(3), "abb")]
    parent, handle, release_first, launched, closed, _started = _pending_call(
        monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3, "independent_completions": True}, tasks,
        build)
    assert len(handle["units"]) == 2, handle
    return parent, handle["units"][1]["delegation_id"], release_first, launched, closed


@pytest.mark.parametrize("then", ["unit_starts", "unit_starts_deaf", "rest_stopped"])
def test_a_partly_stopped_waiting_unit_releases_that_child_now(monkeypatch, then):
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_for

    parent, waiting, release_first, launched, closed = _waiting_split(monkeypatch, deaf=then.endswith("deaf"))
    then = then.removesuffix("_deaf")
    try:
        wait_until(lambda: launched == [0])
        stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-1", parent_agent=parent))
        assert "never start" in stop["note"], stop
        # Released now while its unit still waits; recorded on the unit's row; the sibling stays queued.
        assert "sa-1" not in _active_subagents and "sa-2" in _active_subagents
        assert closed == [1] and waiting in bg._lane_of
        assert {i: e["status"] for i, e in _recorded(waiting).items()} == {1: "cancelled"}
        if then == "rest_stopped":  # the last child stopped: the whole unit settles now, child 1 not released again
            dt.delegate_task(action="stop", subagent_id="sa-2", parent_agent=parent)
            done = _drain_for(waiting, timeout=5)
            assert done is not None and waiting not in bg._lane_of
    finally:
        release_first.set()
    if then == "unit_starts":
        done = _drain_for(waiting, timeout=30)
        assert done is not None
    by_index = {e["task_index"]: e for e in done["results"]}
    assert by_index[1]["status"] == "cancelled" and by_index[1]["not_started"] is True
    if then == "unit_starts":
        assert by_index[2]["status"] == "completed"
        wait_until(lambda: sorted(launched) == [0, 2])
        assert closed == [1]
    else:
        assert by_index[2]["status"] == "cancelled" and sorted(closed) == [1, 2]


def test_a_restart_after_a_partial_withdrawal_reports_that_child_cancelled(monkeypatch):
    """Boot recovery of a unit that died waiting replays the withdrawn child from its recorded row (cancelled, once),
    and only the child that never got a result is unknown."""
    from tests.tools.test_async_delegation import _drain_for

    parent, waiting, release_first, launched, closed = _waiting_split(monkeypatch)
    try:
        wait_until(lambda: launched == [0])
        dt.delegate_task(action="stop", subagent_id="sa-1", parent_agent=parent)
        assert closed == [1]
        monkeypatch.setattr(bg, "_owner_liveness", lambda: lambda *_: False)  # the owner process is gone
        assert bg.recover_abandoned_delegations() >= 1
        row = bg.get_durable_delegation(waiting)
        results = {r["task_index"]: r["status"] for r in (row.get("result") or {}).get("results") or ()}
        assert results == {1: "cancelled", 2: "unknown"}, row
    finally:
        dt.delegate_task(action="stop", subagent_id="sa-2", parent_agent=parent)
        release_first.set()
    assert _drain_for(waiting, timeout=10) is not None  # (the live process settles it too; leave no event behind)
    assert closed.count(1) == 1


def test_a_stopped_queued_cache_leader_does_not_hold_its_followers(monkeypatch):
    """End to end: the cohort leader (task 1) is stopped while queued behind task 0. Its follower (task 2) starts as
    soon as a worker frees, not after the 5 s stagger cap."""
    from tests.tools.test_async_delegation import _drain_for

    def build(**kw):
        i = kw["task_index"]
        child = _Child(i)
        child._use_prompt_caching, child._credential_pool = i != 0, None
        child.provider, child.base_url, child.api_mode, child.tools, child.api_key = "p", "u", "chat", None, None
        child.ephemeral_system_prompt = "cohort"
        return child

    parent, handle, release_first, launched, closed, started = _pending_call(
        monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3, "prefix_stagger_seconds": 5.0},
        _tasks(3), build)
    try:
        wait_until(lambda: launched == [0])
        dt.delegate_task(action="stop", subagent_id="sa-1", parent_agent=parent)
        wait_until(lambda: closed == [1])
    finally:
        released = time.monotonic()
        release_first.set()
    done = _drain_for(handle["delegation_id"], timeout=30)
    assert done is not None
    assert {e["task_index"]: e["status"] for e in done["results"]} == {0: "completed", 1: "cancelled", 2: "completed"}
    assert started[2] - released < 2.0, started[2] - released


def test_a_finished_unit_stays_listed_but_no_longer_holds_its_call(monkeypatch):
    """Up to 50 finished units stay listed for status queries; none of them may keep its call alive. Once a unit is
    terminal its row still reports the outcome, and its children (which reach the parent, credentials and the
    call's slot gate) can be collected; while it is still finalizing, a stop by id still finds them."""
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
    _, handle, release_first, *_ = _pending_call(
        monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 2}, _tasks(2), build)
    release_first.set()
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
