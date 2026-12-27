"""Large fan-outs run in a rolling window (delegation.max_tasks_per_call), stop launching at a spend ceiling
(delegation.max_cost_usd_per_call), and a ``fail_fast`` call cancels only the failed task's own delivery group."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import MagicMock

import pytest

import agent.subagents.spawn as dt

_CREDS = {"model": "m", "provider": None, "base_url": None, "api_key": None, "api_mode": None, "command": None,
          "args": None}


class _Child:
    """A built child with the legacy ``interrupt`` ABI, so a stop request is observable."""

    def __init__(self, task_index):
        self._delegate_role = "leaf"
        self._subagent_id = f"sa-{task_index}"
        self._interrupt_requested = False
        self.stopped = threading.Event()
        self.model = "m"

    def interrupt(self, message=None):
        self._interrupt_requested = True
        self.stopped.set()

    def get_activity_summary(self):
        return {"api_call_count": 0, "current_tool": None, "last_activity_ts": 0}


def _parent():
    parent = MagicMock()
    parent._delegate_depth = 0
    parent.session_id = "waves-parent"
    parent._interrupt_requested = False
    parent._active_children = []
    parent._active_children_lock = threading.Lock()
    return parent


def _install(monkeypatch, config, run):
    monkeypatch.setattr("agent.subagents.config._load_config", lambda: dict(config))
    monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: _Child(kw["task_index"]))
    monkeypatch.setattr(dt, "_run_single_child", run)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: _CREDS)


def _entry(i, status="completed", cost=0.0, **extra):
    return {"task_index": i, "status": status, "summary": f"item {i}", "api_calls": 1, "duration_seconds": 0.1,
            "_child_role": "leaf", "_child_cost_usd": cost, **extra}


def _tasks(n, **extra):
    return [{"goal": f"Process manifest item number {i}", "key": f"item-{i}", **extra} for i in range(n)]


def test_nine_items_run_two_at_a_time_and_return_in_input_order(monkeypatch):
    """Nine items at concurrency two, the later of each running pair finishing first: never a third child at
    once, every item runs, and the outcomes come back in input order carrying their keys."""
    cond = threading.Condition()
    running, released, finished, peak = set(), set(), [], [0]
    release = [threading.Event() for _ in range(9)]

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        with cond:
            running.add(task_index)
            peak[0] = max(peak[0], len(running))
            cond.notify_all()
        assert release[task_index].wait(30)
        with cond:
            running.discard(task_index)
            finished.append(task_index)
            cond.notify_all()
        return _entry(task_index)

    def controller():
        for _ in range(9):
            with cond:
                assert cond.wait_for(lambda: len(running - released) >= min(2, 9 - len(released)), timeout=30)
                pick = max(running - released)
                released.add(pick)
            release[pick].set()

    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 9}, run)
    ctl = threading.Thread(target=controller, daemon=True)
    ctl.start()
    result = json.loads(dt.delegate_task(tasks=_tasks(9), parent_agent=_parent()))
    ctl.join(5)

    assert "error" not in result, result
    assert peak[0] == 2
    assert finished != sorted(finished)  # the window really finished out of order
    assert [r["task_index"] for r in result["results"]] == list(range(9))
    assert [r["key"] for r in result["results"]] == [f"item-{i}" for i in range(9)]
    assert {r["status"] for r in result["results"]} == {"completed"}


def test_manifest_refuses_duplicate_keys_and_lists_past_the_ceiling(monkeypatch):
    calls = []
    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 4},
             lambda task_index, **kw: calls.append(task_index) or _entry(task_index))
    tasks = _tasks(3)
    tasks[2]["key"] = "item-0"
    dup = json.loads(dt.delegate_task(tasks=tasks, parent_agent=_parent()))
    assert "'item-0'" in dup["error"] and "tasks 0 and 2" in dup["error"]
    over = json.loads(dt.delegate_task(tasks=_tasks(5), parent_agent=_parent()))
    assert "max_tasks_per_call is 4" in over["error"]
    assert calls == []  # nothing was launched for either refused call


# Two delegation sections per pair, each with its documented outcome for a three-task call (admission, peak width,
# children started): "ab" differs in admission and width, "cd" in width and the queue's spend ceiling (each child
# costs $1, so a $0.50 ceiling lets only the first wave start).
_EDIT_PAIRS = {
    "ab": ({"max_concurrent_children": 1, "max_tasks_per_call": 0}, ("refused", 0, 0),
           {"max_concurrent_children": 3, "max_tasks_per_call": 0}, ("accepted", 3, 3)),
    "cd": ({"max_concurrent_children": 1, "max_tasks_per_call": 3}, ("accepted", 1, 3),
           {"max_concurrent_children": 2, "max_tasks_per_call": 3, "max_cost_usd_per_call": 0.5}, ("accepted", 2, 2)),
}


@pytest.mark.parametrize("edit_after", range(1, 8))
@pytest.mark.parametrize("reverse", [False, True], ids=["first-to-second", "second-to-first"])
@pytest.mark.parametrize("pair", sorted(_EDIT_PAIRS))
def test_a_config_edit_mid_call_gives_one_snapshots_admission_and_width(monkeypatch, pair, reverse, edit_after):
    """The delegation section changes between two reads of one call (after read ``edit_after``, either direction).
    The call must get the documented outcome of ONE of the two sections -- not the mix the old split reads
    produced (e.g. admitted by one section's cap, paced by the other's width, stopped by the other's ceiling)."""
    first, first_outcome, second, second_outcome = _EDIT_PAIRS[pair]
    if reverse:
        first, first_outcome, second, second_outcome = second, second_outcome, first, first_outcome
    reads, running, peak, started, lock, all_in = [0], [0], [0], [], threading.Lock(), threading.Event()

    def section():
        reads[0] += 1
        return dict(first if reads[0] <= edit_after else second)

    def run(task_index, **kw):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            started.append(task_index)
            if running[0] == 3:
                all_in.set()
        all_in.wait(0.5)  # bounded gate: every child the width admits is inside before any finishes
        with lock:
            running[0] -= 1
        return _entry(task_index, cost=1.0)

    _install(monkeypatch, {}, run)
    monkeypatch.setattr("agent.subagents.config._load_config", section)
    result = json.loads(dt.delegate_task(tasks=_tasks(3), parent_agent=_parent()))
    outcome = ("refused", 0, 0) if "results" not in result else ("accepted", peak[0], len(started))
    assert outcome in {first_outcome, second_outcome}, (outcome, reads[0], result)


@pytest.mark.parametrize("startup", [False, True], ids=["paid-timeout", "startup-exception"])
def test_failure_is_settled_before_next_admission(monkeypatch, startup):
    launched = []

    def run(task_index, child, **kw):
        launched.append(task_index)
        if startup:
            raise RuntimeError("could not start")
        child.session_estimated_cost_usd = 2.0
        return dt._fabricated_entry(task_index, "timeout", "time limit", child)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3, "max_cost_usd_per_call": 1}, run)
    result = json.loads(dt.delegate_task(tasks=_tasks(3), parent_agent=_parent(), fail_fast=startup))
    assert launched == [0]
    first, *rest = result["results"]
    assert all(entry["not_started"] for entry in rest)
    if startup:
        assert first["status"] == "error" and result["fail_fast"]["trigger_task_index"] == 0
    else:
        assert first["cost_usd"] == 2.0


def test_spend_ceiling_stops_launching_queued_items_with_a_receipt_each(monkeypatch):
    launched = []

    def run(task_index, **kw):
        launched.append(task_index)
        return _entry(task_index, cost=0.3)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 5, "max_cost_usd_per_call": 0.5}, run)
    result = json.loads(dt.delegate_task(tasks=_tasks(5), parent_agent=_parent()))

    assert launched == [0, 1]
    by_index = {r["task_index"]: r for r in result["results"]}
    assert [by_index[i]["status"] for i in range(5)] == ["completed", "completed", "cancelled", "cancelled", "cancelled"]
    for i in (2, 3, 4):
        assert by_index[i]["not_started"] is True and by_index[i]["key"] == f"item-{i}"
        assert "max_cost_usd_per_call" in by_index[i]["error"]


def test_spend_ceiling_counts_cents_exactly(monkeypatch):
    """Ten $0.10 children reach a $1 ceiling: binary float drift (0.1 * 10 < 1.0) must not launch an eleventh."""
    launched = []

    def run(task_index, **kw):
        launched.append(task_index)
        return _entry(task_index, cost=0.1)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 12, "max_cost_usd_per_call": 1}, run)
    result = json.loads(dt.delegate_task(tasks=_tasks(12), parent_agent=_parent()))
    assert launched == list(range(10))
    assert [r["task_index"] for r in result["results"] if r.get("not_started")] == [10, 11]



def test_never_started_children_send_their_card_a_terminal_event(monkeypatch):
    """A child the spend ceiling refuses was announced to the card (spawn_requested) but never runs, so its own relay
    must still end its row, and before it leaves the parent's children."""
    events, parent = [], _parent()

    def build(**kw):
        child = _Child(kw["task_index"])
        parent._active_children.append(child)  # what the real build does (_attach_child)
        child.tool_progress_callback = lambda event, *a, **payload: events.append(
            (kw["task_index"], event, payload.get("status"), payload.get("summary"),
             any(c is child for c in parent._active_children)))
        return child

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 4, "max_cost_usd_per_call": 0.5},
             lambda task_index, **kw: _entry(task_index, cost=0.3))
    monkeypatch.setattr(dt, "_build_child_agent", build)
    dt.delegate_task(tasks=_tasks(4), parent_agent=parent)

    ends = sorted(e for e in events if e[1] == "subagent.complete")
    assert [(i, status) for i, _, status, _, _ in ends] == [(2, "interrupted"), (3, "interrupted")]
    assert all("max_cost_usd_per_call" in summary and attached for *_, summary, attached in ends)


def test_fail_fast_preserves_finished_work_stops_the_writers_and_names_the_trigger(monkeypatch):
    """Concurrency 3: item 0 completes (item 3 takes its slot), item 2 and 3 are mid-write, item 1 fails, item 4
    is queued. 0 is kept, 2 and 3 are asked to stop, 4 never starts, and the result names item 1."""
    item0_done, writing = threading.Event(), {2: threading.Event(), 3: threading.Event()}
    launched = []

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        launched.append(task_index)
        if task_index == 0:
            item0_done.set()
            return _entry(0)
        if task_index == 1:
            assert item0_done.wait(30) and writing[2].wait(30) and writing[3].wait(30)
            return _entry(1, status="failed", error="tests failed")
        writing[task_index].set()
        assert child.stopped.wait(30), f"item {task_index} was never asked to stop"
        return _entry(task_index, status="interrupted", error="stopped")

    _install(monkeypatch, {"max_concurrent_children": 3, "max_tasks_per_call": 5}, run)
    result = json.loads(dt.delegate_task(tasks=_tasks(5), fail_fast=True, parent_agent=_parent()))

    by_index = {r["task_index"]: r for r in result["results"]}
    assert by_index[0]["status"] == "completed" and "cancel_requested_by" not in by_index[0]
    assert by_index[1]["status"] == "failed"
    assert by_index[2]["cancel_requested_by"] == 1 and by_index[3]["cancel_requested_by"] == 1
    assert by_index[4]["status"] == "cancelled" and by_index[4]["not_started"] is True
    assert 4 not in launched
    assert result["fail_fast"]["trigger_task_index"] == 1 and result["fail_fast"]["trigger_key"] == "item-1"


def test_stale_monitor_only_charges_time_to_the_group_holding_the_slot(monkeypatch):
    from agent.subagents import background as bg
    from agent.subagents.batch import _unit_fields

    records = {}
    monkeypatch.setattr(bg, "_records", records)
    tasks = _tasks(2)
    children = [_Child(i) for i in range(2)]
    from agent.subagents.waves import WaveGate
    from types import SimpleNamespace

    gate = WaveGate(tasks, children, 1, None, False)
    for i, child in enumerate(children):
        unit = SimpleNamespace(children=[(i, tasks[i], child)], task_list=tasks, waves=gate, unit_key=(i,),
                               context=None, top_role="leaf", creds={"model": "m"}, live_writers=[])
        dispatch = _unit_fields(unit, str(i))
        records[i] = dict(status="running", delegation_id=str(i), _started=True,
                          progress_fn=dispatch["progress_fn"], _progress_ts=1)
    assert gate._acquire((0,), 0, children[0], None) is None
    bg._sweep_stale_locked(1)
    later = bg._STALE_IDLE_SECONDS + 2
    stalled, _, _ = bg._sweep_stale_locked(later)
    assert [row[0] for row in stalled] == ["0"]
    gate._finish((0,), 0, _entry(0))
    assert gate._acquire((1,), 1, children[1], None) is None
    assert not bg._sweep_stale_locked(later * 2)[0]
    assert [row[0] for row in bg._sweep_stale_locked(later * 3)[0]] == ["1"]


def test_forced_stall_cancels_queued_units_without_reusing_the_wedged_slot(monkeypatch):
    """Concurrency 1, one unit per task: task 0 wedges and ignores its stop. The real stale monitor (accelerated)
    force-finalizes its unit; the wedged worker still owns the call's only slot, so the queued tasks are cancelled
    as never started instead of waiting forever (or starting beside the live worker)."""
    from agent.subagents import background as bg
    from tests.tools.test_async_delegation import _drain_one

    release, launched = threading.Event(), []

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        launched.append(task_index)
        if task_index == 0:
            release.wait(30)  # wedged: deaf to the stall monitor's stop
        return _entry(task_index)

    monkeypatch.setattr(bg, "_STALE_CHECK_INTERVAL", 0.05)
    monkeypatch.setattr(bg, "_STALE_IDLE_SECONDS", 0.3)
    monkeypatch.setattr(bg, "_STALL_GRACE_SECONDS", 0.2)
    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3, "independent_completions": True},
             run)
    try:
        handle = json.loads(dt.delegate_task(tasks=_tasks(3), background=True, parent_agent=_parent()))
        assert handle["status"] == "dispatched" and len(handle["units"]) == 3, handle
        events = [_drain_one(timeout=10) for _ in range(3)]
        assert all(events), f"a queued unit never settled: {events}"
        task_of = {u["delegation_id"]: u["task_indexes"][0] for u in handle["units"]}
        by_task = {task_of[e["delegation_id"]]: e for e in events}
        assert by_task[0]["status"] == "stalled"
        for i in (1, 2):
            entry = by_task[i]["results"][0]
            assert entry["status"] == "cancelled" and entry["not_started"] is True, entry
        assert launched == [0], "a queued task started while the wedged worker still held the only slot"
    finally:
        release.set()
        bg._monitor_stop.set()


def test_forced_stall_of_one_unit_releases_its_queued_children_at_once_with_every_key(monkeypatch):
    """#171421: ONE 3-task unit, one slot, task 0 wedged. The unit's executor has one thread, so tasks 1 and 2 never
    reach the slot gate. The forced stall still unregisters and closes them right away (not when the wedged worker
    exits), and the stalled completion lists all three tasks by key."""
    from agent.subagents import background as bg
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_one

    from agent.daemon_pool import DaemonThreadPoolExecutor
    from tests.waiting import wait_until

    pool = DaemonThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(bg, "_get_executor", lambda max_workers: pool)
    release, launched, closed = threading.Event(), [], []

    def build(**kw):
        child = _Child(kw["task_index"])
        child.close = lambda: closed.append(kw["task_index"])
        return child

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        launched.append(task_index)
        release.wait(30)  # wedged: deaf to the stall monitor's stop
        return _entry(task_index)

    monkeypatch.setattr(bg, "_STALE_CHECK_INTERVAL", 0.05)
    monkeypatch.setattr(bg, "_STALE_IDLE_SECONDS", 0.3)
    monkeypatch.setattr(bg, "_STALL_GRACE_SECONDS", 0.2)
    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3}, run)
    monkeypatch.setattr(dt, "_build_child_agent", build)
    try:
        handle = json.loads(dt.delegate_task(tasks=_tasks(3), background=True, parent_agent=_parent()))
        assert handle["status"] == "dispatched", handle
        done = _drain_one(timeout=10)
        assert done and done["status"] == "stalled", done
        assert [(r["task_index"], r.get("key")) for r in done["results"]] == [(i, f"item-{i}") for i in range(3)]
        wait_until(lambda: sorted(closed) == [1, 2], timeout=5, what="queued children to close")
        assert sorted(closed) == [1, 2], "queued children stayed open behind the wedged worker"
        assert "sa-1" not in _active_subagents and "sa-2" not in _active_subagents
        assert launched == [0]
    finally:
        release.set()
        bg._monitor_stop.set()
        pool.shutdown(wait=True)  # observe the worker unwind before checking for double cleanup
    assert sorted(closed) == [1, 2] and launched == [0]


def test_abandoned_worker_spend_counts_once_when_a_waiter_reaps_it_before_its_finish():
    """#171421: the stall abandons task 0's unit, its worker exits having spent $0.75, a waiter reaps the hold, and
    only then does the worker's own finish report the same $0.75. Spent is $0.75, under the $1 ceiling."""
    from agent.subagents.waves import WaveGate

    children = [_Child(i) for i in range(2)]
    gate = WaveGate(_tasks(2), children, 1, 1.0, False)
    assert gate._acquire((0,), 0, children[0], None) is None
    exited = threading.Event()
    children[0]._delegate_worker_exit = exited
    gate.abandon((0,))
    children[0].session_estimated_cost_usd = 0.75
    exited.set()
    with gate._cond:
        gate._reap_held()  # a waiter's turn lands before the worker's own _finish
    gate._finish((0,), 0, _entry(0, cost=0.75), children[0])
    assert gate._spent == 0.75
    assert gate._acquire((1,), 1, children[1], None) is None


def test_fail_fast_leaves_other_delivery_groups_running(monkeypatch):
    from tests.tools.test_async_delegation import _drain_one

    gates = {i: threading.Event() for i in range(4)}

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        if task_index == 0:
            return _entry(0, status="failed", error="build broke")
        assert gates[task_index].wait(30)
        return _entry(task_index)

    # Concurrency 1: item 1 (build) and both docs items are queued when item 0 fails.
    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 4, "independent_completions": True},
             run)
    tasks = _tasks(4)
    for t in tasks[:2]:
        t["group"] = "build"
    for t in tasks[2:]:
        t["group"] = "docs"
    handle = json.loads(dt.delegate_task(tasks=tasks, fail_fast=True, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle

    build = _drain_one(timeout=30)
    assert build["group"] == "build"
    statuses = {r["task_index"]: r["status"] for r in build["results"]}
    assert statuses == {0: "failed", 1: "cancelled"}
    gates[2].set()
    gates[3].set()
    docs = _drain_one(timeout=30)
    assert docs["group"] == "docs" and {r["status"] for r in docs["results"]} == {"completed"}


def test_background_fail_fast_keeps_keys_trigger_and_stop_cause_through_to_the_parent_notice(monkeypatch):
    """A detached fail-fast group: every durably recorded child and the refused task carry their manifest key, and
    the completion event the parent reads names the trigger, each item's key and who asked a writer to stop."""
    from dataclasses import replace

    import agent.subagents.batch as batch_mod
    from agent.completion_notices.rendering import _format_async_delegation
    from tests.tools.test_async_delegation import _drain_one

    item1_running = threading.Event()

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        if task_index == 0:
            assert item1_running.wait(30)
            return _entry(0, status="failed", error="build broke")
        item1_running.set()
        assert child.stopped.wait(30), "item 1 was never asked to stop"
        return _entry(1, status="interrupted", error="stopped")

    recorded = []
    real_record = batch_mod.record_unit_child
    monkeypatch.setattr(batch_mod, "record_unit_child", lambda uid, entry: recorded.append(dict(entry)) or real_record(uid, entry))
    monkeypatch.setattr("agent.subagents.spawn.refuse_waiting_duplicates", lambda tasks, routes, parent: [
        replace(r, error="no route for this task") if i == 3 else r for i, r in enumerate(routes)])
    # The refused task sits in its own group: a same-group refusal would cancel the build group before it starts.
    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 4, "independent_completions": True},
             run)
    tasks = _tasks(4, group="build")
    tasks[3]["group"] = "docs"
    handle = json.loads(dt.delegate_task(tasks=tasks, fail_fast=True, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    assert [r["key"] for r in handle["refused"]] == ["item-3"]

    evt = _drain_one(timeout=30)
    assert evt["fail_fast"]["trigger_task_index"] == 0 and evt["fail_fast"]["trigger_key"] == "item-0"
    assert {r["task_index"]: r.get("key") for r in recorded} == {0: "item-0", 1: "item-1", 2: "item-2"}
    text = _format_async_delegation(evt)
    for i in range(3):
        assert f"key=item-{i}" in text
    assert "task 1 (key=item-0) failed" in text  # the unit names its trigger
    assert "asked to stop because task 1 failed" in text  # item 1's stop came from the trigger, not the user
    assert "Not started: task 1 in this group failed" in text


def test_interleaved_groups_list_each_message_in_order_without_promising_a_start_order(monkeypatch):
    """Interleaved groups at concurrency two, each running pair's later task finishing first: every group's result
    message lists its own tasks in list order, and the handle and schema promise result order, not start order."""
    from agent.completion_notices.rendering import _format_async_delegation
    from tests.tools.test_async_delegation import _drain_one
    from tools.delegate_task_tool import _QUEUED_TASKS_DESCRIPTION

    cond = threading.Condition()
    started, released, finished = [], set(), []
    release = [threading.Event() for _ in range(6)]

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        with cond:
            started.append(task_index)
            cond.notify_all()
        assert release[task_index].wait(30)
        with cond:
            finished.append(task_index)
        return _entry(task_index)

    def controller():
        for _ in range(6):
            with cond:
                assert cond.wait_for(lambda: len(set(started) - released) >= min(2, 6 - len(released)), timeout=30)
                pick = max(set(started) - released)
                released.add(pick)
            release[pick].set()

    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 6, "independent_completions": True},
             run)
    tasks = _tasks(6)
    for i, t in enumerate(tasks):
        t["group"] = "even" if i % 2 == 0 else "odd"
    ctl = threading.Thread(target=controller, daemon=True)
    ctl.start()
    handle = json.loads(dt.delegate_task(tasks=tasks, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    events = {e["group"]: e for e in (_drain_one(timeout=30), _drain_one(timeout=30))}
    ctl.join(5)

    # Which task a freed slot goes to depends on thread arrival (see waves.py), so no start order is asserted, and
    # neither the handle nor the schema may promise one.
    assert sorted(started) == list(range(6)) and finished != sorted(finished), (started, finished)
    for text in (handle["queue_note"], _QUEUED_TASKS_DESCRIPTION):
        assert "start in" not in text and "not guaranteed" in text
    for group, want in (("even", [0, 2, 4]), ("odd", [1, 3, 5])):
        assert [r["task_index"] for r in events[group]["results"]] == want
        assert [r["key"] for r in events[group]["results"]] == [f"item-{i}" for i in want]
        rendered = _format_async_delegation(events[group])
        positions = [rendered.index(f"key=item-{i}") for i in want]
        assert positions == sorted(positions), rendered


def test_queued_child_is_stoppable_by_id_from_the_dispatch_handle(monkeypatch):
    """Concurrency 1, detached: the handle's ids for the two queued children are live in list and stop; the stopped
    one never starts, says so in the unit's result, and leaves the registry."""
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_one

    first_may_finish, launched = threading.Event(), []

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        launched.append(task_index)
        assert task_index != 0 or first_may_finish.wait(30)
        return _entry(task_index)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3}, run)
    parent = _parent()
    handle = json.loads(dt.delegate_task(tasks=_tasks(3), background=True, parent_agent=parent))
    assert handle["status"] == "dispatched" and handle["subagent_ids"] == ["sa-0", "sa-1", "sa-2"], handle

    listed = {e["subagent_id"]: e["status"] for e in json.loads(dt.delegate_task(action="list", parent_agent=parent))["subagents"]}
    assert listed["sa-1"] == listed["sa-2"] == "queued"
    stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-2", parent_agent=parent))
    assert stop["status"] == "interrupt_requested" and "never start" in stop["note"], stop
    first_may_finish.set()

    done = _drain_one(timeout=30)
    by_index = {r["task_index"]: r for r in done["results"]}
    assert by_index[2]["status"] == "cancelled" and by_index[2]["not_started"] is True
    assert by_index[1]["status"] == "completed" and launched == [0, 1]
    assert "sa-2" not in _active_subagents


def test_units_the_scheduler_refuses_after_waiting_release_their_children_with_keyed_errors(monkeypatch):
    """Detached units queued in their call's lane: the pool shuts down before the lane hands them a worker. Each
    such unit still completes with one keyed, not-started error per task, and its children end their card row,
    leave the registry and close instead of staying registered as queued."""
    from agent.daemon_pool import DaemonThreadPoolExecutor
    from agent.subagents import background as bg
    from agent.subagents.registry import _active_subagents
    from tests.tools.test_async_delegation import _drain_one

    pool, first_running, first_may_finish = DaemonThreadPoolExecutor(max_workers=4), threading.Event(), threading.Event()
    monkeypatch.setattr(bg, "_get_executor", lambda max_workers: pool)
    events, closed, parent = [], [], _parent()

    def build(**kw):
        child = _Child(kw["task_index"])
        child.close = lambda: closed.append(kw["task_index"])
        child.tool_progress_callback = lambda event, *a, **payload: events.append((kw["task_index"], event))
        return child

    def run(task_index, **kw):
        first_running.set()
        assert first_may_finish.wait(30)
        return _entry(task_index)

    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3, "independent_completions": True},
             run)
    monkeypatch.setattr(dt, "_build_child_agent", build)
    handle = json.loads(dt.delegate_task(tasks=_tasks(3), background=True, parent_agent=parent))
    assert handle["status"] == "dispatched" and len(handle["units"]) == 3, handle
    assert first_running.wait(30)
    pool.shutdown(wait=False)  # the units still waiting in the lane can no longer get a worker
    first_may_finish.set()

    task_of = {u["delegation_id"]: u["task_indexes"][0] for u in handle["units"]}
    units = {task_of[evt["delegation_id"]]: evt for evt in (_drain_one(30), _drain_one(30), _drain_one(30))}
    assert units[0]["results"][0]["status"] == "completed"
    for i in (1, 2):
        (entry,) = units[i]["results"]
        assert entry["status"] == "error" and entry["not_started"] is True and entry["key"] == f"item-{i}"
        assert "Failed to schedule" in entry["error"]
        assert f"sa-{i}" not in _active_subagents and (i, "subagent.complete") in events
    assert sorted(closed) == [1, 2]
    assert bg._lanes == {}


def test_stop_landing_before_the_run_prevents_its_start_and_drops_the_registration():
    """No slot gate in the way (a call within its window): a stop by id on the queued registration still wins over
    the later run, which never begins a turn, closes the child and forgets it."""
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _active_subagents

    class _Built(_Child):
        closed = False

        def run_conversation(self, **kw):
            raise AssertionError("a stopped queued child must never start a turn")

        def close(self):
            self.closed = True

    parent, child = _parent(), _Built(7)
    _register_child(child, parent, "queued goal", owner_session_id=None, owner_transport=None,
                    owner_session_record=None, status="queued")
    stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-7", parent_agent=parent))
    assert stop["status"] == "interrupt_requested", stop

    entry = dt._run_single_child(7, "queued goal", child=child, parent_agent=parent)
    assert entry["status"] == "cancelled" and entry["not_started"] is True
    assert child.closed and "sa-7" not in _active_subagents


def test_stop_landing_while_the_run_acquires_its_credential_promises_nothing_and_the_child_never_runs():
    """#171421: a run that already claimed its start but is parked in its credential lease is no longer reported as
    "will never start"; the stop is still honoured before the first turn: no ``subagent.start``, no turn, the
    lease is handed back and the registration is dropped."""
    from agent.subagents.child_run import _register_child
    from agent.subagents.registry import _active_subagents

    in_lease, may_lease, events, released = threading.Event(), threading.Event(), [], []

    class _Pool:
        def acquire_lease(self, cred_id=None):
            in_lease.set()
            assert may_lease.wait(30)
            return "cred-1"

        def entries(self):
            return [type("E", (), {"id": "cred-1", "last_status": "ok", "base_url": None})()]

        def release_lease(self, cred_id):
            released.append(cred_id)

    class _Built(_Child):
        closed = False
        base_url = None
        _credential_pool = _Pool()

        def tool_progress_callback(self, event, *a, **kw):
            events.append(event)

        def run_conversation(self, **kw):
            raise AssertionError("a child stopped before its first turn must never run one")

        def close(self):
            self.closed = True

    parent, child = _parent(), _Built(8)
    _register_child(child, parent, "queued goal", owner_session_id=None, owner_transport=None,
                    owner_session_record=None, status="queued")
    out: dict = {}
    runner = threading.Thread(target=lambda: out.setdefault(
        "entry", dt._run_single_child(8, "queued goal", child=child, parent_agent=parent)), daemon=True)
    runner.start()
    assert in_lease.wait(30)

    stop = json.loads(dt.delegate_task(action="stop", subagent_id="sa-8", parent_agent=parent))
    assert stop["status"] == "interrupt_requested" and "never start" not in stop["note"], stop
    may_lease.set()
    runner.join(30)

    assert out["entry"]["status"] == "cancelled" and out["entry"]["not_started"] is True, out
    assert "subagent.start" not in events and "subagent.complete" in events, events
    assert released == ["cred-1"] and child.closed and "sa-8" not in _active_subagents


@pytest.fixture(autouse=True)
def _no_registry_leaks():
    from agent.subagents.registry import _active_subagents, _active_subagents_lock
    yield
    with _active_subagents_lock:
        for sid in [s for s in _active_subagents if s.startswith("sa-")]:
            _active_subagents.pop(sid, None)


def _refuse(monkeypatch, *indexes):
    from dataclasses import replace

    monkeypatch.setattr("agent.subagents.spawn.refuse_waiting_duplicates", lambda tasks, routes, parent: [
        replace(r, error="no route for this task") if i in indexes else r for i, r in enumerate(routes)])


def test_refused_task_fails_its_one_message_call_before_any_child_starts(monkeypatch):
    """A joined call is one delivery group: a task its backend refused is that group's failure, so under fail_fast
    no queued child starts and the result names the refused task as the trigger."""
    launched = []
    _install(monkeypatch, {"max_concurrent_children": 1, "max_tasks_per_call": 3},
             lambda task_index, **kw: launched.append(task_index) or _entry(task_index))
    _refuse(monkeypatch, 1)
    result = json.loads(dt.delegate_task(tasks=_tasks(3), fail_fast=True, parent_agent=_parent()))

    assert launched == []
    by_index = {r["task_index"]: r for r in result["results"]}
    assert by_index[1]["route"]["refused"] is True and by_index[1]["key"] == "item-1"
    assert all(by_index[i]["not_started"] and by_index[i]["status"] == "cancelled" for i in (0, 2))
    assert result["fail_fast"]["trigger_task_index"] == 1 and result["fail_fast"]["trigger_key"] == "item-1"


def test_detached_refusal_cancels_only_its_own_group(monkeypatch):
    """Detached per-group units: a refusal in docs cancels docs before it is admitted, build runs to the end, and a
    group whose every task was refused (lint) has no unit and cancels nothing else."""
    from tests.tools.test_async_delegation import _drain_one

    launched = []
    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 5, "independent_completions": True},
             lambda task_index, **kw: launched.append(task_index) or _entry(task_index))
    _refuse(monkeypatch, 3, 4)
    tasks = _tasks(5)
    for i, group in enumerate(["build", "build", "docs", "docs", "lint"]):
        tasks[i]["group"] = group
    handle = json.loads(dt.delegate_task(tasks=tasks, fail_fast=True, background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    assert [r["key"] for r in handle["refused"]] == ["item-3", "item-4"]

    units = {evt["group"]: evt for evt in (_drain_one(timeout=30), _drain_one(timeout=30))}
    assert {r["status"] for r in units["build"]["results"]} == {"completed"} and "fail_fast" not in units["build"]
    docs = units["docs"]
    assert [(r["task_index"], r["status"], r.get("not_started")) for r in docs["results"]] == [(2, "cancelled", True)]
    assert docs["fail_fast"]["trigger_task_index"] == 3 and docs["fail_fast"]["trigger_key"] == "item-3"
    assert sorted(launched) == [0, 1]


def test_agents_rows_name_each_running_task_of_a_queued_fan_out(monkeypatch):
    """Three items at concurrency two: /agents (gateway and CLI) lists each admitted task by its own number and real
    api-call count, never the monitor token's wrapper tuple ("child 2: (1, None, 0) api calls")."""
    from agent.subagents.background import list_async_delegations
    from gateway.slash_commands_status import _agents_delegation_lines
    from tests.tools.test_async_delegation import _drain_one
    from tests.waiting import wait_until

    release, started = threading.Event(), set()

    def run(task_index, goal, child=None, parent_agent=None, **kw):
        started.add(task_index)
        assert release.wait(30)
        return _entry(task_index)

    _install(monkeypatch, {"max_concurrent_children": 2, "max_tasks_per_call": 3}, run)
    monkeypatch.setattr(_Child, "get_activity_summary",
                        lambda self: {"api_call_count": 7, "current_tool": None, "last_activity_ts": 0})
    handle = json.loads(dt.delegate_task(tasks=_tasks(3), background=True, parent_agent=_parent()))
    assert handle["status"] == "dispatched", handle
    try:
        wait_until(lambda: started == {0, 1}, timeout=30)
        (unit,) = [d for d in list_async_delegations() if d.get("status") == "running"]
        rows = _agents_delegation_lines(unit)[1:]
        assert [r.split("·")[0].strip() for r in rows] == ["- child 1: 7 api calls", "- child 2: 7 api calls"]
        assert [(c["task_index"], c["api_calls"]) for c in unit["children_activity"]] == [(0, 7), (1, 7)]
    finally:
        release.set()
    assert _drain_one(timeout=30)["status"] == "completed"


@pytest.fixture(autouse=True)
def _no_live_transcripts(monkeypatch):
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **k: (None, [], []))
