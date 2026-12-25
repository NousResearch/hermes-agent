"""Failed async delegations stay visible after the live roster forgets them (#97202).

A renderer reload drops the in-memory subagent roster, and an ended child leaves it anyway, so a
failed delegation had nowhere to show up. ``failed_delegations_for_session`` reads the durable row.
These tests write real rows into a temp ``state.db`` through the module's own persistence calls.
"""

import threading
import time

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until
from agent.subagents import background as ad


@pytest.fixture(autouse=True)
def home(tmp_path):
    ad._reset_for_tests()
    token = set_hermes_home_override(str(tmp_path))
    yield tmp_path
    reset_hermes_home_override(token)
    ad._reset_for_tests()


def _delegation(delegation_id, *, status, result, ui="ui-1", parent="agent-1", completed_at=None,
                delivery="pending", **task):
    ad._persist_dispatch({"delegation_id": delegation_id, "session_key": "", "origin_ui_session_id": ui,
                          "parent_session_id": parent, "dispatched_at": time.time() - 60, **task})
    ad._persist_completion({"delegation_id": delegation_id, "status": status,
                            "completed_at": completed_at or time.time()}, result, delivery=delivery)


def test_a_failed_single_delegation_is_listed_for_its_session():
    _delegation("d-fail", status="error", goal="audit billing",
                result={"status": "error", "error": "interrupted: waiting for model response"})
    _delegation("d-ok", status="completed", goal="write docs", result={"status": "completed", "summary": "done"})

    assert ad.failed_delegations_for_session("ui-1") == [{
        "delegation_id": "d-fail", "task_index": 0, "status": "error", "goal": "audit billing",
        "error": "interrupted: waiting for model response", "dispatched_at": pytest.approx(time.time() - 60, abs=30),
        "completed_at": pytest.approx(time.time(), abs=30)}]


def test_a_batch_that_completed_still_surfaces_its_failed_task():
    # A split unit stores the whole call's goals (dispatch_async_delegation_batch) and its own task indexes.
    _delegation("d-batch", status="completed", is_batch=True, task_indexes=[3, 4],
                goals=["scan auth", "scan db", "scan cache", "scan api", "scan web"],
                result={"results": [{"task_index": 3, "status": "completed", "summary": "ok"},
                                    {"task_index": 4, "status": "timeout", "error": "no progress"}]})

    [row] = ad.failed_delegations_for_session("ui-1")
    assert (row["task_index"], row["goal"], row["status"], row["error"]) == (4, "scan web", "timeout", "no progress")


def test_a_fail_fast_cancelled_task_is_listed_as_failed_work():
    """A task a fail-fast group cancelled before it started did not run: it is a failure the session must see."""
    _delegation("d-ff", status="completed", is_batch=True, goals=["build", "test"],
                result={"results": [{"task_index": 0, "status": "failed", "error": "build broke"},
                                    {"task_index": 1, "status": "cancelled", "not_started": True,
                                     "error": "Not started: task 0 in this group failed"}]})

    assert [(r["task_index"], r["status"]) for r in ad.failed_delegations_for_session("ui-1")] == [
        (0, "failed"), (1, "cancelled")]


def test_a_split_unit_labels_its_failed_task_with_that_tasks_goal():
    """Through the real producer: a split unit stores the call's goals, so task 1 is 'B goal', not 'A goal'."""
    from terminal_backends.process_registry import process_registry
    handle = ad.dispatch_async_delegation_batch(
        delegation_id="deleg_call-2", task_indexes=[1], goals=["A goal", "B goal"], context=None, toolsets=None,
        role="leaf", model="m", session_key="", origin_ui_session_id="ui-1", max_async_children=2,
        runner=lambda: {"results": [{"task_index": 1, "status": "error", "error": "boom"}],
                        "total_duration_seconds": 0})
    assert handle["status"] == "dispatched"
    assert process_registry.completion_queue.get(timeout=10)["delegation_id"] == "deleg_call-2"

    [row] = ad.failed_delegations_for_session("ui-1")
    assert (row["task_index"], row["goal"], row["error"]) == (1, "B goal", "boom")


@pytest.mark.parametrize("state, result", [
    ("stalled", {"results": [], "error": "stopped responding"}),  # stall monitor; a runner crash writes the same shape
    ("unknown", {"status": "unknown", "error": "owner exited"}),  # owner gone before any child recorded
])
def test_a_split_unit_that_failed_before_any_task_reported_lists_its_own_tasks(state, result):
    _delegation("d-unit", status=state, is_batch=True, task_indexes=[1, 2],
                goals=["A goal", "B goal", "C goal"], result=result)
    _delegation("d-whole", status=state, is_batch=True, goals=["A goal", "B goal"], result=result, ui="ui-2")

    assert [(r["task_index"], r["goal"]) for r in ad.failed_delegations_for_session("ui-1")] == [
        (1, "B goal"), (2, "C goal")]
    # A whole batch names no task_indexes: every one of its tasks failed with it, not task 0 alone.
    assert [(r["delegation_id"], r["task_index"]) for r in ad.failed_delegations_for_session("ui-2")] == [
        ("d-whole", 0), ("d-whole", 1)]


def test_a_split_unit_that_stalls_after_one_task_finished_lists_only_the_stalled_task(monkeypatch):
    """Task 1 finishes (recorded on the unit's row), then task 2 stalls: the forced finalization keeps task 1's
    result, so only task 2 surfaces as failed."""
    from terminal_backends.process_registry import process_registry
    monkeypatch.setattr(ad, "_STALE_IDLE_SECONDS", 0.3)
    monkeypatch.setattr(ad, "_STALE_IN_TOOL_SECONDS", 0.3)
    monkeypatch.setattr(ad, "_STALE_CHECK_INTERVAL", 0.05)
    monkeypatch.setattr(ad, "_STALL_GRACE_SECONDS", 0.1)
    gate = threading.Event()

    def runner():
        ad.record_unit_child("deleg_call-2", {"task_index": 1, "status": "completed", "summary": "done"})
        gate.wait(timeout=10)
        return {"results": []}

    try:
        res = ad.dispatch_async_delegation_batch(
            delegation_id="deleg_call-2", task_indexes=[1, 2], goals=["A goal", "B goal", "C goal"], context=None,
            toolsets=None, role="leaf", model="m", session_key="", origin_ui_session_id="ui-1",
            max_async_children=2, runner=runner, progress_fn=lambda: ((0, None), False))
        assert res["status"] == "dispatched"
        failed = wait_until(lambda: ad.failed_delegations_for_session("ui-1"), timeout=5)
        assert [(r["task_index"], r["goal"], r["status"]) for r in failed] == [(2, "C goal", "stalled")]
    finally:
        gate.set()
        # The monitor can publish the durable stall before either the runner or queue delivery
        # has finished. Neither producer may outlive this test and finalize the next test's ID.
        if ad._executor is not None:
            ad._executor.shutdown(wait=True)
    assert process_registry.completion_queue.get(timeout=10)["status"] == "stalled"


@pytest.mark.parametrize("record_first", [False, True])
def test_unfinished_tasks_keep_their_manifest_keys_through_a_stall_and_an_owner_death(monkeypatch, record_first):
    """Task 1 may have finished; task 2 never reported. Both the stall monitor's forced completion and
    the restart recovery of a dead owner's row name task 2 by its key, not just its index."""
    import queue
    from terminal_backends.process_registry import process_registry
    keys, goals = {"1": "item-b", "2": "item-c"}, ["A goal", "B goal", "C goal"]
    monkeypatch.setattr(ad, "_STALE_IDLE_SECONDS", 0.3)
    monkeypatch.setattr(ad, "_STALE_IN_TOOL_SECONDS", 0.3)
    monkeypatch.setattr(ad, "_STALE_CHECK_INTERVAL", 0.05)
    monkeypatch.setattr(ad, "_STALL_GRACE_SECONDS", 0.1)
    gate = threading.Event()

    def runner():
        if record_first:
            ad.record_unit_child("deleg_call-2", {"task_index": 1, "key": "item-b", "status": "completed", "summary": "ok"})
        gate.wait(timeout=10)
        return {"results": []}

    try:
        ad.dispatch_async_delegation_batch(
            delegation_id="deleg_call-2", task_indexes=[1, 2], goals=goals, task_keys=keys, context=None,
            toolsets=None, role="leaf", model="m", session_key="", origin_ui_session_id="ui-1", max_async_children=2,
            runner=runner, progress_fn=lambda: ((0, None), False))
        stalled = process_registry.completion_queue.get(timeout=10)
    finally:
        gate.set()
        if ad._executor is not None:
            ad._executor.shutdown(wait=True)
    assert [(r["task_index"], r.get("key"), r["status"]) for r in stalled["results"]] == [
        (1, "item-b", "completed" if record_first else "stalled"), (2, "item-c", "stalled")]

    # The owner of a second unit dies before all tasks finish: recovery replays the row it left.
    ad._persist_dispatch({"delegation_id": "d-dead", "session_key": "", "origin_ui_session_id": "ui-1",
                          "parent_session_id": "agent-1", "dispatched_at": time.time(), "is_batch": True,
                          "goals": goals, "task_indexes": [1, 2], "task_keys": keys})
    if record_first:
        ad.record_unit_child("d-dead", {"task_index": 1, "key": "item-b", "status": "completed", "summary": "ok"})
    monkeypatch.setattr(ad, "_owner_liveness", lambda: (lambda pid, started: False))
    assert ad.recover_abandoned_delegations() == 1
    q = queue.Queue()
    ad.restore_undelivered_completions(q)
    recovered = next(e for e in iter(q.get_nowait, None) if e["delegation_id"] == "d-dead")
    assert [(r["task_index"], r.get("key"), r["status"]) for r in recovered["results"]] == [
        (1, "item-b", "completed" if record_first else "unknown"), (2, "item-c", "unknown")]


@pytest.mark.parametrize("task_indexes, unfinished", [([1, 2], [2]), (None, [0, 2])], ids=["split-unit", "whole-batch"])
def test_a_unit_whose_runner_raises_after_one_task_finished_lists_only_the_unfinished_tasks(task_indexes, unfinished):
    """The runner-crash twin of the stall test: task 1's recorded result survives, only the rest surface."""
    from terminal_backends.process_registry import process_registry
    goals = ["A goal", "B goal", "C goal"]

    def runner():
        ad.record_unit_child("deleg_call-2", {"task_index": 1, "status": "completed", "summary": "done"})
        raise RuntimeError("kaboom")

    ad.dispatch_async_delegation_batch(
        delegation_id="deleg_call-2", task_indexes=task_indexes, goals=goals, context=None, toolsets=None,
        role="leaf", model="m", session_key="", origin_ui_session_id="ui-1", max_async_children=2, runner=runner)
    evt = process_registry.completion_queue.get(timeout=10)

    assert [(r["task_index"], r["status"]) for r in evt["results"]] == sorted(
        [(1, "completed")] + [(i, "error") for i in unfinished])
    assert [(r["task_index"], r["goal"]) for r in ad.failed_delegations_for_session("ui-1")] == [
        (i, goals[i]) for i in unfinished]


def test_a_unit_that_finished_reports_its_runner_results_and_drops_the_recorded_copies():
    from terminal_backends.process_registry import process_registry

    def runner():
        ad.record_unit_child("deleg_call-2", {"task_index": 1, "status": "completed", "summary": "recorded"})
        return {"results": [{"task_index": i, "status": "completed", "summary": "final"} for i in (1, 2)]}

    ad.dispatch_async_delegation_batch(
        delegation_id="deleg_call-2", task_indexes=[1, 2], goals=["A goal", "B goal", "C goal"], context=None,
        toolsets=None, role="leaf", model="m", session_key="", origin_ui_session_id="ui-1", max_async_children=2,
        runner=runner)
    evt = process_registry.completion_queue.get(timeout=10)

    assert [(r["task_index"], r["summary"]) for r in evt["results"]] == [(1, "final"), (2, "final")]
    record = wait_until(lambda: (r := ad._records.get("deleg_call-2")) and r.get("status") == "completed" and r)
    assert "_finished_children" not in record  # a retained completed record doesn't keep every child


def test_the_durable_parent_id_claims_rows_after_a_reload_remints_the_ui_session():
    _delegation("d-fail", status="stalled", goal="refactor", result={"status": "error", "error": "stalled"})

    assert [r["delegation_id"] for r in ad.failed_delegations_for_session("ui-reminted", "agent-1")] == ["d-fail"]


def _finished_call(did: str, dispatched: float, completed: float, n_tasks: int, indexes=None) -> None:
    ad._persist_dispatch({"delegation_id": did, "session_key": "", "origin_ui_session_id": "ui-1",
                          "dispatched_at": dispatched, "is_batch": True, "goals": [f"g{i}" for i in range(n_tasks)],
                          **({"task_indexes": indexes} if indexes is not None else {})})
    ad._persist_completion({"delegation_id": did, "status": "completed", "completed_at": completed},
                           {"results": [{"task_index": i, "status": "completed"} for i in indexes or range(n_tasks)]})


def test_outcomes_never_return_part_of_a_call(monkeypatch):
    """A full row read returns only calls whose read units cover all their tasks: a split call whose first unit
    finished early (past the read) stays out even though its other unit was dispatched after the read's edge."""
    monkeypatch.setattr(ad, "_OUTCOME_ROW_LIMIT", 3)
    t = time.time() - 1000
    _finished_call("deleg_split-1", t + 100, t + 101, 2, [0])  # oldest completion: past the 3-row read
    _finished_call("deleg_early", t + 50, t + 103, 1)  # whole in the read, though dispatched before its edge
    _finished_call("deleg_mid", t + 103.5, t + 500, 1)
    _finished_call("deleg_split-2", t + 104, t + 600, 2, [1])

    failed, outcomes = ad.delegation_outcomes_for_session("ui-1")
    assert failed == []
    assert outcomes == [{"delegation_id": "deleg_early", "task_index": 0, "status": "completed"},
                        {"delegation_id": "deleg_mid", "task_index": 0, "status": "completed"}]


def _unit(did: str, indexes, *, n_tasks=2, ui="ui-1", completed=None, finish=True, call_indexes=None,
          delivery="pending") -> None:
    ad._persist_dispatch({"delegation_id": did, "session_key": "", "origin_ui_session_id": ui,
                          "dispatched_at": time.time() - 60, "is_batch": True, "goals": [f"g{i}" for i in range(n_tasks)],
                          "task_indexes": list(indexes),
                          **({"call_task_indexes": call_indexes} if call_indexes is not None else {})})
    if finish:
        ad._persist_completion({"delegation_id": did, "status": "completed", "completed_at": completed or time.time()},
                               {"results": [{"task_index": i, "status": "completed"} for i in indexes]},
                               delivery=delivery)


@pytest.mark.parametrize("lost_by", ["terminal_cap", "read_window"])
def test_a_call_whose_finished_unit_left_the_ledger_is_not_reported_as_its_survivor(lost_by):
    """Unit 1 of a two-task call finished, then leaves the read: the ledger's 50-row terminal cap prunes it
    after 50 unrelated delivered completions, or it finished before the 24 h window. Unit 2 alone must not read as the call."""
    if lost_by == "terminal_cap":
        # Delivered: a pending report is never counted or pruned, so only delivered rows fill and leave by the cap.
        _unit("deleg_split-1", [0], delivery="delivered")
        for n in range(50):  # with split-1, one past the cap, which the next dispatch's prune trims
            _delegation(f"d-other-{n}", status="completed", goal="x", ui="ui-2", result={"status": "completed"},
                        delivery="delivered")
        _unit("deleg_split-2", [1])
        _delegation("d-next", status="completed", goal="y", ui="ui-2", result={"status": "completed"},
                    delivery="delivered")  # its dispatch prunes
        assert ad.get_durable_delegation("deleg_split-1") is None
    else:
        _unit("deleg_split-1", [0], completed=time.time() - 25 * 3600)
        _unit("deleg_split-2", [1])

    assert ad.delegation_outcomes_for_session("ui-1")[1] == []


def test_an_ongoing_call_and_one_with_refused_or_inline_tasks_keep_their_finished_tasks():
    """Still running: task 0's outcome is useful now. Refused task 2 never had a unit, and task 1 ran inline
    (its async dispatch failed): neither may hide the finished sibling. The inline row is never offered."""
    _unit("deleg_live-1", [0])
    _unit("deleg_live-2", [1], finish=False)
    _unit("deleg_cut-1", [0], n_tasks=3, call_indexes=[0, 1])
    ad.persist_inline_unit(
        delegation_id="deleg_cut-2", goals=["g0", "g1", "g2"], task_indexes=[1], call_task_indexes=[0, 1],
        results=[{"task_index": 1, "status": "error", "error": "boom"}], session_key="", origin_ui_session_id="ui-1",
        origin_session_id="", parent_session_id=None, dispatched_at=time.time())

    failed, outcomes = ad.delegation_outcomes_for_session("ui-1")
    assert sorted((o["delegation_id"], o["task_index"], o["status"]) for o in outcomes) == [
        ("deleg_cut-1", 0, "completed"), ("deleg_cut-2", 1, "error"), ("deleg_live-1", 0, "completed")]
    assert failed == []  # the inline failure was returned in the tool result
    assert ad.get_durable_delegation("deleg_cut-2")["delivery_state"] == "delivered"


def test_outcomes_list_oldest_call_first_so_a_recency_bound_keeps_the_newest():
    """40 calls x 20 tasks: the client keeps its newest calls by list position, so the oldest call comes first."""
    t = time.time() - 1000
    for n in range(40):
        _finished_call(f"deleg_c{n:02d}", t + n, t + n + 0.5, 20)

    _failed, outcomes = ad.delegation_outcomes_for_session("ui-1")
    calls = list(dict.fromkeys(o["delegation_id"] for o in outcomes))
    assert calls == [f"deleg_c{n:02d}" for n in range(40)]
    assert len(outcomes) == 800


def test_other_sessions_and_old_failures_stay_out():
    _delegation("d-other", status="error", goal="x", ui="ui-2", parent="agent-2", result={"status": "error"})
    _delegation("d-old", status="error", goal="y", completed_at=time.time() - 3 * 86400, result={"status": "error"})

    assert ad.failed_delegations_for_session("ui-1", "agent-1") == []
    assert ad.failed_delegations_for_session() == []


@pytest.mark.parametrize("lost", [{}, {"task_index": True}, {"task_index": "1"}], ids=["missing", "bool", "text"])
def test_a_batch_entry_without_a_valid_index_is_never_reported_as_task_zero(lost):
    """A corrupt or foreign durable row: task 1's entry lost its ``task_index``. Task 0 keeps its own outcome,
    task 1 is ``unknown`` (listed failed with its own goal), and nothing of task 1 is attributed to task 0."""
    _delegation("d-corrupt", status="completed", is_batch=True, goals=["scan auth", "scan db", "scan api"],
                result={"results": [{"task_index": 0, "status": "completed", "summary": "ok"},
                                    {**lost, "status": "failed", "error": "boom"},
                                    {"task_index": 2, "status": "completed", "summary": "ok"}]})

    failed, outcomes = ad.delegation_outcomes_for_session("ui-1")
    assert [(o["task_index"], o["status"]) for o in outcomes] == [(0, "completed"), (1, "unknown"), (2, "completed")]
    assert [(f["task_index"], f["status"], f["goal"]) for f in failed] == [(1, "unknown", "scan db")]
