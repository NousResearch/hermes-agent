"""A dispatch the delegation ledger refuses for report capacity (``delegation_capacity``) is rejected before its runner
starts, and the refusal retracts nothing: the ledger wrote no row, so an earlier row of the same id must stay.
These tests write real rows into a temp ``state.db`` through the module's own persistence calls.
"""

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from agent.subagents import background as ad
from persistence.authority import coordination as coordination_spec


@pytest.fixture(autouse=True)
def home(tmp_path):
    ad._reset_for_tests()
    token = set_hermes_home_override(str(tmp_path))
    yield tmp_path
    reset_hermes_home_override(token)
    ad._reset_for_tests()


def _seed(delegation_id: str, goal: str) -> None:
    ad._persist_dispatch({"delegation_id": delegation_id, "session_key": "", "origin_ui_session_id": "ui-1",
                          "parent_session_id": "agent-1", "dispatched_at": 1.0, "goal": goal})


def _inflight_goals() -> dict:
    with ad._ledger() as store:
        return {row.delegation_id: row.task.get("goal") for row in store.coordination.list_inflight_delegations()}


def test_a_refused_dispatch_rejects_before_the_runner_and_keeps_the_same_id_row(monkeypatch):
    _seed("deleg-same", "earlier")
    _seed("deleg-other", "other")
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    started = []

    def runner():
        started.append(True)
        return {"results": [], "total_duration_seconds": 0}

    handle = ad.dispatch_async_delegation_batch(
        goals=["g"], context=None, toolsets=None, role="leaf", model=None, session_key="", runner=runner,
        delegation_id="deleg-same", max_async_children=3)

    assert handle == {"status": "rejected", "reason": "reports_full", "error": ad._REPORTS_FULL_ERROR}
    assert started == [] and not ad._records, "the refused dispatch started work or kept its slot"
    assert _inflight_goals() == {"deleg-same": "earlier", "deleg-other": "other"}


def test_a_full_report_ledger_runs_the_batch_inline_with_its_own_note(monkeypatch):
    """The pool has room but the ledger still owes earlier reports: the call runs inline, and its note says the
    results must reach the chat first instead of advising a bigger pool (no pool setting frees a report slot)."""
    import json
    from types import SimpleNamespace

    from agent.subagents import batch as batch_mod
    _seed("deleg-earlier", "earlier")
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    ran = []
    # Only the child run and the parent's stop wiring are stubbed: the dispatch and its ledger refusal are real.
    monkeypatch.setattr(batch_mod, "_resolve_async_wake_sid", lambda *args, **kwargs: "")
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate",
                        lambda unit, **kwargs: ran.append(unit) or {"results": [{"status": "completed"}]})
    monkeypatch.setattr(batch_mod, "_detach_child", lambda parent, child: None)
    monkeypatch.setattr(batch_mod, "_attach_child", lambda parent, child: None)
    call = batch_mod._Batch(
        task_list=[{"goal": "g"}], children=[(0, {"goal": "g"}, SimpleNamespace(model="m"))],
        parent_agent=SimpleNamespace(session_id="agent-1"), creds={"model": None}, context=None, top_role="leaf",
        max_children=3, live_deleg_id=None, live_writers=[], live_paths=[], origin_wake_sid="",
        origin_ui_session_id="ui-1", origin_owner_transport=None, origin_owner_session_record=None,
        origin_session_history_delivery=False, overall_start=0.0)

    result = json.loads(batch_mod._dispatch_background(call))

    assert ran == [call], "the refused call did not run inline"
    assert result["note"] == batch_mod._SYNC_FALLBACK_NOTES["reports_full"]
    assert "Raise" not in result["note"], "a full report ledger was answered with the pool's remedy"


def test_a_split_call_without_a_report_slot_per_unit_runs_whole_inline(monkeypatch):
    """``independent_completions`` on, two tasks, one free report slot: the call registers all its units in one
    write, so it reserves a slot per unit or none, and the ledger refuses it ``reports_full``. The whole call runs
    inline rather than failing, no row is written, and no inline child carries a unit id (no ledger row backs it,
    so nothing could ever schedule the auto-resume a unit id promises)."""
    import json
    from types import SimpleNamespace

    from agent.subagents import batch as batch_mod
    from agent.subagents import config as config_mod
    monkeypatch.setattr(coordination_spec, "DELEGATION_MAX_DURABLE_PENDING", 1)
    monkeypatch.setattr(config_mod, "_get_independent_completions", lambda: True)
    inline_unit_ids, ran = [], []

    def run(unit, **kwargs):
        ran.append(kwargs.get("honor_parent_interrupt", True))
        inline_unit_ids.extend(getattr(c, "_delegation_unit_id", None) for _, _, c in unit.children)
        return {"results": [{"status": "completed", "task_index": i} for i, _, _ in unit.children]}
    monkeypatch.setattr(batch_mod, "_resolve_async_wake_sid", lambda *args, **kwargs: "")
    monkeypatch.setattr(batch_mod, "_execute_and_aggregate", run)
    monkeypatch.setattr(batch_mod, "_detach_child", lambda parent, child: None)
    monkeypatch.setattr(batch_mod, "_attach_child", lambda parent, child: None)
    tasks = [{"goal": "a"}, {"goal": "b"}]
    call = batch_mod._Batch(
        task_list=tasks, children=[(i, t, SimpleNamespace(model="m", _subagent_id=f"sub-{i}")) for i, t in enumerate(tasks)],
        parent_agent=SimpleNamespace(session_id="agent-1"), creds={"model": None}, context=None, top_role="leaf",
        max_children=3, live_deleg_id="call", live_writers=[], live_paths=[], origin_wake_sid="",
        origin_ui_session_id="ui-1", origin_owner_transport=None, origin_owner_session_record=None,
        origin_session_history_delivery=False, overall_start=0.0)

    result = json.loads(batch_mod._dispatch_background(call))

    assert ran == [True], "the refused call did not run inline exactly once"
    assert inline_unit_ids == [None, None], "an inline child kept a unit id no ledger row backs"
    assert _inflight_goals() == {} and not ad._records, "a refused call wrote a row or kept a slot"
    assert result["note"] == batch_mod._SYNC_FALLBACK_NOTES["reports_full"]
