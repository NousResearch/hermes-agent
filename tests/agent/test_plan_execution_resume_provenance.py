"""/execute status follows only the executor's own reports, in the shapes the ledger really stores.

A running unit holds finished children as a ``partial`` result; a run the parent continued by hand
(``run_origin: continue``) answers that parent, not the plan; an automatic resume that already finished before the
first status is the result that status shows.
"""

import json

import pytest

from agent.plan_execution import ExecuteContext, load_record, run_execute_command

PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n"
CONFIG = {"delegation": {"executors": {"fast": {"provider": "openrouter", "model": "exec-model"}}}}
CLAIMS = json.dumps({"requirements": [{"id": "R1", "status": "done", "evidence": "app.py::greet"},
                                      {"id": "R2", "status": "done", "evidence": "pytest ok"}]})
WAITING = {"state": "completed", "result": {"results": [{
    "task_index": 0, "status": "failed", "summary": None, "error": "rate limited", "subagent_id": "sa-1",
    "auto_resume": {"at": 1e10, "attempt": 1}}]}}


def _done(**extra):
    return {"task_index": 0, "status": "completed", "summary": CLAIMS, "subagent_id": "sa-1",
            "tokens": {"input": 100, "output": 20}, "cost_usd": 0.01, "cost_status": "actual", **extra}


def _accepted(tmp_path, monkeypatch, ledger, subagents):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True)
    (plans / "greet.md").write_text(PLAN, encoding="utf-8")
    ctx = ExecuteContext(session_id="s1", cwd=tmp_path, config=CONFIG, planner_route={"provider": "nous", "model": "p"},
                         spawn=lambda **_: {"status": "dispatched", "delegation_id": "u-1"},
                         lookup=ledger.get, resume_record=subagents.get)
    assert "Proposed" in run_execute_command(ctx, "--with fast")
    assert "started" in run_execute_command(ctx, "accept")
    return ctx


def test_partial_result_of_a_running_unit_is_not_the_report(tmp_path, monkeypatch):
    # record_unit_child: the unit is still running; its stored result holds one finished child, flagged partial.
    ledger = {"u-1": {"state": "running", "result": {"results": [_done()], "partial": True}}}
    ctx = _accepted(tmp_path, monkeypatch, ledger, {})
    out = run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record.state == "running" and record.claims == [], out

    ledger["u-1"] = {"state": "completed", "result": {"results": [_done()]}}
    run_execute_command(ctx, "status")
    assert [c["status"] for c in load_record("s1").claims] == ["done", "done"]


@pytest.mark.parametrize("continued", [
    {"state": "completed", "unit_id": None},  # joined: the run reports inline to its parent, no ledger unit
    {"state": "completed", "unit_id": "u-9"},  # background: a unit of its own, answering the parent's message
], ids=["joined", "background"])
def test_manual_continuation_is_not_the_plans_report(tmp_path, monkeypatch, continued):
    ledger = {"u-1": WAITING, "u-9": {"state": "completed", "result": {"results": [_done()]}}}
    subagents = {"sa-1": {"state": "resumable", "unit_id": "u-1", "run_origin": "spawn"}}
    ctx = _accepted(tmp_path, monkeypatch, ledger, subagents)
    assert load_record("s1").state == "running"

    subagents["sa-1"] = {**continued, "run_origin": "continue", "auto_off": "the parent continued it itself"}
    out = run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record.state == "failed" and "continued by hand" in record.error, out
    assert record.claims == [] and record.delegation_id == "u-1"


def test_a_new_unit_without_scheduler_provenance_cannot_supply_claims(tmp_path, monkeypatch):
    ledger = {"u-1": WAITING, "u-2": {"state": "completed", "result": {"results": [_done()]}}}
    subagents = {"sa-1": {"state": "completed", "unit_id": "u-2"}}
    ctx = _accepted(tmp_path, monkeypatch, ledger, subagents)
    run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record is not None
    assert record.state == "failed" and record.claims == [] and record.delegation_id == "u-1"


def test_first_status_shows_an_automatic_resume_that_already_finished(tmp_path, monkeypatch):
    # By the first status the stop promised a resume, the scheduler ran it as u-2, and u-2 finished.
    ledger = {"u-1": WAITING, "u-2": {"state": "completed", "result": {"results": [_done()]}}}
    subagents = {"sa-1": {"state": "completed", "unit_id": "u-2", "run_origin": "auto"}}
    ctx = _accepted(tmp_path, monkeypatch, ledger, subagents)
    out = run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record.state == "finished", out
    assert [c["status"] for c in record.claims] == ["done", "done"] and record.delegation_id == "u-2"
