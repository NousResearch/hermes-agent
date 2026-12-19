"""/execute result intake: the shapes delegate_task really returns and the ledger really stores.

Inline (joined) results carry their live-transcript id as ``delegation_id``; a stop that promised an automatic resume
is not a failure to retry; a dispatch that never reported back must not be accepted twice.
"""

import json

import pytest

from agent.plan_execution import ExecuteContext, load_record, run_execute_command

PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n"
CONFIG = {"delegation": {"executors": {"fast": {"provider": "openrouter", "model": "exec-model"}}}}
CLAIMS = json.dumps({"requirements": [{"id": "R1", "status": "done", "evidence": "app.py::greet"},
                                      {"id": "R2", "status": "done", "evidence": "pytest ok"}]})


def _entry(**extra):
    # One child entry as _execute_and_aggregate builds it.
    return {"task_index": 0, "status": "completed", "summary": CLAIMS, "api_calls": 3, "model": "exec-model",
            "tokens": {"input": 100, "output": 20}, "cost_usd": 0.01, "cost_status": "actual", **extra}


def _setup(tmp_path, monkeypatch, spawn, ledger=None, subagents=None):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True)
    (plans / "greet.md").write_text(PLAN, encoding="utf-8")
    ledger = ledger if ledger is not None else {}
    subagents = subagents if subagents is not None else {}
    ctx = ExecuteContext(session_id="s1", cwd=tmp_path, config=CONFIG, planner_route={"provider": "nous", "model": "p"},
                         spawn=spawn, lookup=ledger.get, resume_record=subagents.get)
    assert "Proposed" in run_execute_command(ctx, "--with fast")
    return ctx


@pytest.mark.parametrize("evidence", [True, 1, ["pytest"], {"ok": True}, None])
def test_unvalidated_executor_output_never_coerces_non_text_evidence(tmp_path, monkeypatch, evidence):
    summary = json.dumps({"requirements": [{"id": "R1", "status": "done", "evidence": evidence}]})
    ctx = _setup(tmp_path, monkeypatch, lambda **_: {"results": [_entry(summary=summary)]})
    run_execute_command(ctx, "accept")
    record = load_record("s1")
    assert record is not None and not record.claims
    assert "did not match the claim format" in run_execute_command(ctx, "status")


def test_inline_result_with_transcript_id_is_absorbed_at_accept(tmp_path, monkeypatch):
    # The sync fallback (no async delivery / pool at capacity) returns the joined result AND the transcript id.
    inline = {"results": [_entry()], "total_duration_seconds": 4.2, "delegation_id": "live-abc",
              "note": "ran inline"}
    ctx = _setup(tmp_path, monkeypatch, lambda **_: inline)
    out = run_execute_command(ctx, "accept")
    record = load_record("s1")
    assert record.state == "finished", out
    assert [c["status"] for c in record.claims] == ["done", "done"]
    assert "R1  done" in out


def test_waiting_to_resume_is_not_a_failure_and_its_resumed_result_is_tracked(tmp_path, monkeypatch):
    calls = []

    def spawn(**kwargs):
        calls.append(kwargs)
        return {"status": "dispatched", "mode": "background", "count": 1, "delegation_id": "u-1"}

    # A rate-limit stop promised an automatic resume: the unit row records the entry with auto_resume.
    ledger = {"u-1": {"state": "completed", "result": {"results": [_entry(
        status="failed", summary=None, error="rate limited", subagent_id="sa-1",
        auto_resume={"at": 1e10, "attempt": 1})]}}}
    subagents = {"sa-1": {"state": "resumable", "unit_id": "u-1"}}
    ctx = _setup(tmp_path, monkeypatch, spawn, ledger, subagents)
    assert "started" in run_execute_command(ctx, "accept")

    status = run_execute_command(ctx, "status")
    assert load_record("s1").state == "running", status
    assert "resume" in status.lower() and "/execute accept" not in status
    refused = run_execute_command(ctx, "accept")
    assert "resume" in refused.lower()
    assert "running" in run_execute_command(ctx, "--with fast")
    assert len(calls) == 1

    # The scheduler resumed it as a new unit; that unit finishes with the claims.
    subagents["sa-1"] = {"state": "completed", "unit_id": "u-2", "run_origin": "auto"}
    ledger["u-2"] = {"state": "completed", "result": {"results": [_entry(subagent_id="sa-1")]}}
    out = run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record.state == "finished", out
    assert [c["status"] for c in record.claims] == ["done", "done"]


def test_boot_recovered_wait_then_give_up_reports_one_failure(tmp_path, monkeypatch):
    spawn = lambda **_: {"status": "dispatched", "delegation_id": "u-1"}
    # Boot recovery's stored result: status unknown, the child slot flagged waiting_to_resume.
    ledger = {"u-1": {"state": "unknown", "result": {"status": "unknown", "error": "owner exited", "results": [
        {"task_index": 0, "status": "unknown", "subagent_id": "sa-1", "waiting_to_resume": True}]}}}
    subagents = {"sa-1": {"state": "resumable", "unit_id": "u-1"}}
    ctx = _setup(tmp_path, monkeypatch, spawn, ledger, subagents)
    run_execute_command(ctx, "accept")
    assert load_record("s1").state == "running"
    run_execute_command(ctx, "status")
    assert load_record("s1").state == "running"

    subagents["sa-1"] = {"state": "resumable", "unit_id": "u-1", "auto_gave_up": "gave up: deadline passed"}
    ledger["u-1:auto:sa-1"] = {"state": "failed", "result": {"is_batch": True, "results": [
        {"task_index": 0, "subagent_id": "sa-1", "status": "failed", "error": "automatic resume gave up: deadline"}]}}
    out = run_execute_command(ctx, "status")
    record = load_record("s1")
    assert record.state == "failed" and "gave up" in record.error, out


def test_interrupted_dispatch_cannot_be_accepted_twice(tmp_path, monkeypatch):
    calls = []

    def interrupted(**kwargs):
        calls.append(kwargs)
        raise KeyboardInterrupt  # the dispatch may or may not have started the executor

    ctx = _setup(tmp_path, monkeypatch, interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_execute_command(ctx, "accept")
    ctx.spawn = lambda **kw: calls.append(kw) or {"status": "dispatched", "delegation_id": "u-2"}
    out = run_execute_command(ctx, "accept")
    assert len(calls) == 1, out
    assert "may have started" in out
    assert "may have started" in run_execute_command(ctx, "--with fast")
    # The person can still close it deliberately, then hand off again.
    assert "Rejected" in run_execute_command(ctx, "reject")
    run_execute_command(ctx, "--with fast")
    assert "started" in run_execute_command(ctx, "accept")
    assert len(calls) == 2
