"""/execute contract: the reviewed plan gates the executor, claims bind to requirement text, the chosen route is final."""

import json
from dataclasses import replace

from agent.plan_execution import ExecuteContext, load_record, run_execute_command
from agent.subagents.config import _resolve_child_fallback_chain

PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n\n```\n- not a requirement\n```\n"
CONFIG = {"delegation": {"executors": {"fast": {"provider": "openrouter", "model": "exec-model"}}}}


def _ctx(tmp_path, spawn_result=None, ledger=None):
    calls = []

    def spawn(**kwargs):
        calls.append(kwargs)
        return spawn_result if spawn_result is not None else {"status": "dispatched", "delegation_id": "d-1"}

    ctx = ExecuteContext(session_id="s1", cwd=tmp_path, config=CONFIG,
                         planner_route={"provider": "nous", "model": "planner-model"},
                         spawn=spawn, lookup=lambda _id: ledger,
                         chat_usage=lambda: {"cost_usd": 0.5, "input_tokens": 900, "output_tokens": 80})
    return ctx, calls


def _write_plan(tmp_path, text=PLAN):
    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    (plans / "2026-12-14_120000-greet.md").write_text(text, encoding="utf-8")
    return plans / "2026-12-14_120000-greet.md"


def test_accept_is_exclusive_and_bound_to_exact_plan_and_session(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plan = _write_plan(tmp_path)
    ctx, calls = _ctx(tmp_path)
    ctx = replace(ctx, session_id="chat:1")
    run_execute_command(ctx, "--with fast")
    plan.write_text(PLAN.replace("Add greet", "Add  greet"), encoding="utf-8")
    assert "changed" in run_execute_command(ctx, "accept")
    assert not calls
    assert load_record("chat_1") is None
    run_execute_command(ctx, "--with fast")

    def dispatch(**kwargs):
        # A second window accepts while the first dispatch has not returned yet.
        assert "in progress" in run_execute_command(ctx, "accept")
        return ctx.spawn(**kwargs)

    assert "started" in run_execute_command(replace(ctx, spawn=dispatch), "accept")
    assert "running" in run_execute_command(ctx, "--with fast")
    assert "running" in run_execute_command(ctx, "accept")
    assert len(calls) == 1


def test_changed_executor_destination_requires_a_new_proposal(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write_plan(tmp_path)
    ctx, calls = _ctx(tmp_path)
    assert "Nothing has started" in run_execute_command(ctx, "greet --with fast")
    for override in ({"model": "another-model"}, {"provider": "other"}, {"base_url": "https://other.invalid/v1"}):
        changed = {**CONFIG["delegation"]["executors"]["fast"], **override}
        updated = replace(ctx, config={"delegation": {"executors": {"fast": changed}}})
        assert "changed" in run_execute_command(updated, "accept")
        assert not calls


def test_rejected_or_changed_plan_starts_no_executor(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plan = _write_plan(tmp_path)
    ctx, calls = _ctx(tmp_path)
    proposal = run_execute_command(ctx, "greet --with fast")
    assert "Nothing has started" in proposal and "R2" in proposal and "not a requirement" not in proposal
    assert "No executor was started" in run_execute_command(ctx, "reject")
    assert getattr(load_record("s1"), "state", None) == "rejected"
    assert "Nothing to accept" in run_execute_command(ctx, "accept")
    # A plan edited between proposal and accept is refused too.
    run_execute_command(ctx, "greet --with fast")
    plan.write_text(PLAN.replace("'hi'", "'hello'"), encoding="utf-8")
    assert "changed after it was proposed" in run_execute_command(ctx, "accept")
    assert calls == []


def test_editing_one_requirement_voids_only_its_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    plan = _write_plan(tmp_path)
    claims = {"requirements": [{"id": "R1", "status": "done", "evidence": "pytest ok"},
                               {"id": "R2", "status": "done", "evidence": "pytest ok"}]}
    ledger = {"result": {"results": [{"status": "completed", "summary": json.dumps(claims), "cost_usd": 0.01,
                                      "cost_status": "estimated", "tokens": {"input": 100, "output": 20}}]}}
    ctx, calls = _ctx(tmp_path, ledger=ledger)
    run_execute_command(ctx, "--with fast")
    assert "started" in run_execute_command(ctx, "accept")
    (call,) = calls
    assert call["credentials_cfg"]["model"] == "exec-model" and "Add greet() to app.py" in call["context"]
    status = run_execute_command(ctx, "status")
    assert status.count(" done ") == 2 and "executor run $0.0100, 100 in / 20 out" in status and "this chat $0.5000, 900 in" in status
    plan.write_text(PLAN.replace("'hi'", "'hello'"), encoding="utf-8")
    status = run_execute_command(ctx, "status")
    assert "R1  done" in status
    assert "R2  not claimed" in status and "void: edited after the run  Test greet() returns 'hi'" in status


def test_failed_route_prompts_and_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write_plan(tmp_path)
    ctx, calls = _ctx(tmp_path, spawn_result={"error": "HTTP 503 from openrouter"})
    run_execute_command(ctx, "--with fast")
    reply = run_execute_command(ctx, "accept")
    assert "failed: HTTP 503 from openrouter" in reply and "No other model was tried" in reply
    assert getattr(load_record("s1"), "state", None) == "failed"
    (call,) = calls
    # The route the child is built from carries an explicit empty chain: even a parent with fallbacks lends none.
    parent = type("Parent", (), {"_fallback_chain": [{"provider": "anthropic", "model": "other"}]})()
    assert call["credentials_cfg"]["fallback_providers"] == []
    assert _resolve_child_fallback_chain(parent, call["credentials_cfg"], pinned=False) is None


def _finished(tmp_path, entry, text=PLAN):
    plan = _write_plan(tmp_path, text)
    ctx, _calls = _ctx(tmp_path, ledger={"result": {"results": [{"status": "completed", **entry}]}})
    run_execute_command(ctx, "--with fast")
    run_execute_command(ctx, "accept")
    return plan, ctx


def test_a_claim_never_moves_to_another_identical_item(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    claims = {"requirements": [{"id": "R1", "status": "done", "evidence": "pytest: 3 passed"}]}
    plan, ctx = _finished(tmp_path, {"summary": json.dumps(claims)}, "1. Run tests\n2. Add greet()\n3. Run tests\n")
    status = run_execute_command(ctx, "status")
    assert "R1  done" in status and "R3  not claimed" in status
    # Deleting the claimed item leaves a twin with the same text: the claim is void, never inherited.
    plan.write_text("1. Add greet()\n2. Run tests\n", encoding="utf-8")
    status = run_execute_command(ctx, "status")
    assert "R2  not claimed" in status and "was R1  void: edited after the run  Run tests" in status


def test_collapsed_adjacent_twins_never_hand_a_claim_to_the_unclaimed_one(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    claims = {"requirements": [{"id": "R1", "status": "done", "evidence": "pytest: 3 passed"},
                               {"id": "R3", "status": "done", "evidence": "app.py::greet"}]}
    plan, ctx = _finished(tmp_path, {"summary": json.dumps(claims)}, "1. Run tests\n2. Run tests\n3. Add greet()\n")
    assert "R1  done" in run_execute_command(ctx, "status")
    # Which twin was deleted is unknowable: the survivor keeps no claim; the unique item still follows its own.
    plan.write_text("1. Run tests\n2. Add greet()\n", encoding="utf-8")
    status = run_execute_command(ctx, "status")
    assert "R1  not claimed" in status and "R2  done" in status
    assert "was R1  void: edited after the run  Run tests" in status
    # A void line never reads as the current item of the same id.
    assert "  R1  void" not in status and "  R3  void" not in status


def test_status_never_reads_as_completed_work_without_a_valid_proven_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    cases = {
        "truncated": ({"truncated": True, "exit_reason": "max_iterations", "schema_valid": True, "summary": json.dumps(
            {"requirements": [{"id": "R1", "status": "done", "evidence": "pytest ok"}]})}, "iteration limit"),
        "schema": ({"schema_valid": False, "schema_errors": ["requirements: required"],
                    "summary": "All done, everything works!"}, "did not match the claim format"),
        "unparsed": ({"summary": "All done, everything works!"}, "did not match the claim format"),
    }
    for name, (entry, notice) in cases.items():
        home = tmp_path / name
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home / "home"))
        _plan, ctx = _finished(home, entry)
        status = run_execute_command(ctx, "status")
        assert notice in status and "State: finished\n" not in status, (name, status)
        if name != "truncated":
            assert " done " not in status and "R1  not claimed" in status, (name, status)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "proof" / "home"))
    (tmp_path / "proof").mkdir()
    claims = {"requirements": [{"id": "R1", "status": "done", "evidence": "  "},
                               {"id": "R2", "status": "completed", "evidence": "trust me"},
                               {"id": "R9", "status": "done", "evidence": "x"}]}
    _plan, ctx = _finished(tmp_path / "proof", {"schema_valid": True, "summary": json.dumps(claims)})
    status = run_execute_command(ctx, "status")
    assert " done " not in status
    assert "R1  done, no evidence" in status and "R2  invalid claim" in status and "R9" in status
