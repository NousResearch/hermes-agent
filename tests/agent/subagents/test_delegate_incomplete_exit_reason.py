"""Invariant: a child's entry names the reason its own turn recorded. Only an iteration-budget stop is
``max_iterations``/``truncated``; any other unfinished turn is ``incomplete``, keeps its ``failure_reason`` and
tells the parent the work may be unfinished."""
import json
from types import SimpleNamespace

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.resumable import ON_FIX, classify
from tests.agent.test_turn_finalizer_iteration_limit_exit import _LimitAgent, _finalize

RESTART_LIMITS = ("redirect_restart_limit_exceeded", "rebuilt_restart_limit_exceeded")


def _entry(result, schema=_SchemaOutcome(None, None, [], 0), **child_attrs):
    child = SimpleNamespace(model="m", session_id=None, session_estimated_cost_usd=0.0, session_prompt_tokens=1,
                            session_completion_tokens=1, _delegate_role="leaf", **child_attrs)
    return _build_result_entry(child, result, 0, 1.0, schema)


def _finalized(reason, *, api_calls, text=None, remaining=57):
    """The result dict the real turn finalizer returns for a loop exit."""
    agent = _LimitAgent(budget_remaining=remaining)
    agent._emit_diagnostic_status = lambda *_a, **_kw: None
    return _finalize(agent, final_response=text, exit_reason=reason, api_call_count=api_calls)


@pytest.fixture(autouse=True)
def _no_plugin_hooks(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])


@pytest.mark.parametrize("reason", RESTART_LIMITS)
def test_restart_limit_is_not_reported_as_the_iteration_budget(reason):
    result = _finalized(reason, api_calls=3)
    assert (result["completed"], result["failed"], result["failure_reason"]) == (False, False, "loop_error")
    # The turn explainer's text, which an ordinary child carries as its reply.
    result["final_response"] = "No reply: the turn stopped instead of retrying forever."

    entry = _entry(result)

    assert (entry["status"], entry["exit_reason"], entry["truncated"]) == ("completed", "incomplete", False)
    assert entry["failure_reason"] == "loop_error"
    assert entry["summary"].startswith(result["final_response"])
    assert classify(entry, None) == ("resumable", ON_FIX, None)


@pytest.mark.parametrize("reason", RESTART_LIMITS)
def test_restart_limit_without_a_reply_is_failed_with_its_cause(reason):
    entry = _entry(_finalized(reason, api_calls=3))

    assert (entry["status"], entry["exit_reason"], entry["truncated"]) == ("failed", "incomplete", False)
    assert entry["failure_reason"] == "loop_error"
    assert classify(entry, None) == ("resumable", ON_FIX, None)


def test_unfinished_reply_still_warns_the_parent():
    """``truncated`` used to carry this warning. A stop on the last allowed call for another reason has a reply
    that reads as an answer, so the summary itself says the turn did not finish. No detail text leaks into it."""
    entry = _entry(_finalized("guardrail_halt(private detail)", api_calls=60, text="Checked 3 of 7 modules."))

    assert (entry["exit_reason"], entry["truncated"]) == ("incomplete", False)
    assert entry["summary"].startswith("Checked 3 of 7 modules.")
    assert "guardrail_halt" in entry["summary"] and "may be incomplete" in entry["summary"]
    assert "private detail" not in entry["summary"]
    assert "failure_reason" not in entry


def test_unfinished_schema_valid_reply_stays_parseable():
    text = '{"city": "Berlin"}'
    entry = _entry(_finalized("guardrail_halt", api_calls=60, text=text), _SchemaOutcome({}, True, [], 0))

    assert (entry["exit_reason"], entry["schema_valid"], entry["summary"]) == ("incomplete", True, text)


@pytest.mark.parametrize("result", [
    pytest.param(lambda: _finalized("unknown", api_calls=60, remaining=0), id="summarised"),
    pytest.param(lambda: _finalized("budget_exhausted", api_calls=60, text="Partial.", remaining=0), id="raw-reason"),
    pytest.param(lambda: {"final_response": "", "completed": False, "api_calls": 60, "messages": [],
                          "turn_exit_reason": "max_iterations_reached(60/60)"}, id="no-summary"),
])
def test_iteration_budget_stop_stays_max_iterations(result):
    result = result()
    entry = _entry(result)

    assert (entry["exit_reason"], entry["truncated"]) == ("max_iterations", True)
    assert entry["summary"] == result["final_response"]
    assert classify(entry, None) == ("resumable", ON_FIX, None)


def test_finished_and_failed_children_are_unchanged():
    done = _entry(_finalized("text_response(finish_reason=stop)", api_calls=3, text="Done."))
    assert (done["status"], done["exit_reason"], done["truncated"]) == ("completed", "completed", False)
    assert done["summary"] == "Done." and classify(done, None)[0] == "completed"

    failed = _entry(_finalized("repeated_outer_errors(boom)", api_calls=3, text="It broke."))
    assert (failed["status"], failed["exit_reason"], failed["truncated"]) == ("failed", "error", False)
    assert failed["failure_reason"] == "loop_error"


def _codex_result(*, user_interrupt):
    """What the real codex app-server runtime returns for a turn its server reports as interrupted."""
    from agent.codex_runtime import run_codex_app_server_turn
    from tests.agent.test_codex_app_server_persist import _make_agent, _make_turn
    agent, turn = _make_agent(session_db=None), _make_turn()
    turn.interrupted, turn.final_text = True, "partial work"
    agent._codex_session.run_turn.return_value = turn
    agent._interrupt_requested, agent._interrupt_message = user_interrupt, None
    agent.clear_interrupt.side_effect = lambda: setattr(agent, "_interrupt_requested", False)
    return run_codex_app_server_turn(agent, user_message="go", original_user_message="go",
                                     messages=[{"role": "user", "content": "go"}], effective_task_id="t")


def test_codex_server_interrupt_is_not_reported_as_the_iteration_budget():
    result = _codex_result(user_interrupt=False)
    assert (result["completed"], result["interrupted"], result["turn_exit_reason"]) == (
        False, False, "codex_turn_interrupted")

    entry = _entry(result, max_iterations=50)

    assert (entry["status"], entry["exit_reason"], entry["truncated"]) == ("completed", "incomplete", False)
    assert "codex_turn_interrupted" in entry["summary"] and "may be incomplete" in entry["summary"]
    assert classify(entry, None) == ("resumable", ON_FIX, None)


def test_codex_user_interrupt_keeps_its_own_status():
    result = _codex_result(user_interrupt=True)
    assert result["interrupted"] is True and "turn_exit_reason" not in result
    assert _entry(result)["exit_reason"] == "interrupted"


def test_empty_reply_on_the_last_allowed_call_names_the_spent_budget():
    """A non-budget stop on the last allowed call keeps its own cause, and the parent still learns no calls are
    left: the failure text names both."""
    result = _finalized("empty_response_exhausted", api_calls=60, text="(empty)")
    entry = _entry(result, max_iterations=60)

    assert (entry["status"], entry["exit_reason"], entry["truncated"]) == ("failed", "incomplete", False)
    assert "empty_response_exhausted" in entry["error"] and "last allowed call 60/60" in entry["error"]

    reply = _entry(_finalized("guardrail_halt(private detail)", api_calls=60, text="Checked 3."), max_iterations=60)
    assert "guardrail_halt, on its last allowed call 60/60" in reply["summary"]
    assert "private detail" not in reply["summary"]


def test_late_steer_keeps_the_stop_warning():
    result = _finalized("guardrail_halt(private detail)", api_calls=60, text="Checked 3 of 7 modules.")
    result["pending_steer"] = "also check auth"

    entry = _entry(result)

    assert entry["exit_reason"] == "incomplete" and entry["missed_steer"] == "also check auth"
    text = entry["summary"]
    assert text.startswith("Checked 3 of 7 modules.")
    assert "guardrail_halt" in text and "may be incomplete" in text and "private detail" not in text
    assert "steer did not land" not in text  # the steer is only the typed field
    for notice in _notices(entry):
        assert notice.index("may be incomplete") < notice.index("steer did not land") and "also check auth" in notice
        assert notice.count("steer did not land") == 1


@pytest.mark.parametrize("reason,exit_reason", [("guardrail_halt", "incomplete"),
                                                ("text_response(finish_reason=stop)", "completed")])
def test_late_steer_leaves_a_schema_valid_reply_exact_and_notices_render_it(reason, exit_reason):
    import json

    from agent.completion_notices.rendering import _format_async_delegation
    text = '{"city": "Berlin"}'
    result = _finalized(reason, api_calls=60 if exit_reason == "incomplete" else 3, text=text)
    result["pending_steer"] = "use metric units"

    entry = _entry(result, _SchemaOutcome({}, True, [], 0))

    assert (entry["exit_reason"], entry["schema_valid"], entry["summary"]) == (exit_reason, True, text)
    assert json.loads(entry["summary"]) == {"city": "Berlin"} and entry["missed_steer"] == "use metric units"
    single = {"type": "async_delegation", "delegation_id": "d", "goal": "g", "status": entry["status"],
              "summary": entry["summary"], "exit_reason": entry["exit_reason"], "schema_valid": True,
              "missed_steer": entry["missed_steer"],
              "dispatched_at": 1.0, "completed_at": 2.0}
    batch = {"type": "async_delegation", "delegation_id": "d", "goals": ["g"], "is_batch": True,
             "results": [entry], "dispatched_at": 1.0, "completed_at": 2.0}
    for notice in (_format_async_delegation(single), _format_async_delegation(batch)):
        assert "steer did not land" in notice and "use metric units" in notice
        assert text in notice and ("INCOMPLETE" in notice) == (exit_reason == "incomplete")


def test_background_single_event_carries_the_late_steer():
    from agent.subagents.background import completion_event
    entry = {"summary": '{"a": 1}', "status": "completed", "exit_reason": "completed", "schema_valid": True,
             "missed_steer": "late"}
    evt, _result, _silent = completion_event({"delegation_id": "d", "goal": "g"}, entry, "completed")
    assert evt["missed_steer"] == "late" and evt["summary"] == '{"a": 1}' and "missed_steer_beside" not in evt


def _notices(entry):
    """Both parent notices for one child entry: the single async event and a one-child batch."""
    from agent.completion_notices.rendering import _format_async_delegation
    from agent.subagents.background import completion_event
    single, _result, _silent = completion_event({"delegation_id": "d", "goal": "g", "dispatched_at": 1.0}, entry,
                                                entry["status"])
    batch = {"type": "async_delegation", "delegation_id": "d", "goals": ["g"], "is_batch": True,
             "results": [entry], "dispatched_at": 1.0, "completed_at": 2.0}
    return _format_async_delegation(single), _format_async_delegation(batch)


def _typed_late_steer_entry(text='{"city": "Berlin"}'):
    result = _finalized("text_response(finish_reason=stop)", api_calls=3, text=text)
    result["pending_steer"] = "use metric units"
    return _entry(result, _SchemaOutcome({}, True, [], 0))


def test_missed_steer_survives_redaction_that_revokes_the_schema_verdict():
    """Redaction rewrites the exact typed summary and clears ``schema_valid``; the steer was never added to that
    summary, so the notice must still show it — once."""
    from agent.subagents.redaction import redact_child_result
    from tests.tools.test_delegated_output_redaction import SECRET
    entry = redact_child_result(_typed_late_steer_entry(json.dumps({"key": SECRET})))

    assert entry["schema_valid"] is False and SECRET not in entry["summary"]
    assert "steer did not land" not in entry["summary"]
    for notice in _notices(entry):
        assert notice.count("steer did not land") == 1 and "use metric units" in notice


def test_missed_steer_survives_a_blocked_typed_child():
    entry = {**_typed_late_steer_entry(), "status": "blocked", "exit_reason": "blocked_by_effect_fence"}

    for notice in _notices(entry):
        assert notice.count("steer did not land") == 1 and "use metric units" in notice
        assert '{"city": "Berlin"}' in notice


@pytest.mark.parametrize("schema", [_SchemaOutcome(None, None, [], 0), _SchemaOutcome({}, False, ["bad"], 0)])
def test_missed_steer_stays_typed_and_is_rendered_once_for_any_schema_verdict(schema):
    result = _finalized("text_response(finish_reason=stop)", api_calls=3, text="plain answer")
    result["pending_steer"] = "use metric units"
    entry = _entry(result, schema)

    assert entry["summary"] == "plain answer" and entry["missed_steer"] == "use metric units"
    assert "missed_steer_beside" not in entry
    for notice in _notices(entry):
        assert notice.count("steer did not land") == 1 and "use metric units" in notice


def test_failure_path_steer_is_reported_once():
    from agent.subagents.child_run import _append_missed_steer
    entry = {"status": "failed", "summary": None, "error": "boom", "schema_valid": False}
    _append_missed_steer(entry, "use metric units")

    assert entry["error"] == "boom" and entry["missed_steer"] == "use metric units"
    for notice in _notices(entry):
        assert notice.count("use metric units") == 1


def test_completion_rendering_formats_the_note_without_the_child_runner():
    import subprocess
    import sys
    code = ("import sys, agent.completion_notices.rendering as r; "
            "assert r._missed_steer_lines({'missed_steer': 's', 'schema_valid': True}); "
            "assert 'agent.subagents.child_run' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
