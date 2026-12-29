"""Invariant: a child's entry names the reason its own turn recorded. Only an iteration-budget stop is
``max_iterations``/``truncated``; any other unfinished turn is ``incomplete``, keeps its ``failure_reason`` and
tells the parent the work may be unfinished."""
from types import SimpleNamespace

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.resumable import ON_FIX, classify
from tests.agent.test_turn_finalizer_iteration_limit_exit import _LimitAgent, _finalize

RESTART_LIMITS = ("redirect_restart_limit_exceeded", "rebuilt_restart_limit_exceeded")


def _entry(result, schema=_SchemaOutcome(None, None, [], 0)):
    child = SimpleNamespace(model="m", session_id=None, session_estimated_cost_usd=0.0, session_prompt_tokens=1,
                            session_completion_tokens=1, _delegate_role="leaf")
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
