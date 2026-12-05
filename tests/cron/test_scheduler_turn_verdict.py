"""A cron run whose every tool call was refused is booked as a failure (#135544)."""
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cron import scheduler as s

_TERMINAL_DENIED = json.dumps({"output": "", "exit_code": -1, "status": "blocked",
                               "error": "BLOCKED: Command flagged as dangerous"})
_TERMINAL_GUARD = json.dumps({"output": "", "exit_code": 1, "status": "blocked",
                              "error": "Blocked: skill 'x' is locked"})


def _tally(*outcomes):
    """Run each (name, blocked, dispatched, result) through the real middleware tally."""
    from agent import turn_tool_tally
    agent, result = SimpleNamespace(), {"final_response": "done", "completed": True}
    turn_tool_tally.reset(agent)
    for name, blocked, dispatched, body in outcomes:
        turn_tool_tally.track_attempt(lambda _a, **_k: SimpleNamespace(
            blocked=blocked, dispatched=dispatched, result=body))(agent, function_name=name)
    turn_tool_tally.export(agent, result)
    return result


@pytest.mark.parametrize("outcomes, answer, refused", [
    ([("terminal", True, False, "policy says no")], "done", True),
    ([("terminal", False, True, _TERMINAL_DENIED)], "done", True),
    ([("terminal", False, True, _TERMINAL_GUARD)], "done", True),
    ([("terminal", False, False, "cached result")], "done", False),
    ([("terminal", True, False, "no"), ("read_file", False, True, "ok")], "done", False),
    ([("terminal", False, True, json.dumps({"output": "", "exit_code": 1, "error": None}))], "done", False),
    ([("kanban_block", False, True, json.dumps({"status": "blocked", "ok": True}))], "done", False),
    ([("terminal", True, False, "no")], "[CRON_FAILURE]\nchild failed", False),
    ([], "hello", False),
])
def test_only_an_all_refused_turn_fails_the_run(outcomes, answer, refused):
    result = {**_tally(*outcomes), "final_response": answer}
    if refused:
        with pytest.raises(RuntimeError, match="Every tool call in this run was refused before it ran"):
            s._final_response_from_result(result, "job", "Job", MagicMock())
    else:
        assert s._final_response_from_result(result, "job", "Job", MagicMock()) == answer


def test_a_refused_run_keeps_its_token_usage_in_the_audit_row(tmp_path, monkeypatch, cron_owner):
    """The refusal verdict fails the run after the model answered; the tokens it spent stay booked."""
    import run_agent
    from cron.jobs import create_job

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    refused = {**_tally(("terminal", True, False, "policy says no")),
               "prompt_tokens": 23, "completion_tokens": 7, "total_tokens": 30}

    class Agent:
        def __init__(self, *args, **kwargs):
            pass

        def run_conversation(self, *args, **kwargs):
            return refused

    monkeypatch.setattr(run_agent, "AIAgent", Agent)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kwargs: {"provider": "openai", "api_key": "fixture"})
    ok, _output, _final, error = s.run_job(create_job(prompt="tidy the repo", schedule="0 8 * * *"))
    assert not ok and "Every tool call in this run was refused" in error
    row = json.loads(s._usage_audit_path().read_text(encoding="utf-8-sig").splitlines()[-1])
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (23, 7, 30)
    assert row["error"] == error


@pytest.mark.parametrize("extra, code", [
    ({"turn_exit_reason": "guardrail_halt",
      "guardrail": {"action": "halt", "code": "same_tool_failure_halt", "tool_name": "search_records"}},
     "same_tool_failure_halt"),
    ({"turn_exit_reason": "guardrail_halt"}, "guardrail"),
    # a loop cap is a `block` decision with no failing tool behind it
    ({"turn_exit_reason": "guardrail_halt",
      "guardrail": {"action": "block", "code": "loop_web_search_cap", "tool_name": "web_search"}},
     "loop_web_search_cap"),
    ({"guardrail": {"action": "halt", "code": "same_tool_failure_halt"}}, "same_tool_failure_halt"),
])
def test_a_guardrail_halt_fails_the_run_instead_of_being_its_report(extra, code):
    result = {"final_response": "I stopped retrying because ...", "completed": True, "failed": False, **extra}
    with pytest.raises(RuntimeError, match=code):
        s._final_response_from_result(result, "job", "Job", MagicMock())
