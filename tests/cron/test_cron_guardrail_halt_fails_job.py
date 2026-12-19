"""A cron run that the tool-loop guardrail halts is a failed run (#160062).

Cron is an unattended platform, so hard stops are on by default. The halted turn ends with
"send `continue`", which nobody can answer in a cron run, and its result carries
``failed=False`` / ``completed=True``: the scheduler recorded ``last_status: ok`` and
``failure_deliver`` never fired.
"""

import os
from pathlib import Path

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig
from cron.scheduler import _final_response_from_result, _summarize_cron_failure_for_delivery
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home


def _halted_cron_turn() -> tuple[dict, type]:
    """Run a cron turn that tries to read a series of missing files."""
    from run_agent import AIAgent

    home = Path(os.environ["HERMES_HOME"])
    # Identical retries only steer. The halt counts distinct failing arguments.
    limit = ToolCallGuardrailConfig().same_tool_failure_halt_after
    calls = [ToolCall("read_file", {"path": str(home / "missing" / f"report-{i}.txt")})
             for i in range(limit)]
    with FakeLLMServer([*calls, Text("never reached")]) as srv:
        write_hermes_home(home, srv.base_url)
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                        platform="cron", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=["file"])
        return agent.run_conversation("read the report"), AIAgent


def test_a_guardrail_halted_cron_run_fails_the_job_and_the_notice_names_the_tool():
    result, agent_cls = _halted_cron_turn()
    # The turn loop reports a controlled halt as completed.
    assert result["turn_exit_reason"] == "guardrail_halt"
    assert result["failed"] is False and result["completed"] is True

    with pytest.raises(RuntimeError) as raised:
        _final_response_from_result(result, "job1", "Morning brief", agent_cls)

    notice = _summarize_cron_failure_for_delivery(
        {"id": "job1", "name": "Morning brief"}, f"RuntimeError: {raised.value}")
    assert "read_file" in notice
    assert f"{result['guardrail']['count']} times" in notice
    assert "continue" not in notice  # nobody can answer the halt reply's prompt in a cron run


def test_guardrail_halt_without_tool_metadata_still_fails_the_job():
    result = {"turn_exit_reason": "guardrail_halt", "failed": False, "completed": True,
              "final_response": "Send `continue` to retry."}
    with pytest.raises(RuntimeError, match="guardrail"):
        _final_response_from_result(result, "job1", "Morning brief", object)


@pytest.mark.parametrize("guardrail, expected", [
    ({"code": "loop_web_search_cap", "tool_name": "web_search", "count": 50}, "loop_caps.max_web_searches"),
    ({"code": "same_tool_failure_halt", "tool_name": "check_quota", "count": 8}, "check_quota ran 8 times"),
])
def test_guardrail_stop_notice_reports_the_real_cause(guardrail, expected):
    result = {"turn_exit_reason": "guardrail_halt", "failed": False, "completed": True, "guardrail": guardrail}
    with pytest.raises(RuntimeError) as raised:
        _final_response_from_result(result, "job1", "Morning brief", object)

    notice = _summarize_cron_failure_for_delivery(
        {"id": "job1", "name": "Morning brief"}, f"RuntimeError: {raised.value}")
    assert expected in notice  # not "no progress" for a cap, not a billing notice for a tool name
