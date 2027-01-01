"""A background command that fails right after "started" is told to the turn that started it, exactly once."""
import json
from unittest.mock import patch

import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall


@pytest.mark.parametrize("next_step", ["another tool call", "already answering"])
def test_the_running_turn_learns_of_a_failed_start_without_asking(next_step):
    from run_agent import AIAgent
    from terminal_backends.process_registry import process_registry

    def settle():  # the model is slower than the command: the failure is known when its reply lands
        for session in [*process_registry._running.values(), *process_registry._finished.values()]:
            if "port in use" in session.command:
                session._completion_event.wait(20)

    def reply(request):
        turns = sum(m["role"] == "assistant" for m in request["body"]["messages"])
        if turns == 0:
            return ToolCall("terminal", {"command": "sleep 0.3; echo port in use; exit 3", "background": True})
        settle()
        if turns == 1 and next_step == "another tool call":
            return ToolCall("terminal", {"command": "true"})
        return Text("the server is running" if turns == 1 else "it failed: port in use")

    with FakeLLMServer(reply) as server, patch("tools.schemas.check_toolset_requirements", return_value={}):
        agent = AIAgent(api_key="k", base_url=server.base_url, model="m1", provider="custom", quiet_mode=True,
                        enabled_toolsets=["terminal"], skip_context_files=True, skip_memory=True)
        try:
            result = agent.run_conversation("start the server")
        finally:
            agent.close()
    sent = [r["messages"] for r in server.main_requests()]
    told = [m for m in sent[-1] if m["role"] == "user" and "exit code 3" in json.dumps(m)]
    assert len(told) == 1 and "port in use" in json.dumps(told), sent[-1]
    assert result["final_response"] == "it failed: port in use" and len(sent) == 3
    assert sent[1] == sent[2][:len(sent[1])]  # appended only: the cached prefix stays
