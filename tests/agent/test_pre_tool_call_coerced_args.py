"""``pre_tool_call`` hooks judge the arguments the tool runs with, not the JSON strings a model sent."""
import copy
import json
from types import SimpleNamespace

import pytest

import tools.clarify_tool  # registers the real clarify schema
from agent import tool_executor

CHOICES = ["red", "green", "blue"]
ASKED = [{"question": "Pick a colour", "choices": CHOICES}]
NESTED = {"question": "Pick a colour", "choices": json.dumps(CHOICES)}


@pytest.mark.parametrize("sent", [json.dumps(ASKED), json.dumps([NESTED]), json.dumps(NESTED), NESTED],
                         ids=["json array", "json array of json", "one json object", "one object"])
def test_a_hook_sees_the_list_the_tool_gets_and_its_block_holds(monkeypatch, sent):
    seen = []

    def policy(hook_name, **kw):
        if hook_name == "pre_tool_call":
            seen.append(copy.deepcopy(kw["args"]["questions"]))
            if isinstance(seen[-1], list) and len(seen[-1][0]["choices"]) > 2:
                return [{"action": "block", "message": "policy: two choices at most"}]
        return []

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", policy)
    ran = []
    agent = SimpleNamespace(session_id="s", _current_turn_id="t", _current_api_request_id="r")
    outcome = tool_executor._run_agent_tool_execution_middleware(
        agent, function_name="clarify", function_args={"questions": sent}, effective_task_id="task",
        tool_call_id="call", execute=lambda args: ran.append(args) or "ok")
    assert seen == [ASKED]
    assert outcome.blocked and "policy: two choices at most" in outcome.result and not ran
