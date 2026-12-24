"""A deferred call may fail validation before the dispatcher sees it."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from agent import tool_executor as executor
from tools import schemas


@pytest.mark.parametrize("case", ["scope", "schema", "ordinary"])
def test_executor_transforms_only_blocked_bridge_results(case):
    agent = SimpleNamespace(session_id="bridge-session")
    name, args, reason = "read_file", {}, "outside scope"
    if case != "ordinary":
        schemas.get_tool_definitions(quiet_mode=True, skip_tool_search_assembly=True)
        request = {"calls": [{"name": "cronjob_manage", "arguments": {"__bogus__": 1}}]}
        scope = {"cronjob_manage"} if case == "schema" else set()
        with patch.object(executor, "_tool_search_scoped_names", return_value=scope):
            name, args, reason = executor._unwrap_tool_search_call(agent, "tool_call", request)
        assert name == "tool_call" and reason
        if case == "schema":
            assert "parameters" in json.loads(reason)

    execute = Mock()
    with (
        patch.object(executor, "_emit_terminal_post_tool_call") as post,
        patch("hermes_cli.lifecycle.has_hook", lambda hook: hook == "transform_tool_result"),
        patch("hermes_cli.lifecycle.invoke_hook", return_value=["replacement"]) as invoke,
    ):
        managed = executor._run_agent_tool_execution_middleware(
            agent, function_name=name, function_args=args, effective_task_id="task",
            tool_call_id="bridge-id", execute=execute, scope_block=reason,
        )
    execute.assert_not_called()
    assert managed.blocked and not managed.dispatched
    post.assert_called_once()
    raw = post.call_args.kwargs["result"]
    assert json.loads(raw)["error"] == reason
    transforms = [c for c in invoke.call_args_list if c.args[0] == "transform_tool_result"]
    if case == "ordinary":
        assert not transforms and managed.result == raw
    else:
        assert managed.result == "replacement"
        transform, = transforms
        assert transform.kwargs["result"] == raw
        assert transform.kwargs["tool_name"] == "tool_call"
        assert transform.kwargs["tool_call_id"] == "bridge-id"
