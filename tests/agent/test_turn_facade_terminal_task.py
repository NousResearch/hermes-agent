"""The real turn facade owns the terminal task binding for the loop's lifetime."""

import pytest

from terminal_backends.terminal_scope import bind_terminal_task, bound_terminal_task
from tests.agent.test_cross_process_turn_lease import _DB, _agent_with_db


@pytest.mark.parametrize("loop_raises", [False, True])
def test_turn_binds_terminal_task_and_restores_outer_binding(monkeypatch, loop_raises):
    agent = _agent_with_db(_DB(), session_id="durable-session")

    def loop(*args, **kwargs):
        assert bound_terminal_task() == "tool-task"
        if loop_raises:
            raise RuntimeError("conversation loop failed")
        return {"final_response": "ok", "messages": [], "failed": False}

    monkeypatch.setattr("agent.conversation_loop.run_conversation", loop)
    monkeypatch.setattr("agent.relay_cwd.resolve_relay_scope_cwds", lambda *_: ("", ""))

    with bind_terminal_task("outer-task"):
        if loop_raises:
            with pytest.raises(RuntimeError, match="conversation loop failed"):
                agent.run_conversation("hello", task_id="tool-task", conversation_history=[])
        else:
            result = agent.run_conversation("hello", task_id="tool-task", conversation_history=[])
            assert result["final_response"] == "ok"
        assert bound_terminal_task() == "outer-task"
    assert bound_terminal_task() is None
