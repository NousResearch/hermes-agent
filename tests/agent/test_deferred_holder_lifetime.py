"""A completed summary must not strand a tool turn in the gateway's busy state."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from agent.compaction.persistence.locks import DeferredSession, deferred_session
from tests.agent.test_413_compression import _make_413_error, _mock_response, _new_test_agent


def _tool_response(i: int):
    """A scripted chat-completion response that asks for one ``web_search`` call."""
    call = SimpleNamespace(
        id=f"call_{i}", type="function", function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'),
    )
    msg = SimpleNamespace(content=None, reasoning_content=None, reasoning=None, tool_calls=[call])
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def test_holder_finishes_during_tool_before_overflow_recovery():
    agent = _new_test_agent()
    agent.session_id = "tool-turn"
    agent.max_tokens = 19_700
    agent.context_compressor.context_length = 20_000
    agent.context_compressor.threshold_tokens = 19_000
    create = agent.client.chat.completions.create
    create.side_effect = [_tool_response(1), _make_413_error(), _mock_response(content="recovered")]
    running = Event()
    running.set()

    def finish_holder(*args, **kwargs):
        running.clear()
        return "large tool result " * 2500

    marker = DeferredSession(agent.session_id, "first-holder", running.is_set)
    token = deferred_session.set(marker)
    try:
        with (
            patch("tools.calls.handle_function_call", side_effect=finish_holder) as tool,
            patch.object(agent, "_compress_context", return_value=(
                [{"role": "user", "content": "hello"}], "compressed prompt",
            )) as compress,
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("hello")
        from agent.chat_completion_helpers import estimate_request_context_tokens
        tool.assert_called_once()
        assert len(create.call_args_list) == 3
        second = create.call_args_list[1].kwargs
        assert estimate_request_context_tokens(second) + second["max_tokens"] > 20_000
        assert not result.get("compression_deferred")
        compress.assert_called_once()
        assert result["completed"] and result["final_response"] == "recovered"
    finally:
        deferred_session.reset(token)
