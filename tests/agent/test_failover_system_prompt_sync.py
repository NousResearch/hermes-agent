"""A failover that only arms ``restart_with_rebuilt_messages`` must re-sync the system prompt.

``try_activate_fallback`` rewrites the ``Model:``/``Provider:`` identity on the cached system
prompt (``agent/chat_completion_helpers.py::rewrite_prompt_model_identity``), but the turn
loop carries ``active_system_prompt`` as a local and rebuilds each request from it
(``turn_context.build_api_messages``). A path that arms the restart flag without also
re-syncing that local (the content-filter stream stall) therefore re-issues the fallback
request describing the provider that just failed.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_constants import FINISH_REASON_LENGTH, PARTIAL_STREAM_STUB_ID


@pytest.fixture()
def loop_agent():
    """AIAgent with a mocked OpenAI client (same fixture shape as the sibling stream tests)."""
    from run_agent import AIAgent
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            model="primary/model",
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        a.client = MagicMock()
        a._cached_system_prompt = "You are helpful.\nModel: primary/model\nProvider: openrouter"
        a._use_prompt_caching = False
        a.compression_enabled = False
        a.save_trajectories = False
        return a


def _system_content(call) -> str:
    msgs = call.kwargs.get("messages") or call.args[0].get("messages")
    return next(m for m in msgs if m.get("role") == "system")["content"]


def test_content_filter_failover_rebuilds_the_request_with_the_new_identity(loop_agent):
    from agent.chat_completion_helpers import rewrite_prompt_model_identity
    from tests.agent.test_run_agent import _mock_assistant_msg, _mock_response

    filter_stub = SimpleNamespace(
        id=PARTIAL_STREAM_STUB_ID,
        model="primary/model",
        choices=[SimpleNamespace(
            index=0,
            message=_mock_assistant_msg(content="Writing the file..."),
            finish_reason=FINISH_REASON_LENGTH,
        )],
        usage=None,
        _dropped_tool_names=["write_file"],
        _content_filter_terminated=True,
    )
    recovery = _mock_response(content="Done on the fallback provider.", finish_reason="stop")
    loop_agent.client.chat.completions.create.side_effect = [filter_stub, recovery]
    loop_agent._fallback_chain = [{"provider": "openrouter", "model": "fallback/model"}]
    loop_agent._fallback_index = 0

    def _fake_activate(reason=None):
        # The real try_activate_fallback() swaps the route and rewrites the cached prompt's
        # identity; only that side effect matters here (no real provider is contacted).
        loop_agent.model = "fallback/model"
        rewrite_prompt_model_identity(loop_agent, "fallback/model", loop_agent.provider)
        loop_agent._fallback_index = len(loop_agent._fallback_chain)
        return True

    with (
        patch.object(loop_agent, "_persist_session"),
        patch.object(loop_agent, "_save_trajectory"),
        patch.object(loop_agent, "_cleanup_task_resources"),
        patch.object(loop_agent, "_try_activate_fallback", side_effect=_fake_activate),
    ):
        result = loop_agent.run_conversation("write me a long file")

    calls = loop_agent.client.chat.completions.create.call_args_list
    assert len(calls) == 2, "the tagged stall must escalate to the fallback and re-issue once"
    # ``_sync_failover_system_message`` rewrites api_messages[0] in place, so the FIRST call's
    # recorded kwargs now show the new identity too; only the fallback request is judged.
    assert "Model: fallback/model" in _system_content(calls[1]), (
        "the fallback request still describes the primary provider that just failed"
    )
    assert "Model: primary/model" not in _system_content(calls[1])
    assert result["final_response"] == "Done on the fallback provider."
