"""A reply made only of invisible code points is no reply: it takes the empty-response path."""
from unittest.mock import patch

from run_agent import AIAgent


def test_invisible_only_reply_is_no_reply():
    with (patch("tools.schemas.get_tool_definitions", return_value=[]),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    # A lone zero-width space passes str.strip() and was delivered as a blank message; whitespace
    # already counted as empty. Visible text with an invisible character beside it is a reply.
    assert agent._has_content_after_think_block("<think>quiet</think>\u200b\ufeff ") is False
    assert agent._has_content_after_think_block("ok\u200b") is True
