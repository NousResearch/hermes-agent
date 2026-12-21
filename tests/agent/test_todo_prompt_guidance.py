"""Task-list guidance appears in the system prompt only with the todo tool."""

from unittest.mock import MagicMock, patch

from agent.prompt_builder import TODO_GUIDANCE
from run_agent import AIAgent
from tools.todo_tool import TODO_SCHEMA


def _agent(*tool_names):
    defs = [
        {"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
        for n in tool_names
    ]
    with (
        patch("tools.schemas.get_tool_definitions", return_value=defs),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    return agent


def test_guidance_present_with_the_todo_tool_and_stable():
    agent = _agent("todo_list", "terminal")
    first = agent._build_system_prompt()
    assert TODO_GUIDANCE in first
    assert agent._build_system_prompt() == first


def test_guidance_absent_without_the_todo_tool():
    assert TODO_GUIDANCE not in _agent("terminal")._build_system_prompt()


def test_guidance_and_schema_teach_the_same_rules():
    """Both say: keep it current, and update beside real work, not alone."""
    desc = TODO_SCHEMA["description"]
    assert "op" in desc and "re-sending the list" in desc
    assert "beside your next real tool call" in desc
    assert "same response as your next tool call" in TODO_GUIDANCE
    assert "not a stopping point" in TODO_GUIDANCE
