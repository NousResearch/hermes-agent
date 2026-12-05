"""A successful call of a ``delivers_reply`` MCP tool marks the turn as answered.

The gateway reads ``reply_delivered_by_tool`` off the turn result to let a following bare silence
marker stand (tests/gateway/test_silence_after_reply_tool.py). Only a successful, opted-in call
counts: an errored call, or a tool from a server without the opt-in, leaves the flag unset.
"""

from unittest.mock import patch

import pytest

from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call
from tools.mcp.models import get_runtime_store

agent = _base.agent
_mock_plugin_discovery = _base._mock_plugin_discovery

TOOL = "mcp__support__post"


@pytest.fixture
def reply_server():
    store = get_runtime_store()
    with store.lock:
        store.tool_server_names[TOOL] = "support"
        store.reply_delivering.add("support")
    yield store
    with store.lock:
        store.reply_delivering.discard("support")
        store.tool_server_names.pop(TOOL, None)


@pytest.mark.parametrize("result,opted_in,expected", [
    ('{"ok": true, "ts": "1.2"}', True, True),
    ('{"error": "channel_not_found"}', True, False),
    ('{"ok": true, "ts": "1.2"}', False, False),
])
def test_reply_tool_call_marks_the_turn(agent, reply_server, result, opted_in, expected):
    if not opted_in:
        with reply_server.lock:
            reply_server.reply_delivering.discard("support")
    agent._reply_delivered_by_tool = False
    agent.valid_tool_names.add(TOOL)
    tc = _mock_tool_call(name=TOOL, arguments='{"text": "done"}', call_id="c1")
    with patch("tools.calls.handle_function_call", return_value=result):
        agent._execute_tool_calls(_mock_assistant_msg(content="", tool_calls=[tc]), [], "task-1")
    assert agent._reply_delivered_by_tool is expected


def test_flag_resets_each_turn():
    from agent.turn_context import _PER_TURN_RESET_STATE
    assert ("_reply_delivered_by_tool", False) in _PER_TURN_RESET_STATE
