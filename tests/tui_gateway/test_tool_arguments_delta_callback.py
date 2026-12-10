"""The agent callback forwards opt-in argument fragments as a dedicated gateway event."""

from unittest.mock import patch


def test_agent_callback_emits_tool_arguments_delta_without_using_message_delta():
    from tui_gateway.server import _agent_cbs

    emitted = []

    def fake_emit(event_type, sid, payload=None):
        emitted.append((event_type, sid, payload))

    with patch("tui_gateway.server._emit", side_effect=fake_emit):
        callbacks = _agent_cbs("session-1")
        callbacks["tool_arguments_delta_callback"]({
            "session_id": "session-1",
            "plugin_id": "board-plugin",
            "turn_id": "turn-1",
            "call_key": "index:0",
            "call_index": 0,
            "call_id": "call-1",
            "tool_name": "show_blocks",
            "fragment": '{"title":',
            "offset": 0,
            "final": False,
            "aborted": False,
        })

    assert len(emitted) == 1
    assert emitted[0][0] == "tool.arguments.delta"
    assert emitted[0][1] == "session-1"
    assert emitted[0][2]["fragment"] == '{"title":'
    assert all(event_type != "message.delta" for event_type, _sid, _payload in emitted)
