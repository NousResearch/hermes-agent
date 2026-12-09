from tools.registry import ToolRegistry


def test_tool_arguments_streaming_is_opt_in_for_plugin_tool_entries():
    registry = ToolRegistry()
    registry.register("private_tool", "mcp-test", {"name": "private_tool"}, lambda: None)
    registry.register("board_tool", "mcp-test", {"name": "board_tool"}, lambda: None,
                      stream_arguments=True, owner_plugin_id="board_plugin")

    assert registry.get_entry("private_tool").stream_arguments is False
    assert registry.get_entry("board_tool").stream_arguments is True
    assert registry.get_entry("board_tool").owner_plugin_id == "board_plugin"
