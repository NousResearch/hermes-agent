"""MCP App views must receive RPC errors for failed tool calls and resource reads."""

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tui_gateway.methods_mcp_apps import _call_app_tool, _read, _Refusal, _server


def test_app_handler_failures_preserve_the_error_despite_extra_diagnostic_fields(hermes_home) -> None:
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"fake": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        view = {"server": "fake", "tool": "show_item"}
        uri = "ui://fake/item.html"
        assert _read(view, _server(view), uri)["contents"]

        srv.faults.fail_next_tool_call_with_404 = True
        with pytest.raises(_Refusal) as expired:
            _call_app_tool(view, "write_item", {"item_id": "abc"})
        assert expired.value.args[0] == 5034 and "UNKNOWN" in expired.value.args[1]

        srv.faults.require_bearer = "access-required"
        with pytest.raises(_Refusal) as signin:
            _read(view, _server(view), uri)
        assert signin.value.args[0] == 5034 and "sign-in" in signin.value.args[1]
