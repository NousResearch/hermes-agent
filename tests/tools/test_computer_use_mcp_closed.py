"""Only the MCP SDK's closed transport signal should trigger session recovery."""

from unittest.mock import Mock

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import CONNECTION_CLOSED

from tests.tools.test_computer_use import TestCuaDriverSessionReconnect as _Reconnect
from tools.computer_use.cua_backend_session import _CuaDriverSession


def test_reconnect_once_after_mcp_connection_closed():
    bridge = Mock()
    bridge.run.side_effect = [MCPError(code=CONNECTION_CLOSED, message="Connection closed"), {"ok": True}]
    session = _Reconnect()._make_session(bridge)

    assert session.call_tool("list_apps", {}) == {"ok": True}
    assert session._reconnect_log == ["stop", "start"]
    assert bridge.run.call_count == 2


@pytest.mark.parametrize(
    "code, message",
    [
        (-32602, "Invalid params"),
        (-32602, "Invalid params: connection closed"),
        (-32602, "Connection closed"),
        (-32000, "Server busy"),
        (-32000, "Connection closed by upstream"),
    ],
)
def test_unrelated_mcp_error_is_not_a_closed_session(code, message):
    assert not _CuaDriverSession._is_closed_session_error(MCPError(code=code, message=message))


def test_runtime_error_is_not_a_closed_session():
    assert not _CuaDriverSession._is_closed_session_error(RuntimeError("boom"))
