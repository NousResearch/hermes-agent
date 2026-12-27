"""MCP discovery must distinguish a version rejection from a legacy peer (#177187)."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import METHOD_NOT_FOUND, UNSUPPORTED_PROTOCOL_VERSION

from tools.mcp.connection import MCPServerTask


@pytest.mark.parametrize("protocol", ["auto", "modern"])
def test_discovery_preserves_version_rejection(protocol):
    task = MCPServerTask("version-probe")
    task._config = {"protocol": protocol}
    rejection = MCPError(
        UNSUPPORTED_PROTOCOL_VERSION,
        "No common version",
        {"supported": ["2099-01-01"], "requested": "2026-07-28"},
    )
    session = AsyncMock()
    session.discover.side_effect = rejection
    session.initialize.side_effect = MCPError(METHOD_NOT_FOUND, "Unexpected initialize")

    with pytest.raises(MCPError) as caught:
        asyncio.run(task._negotiate_session(session, 2))

    assert caught.value is rejection
    session.initialize.assert_not_awaited()


def test_unknown_discovery_method_still_uses_legacy_handshake():
    task = MCPServerTask("legacy")
    session = AsyncMock()
    session.discover.side_effect = MCPError(METHOD_NOT_FOUND, "Unknown method")

    assert asyncio.run(task._negotiate_session(session, 2)) is session.initialize.return_value
    session.initialize.assert_awaited_once_with()
