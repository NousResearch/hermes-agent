"""An MCP SDK that cannot be imported is named in every read failure, never a bare "configured".

Discovery returns before any connect when the SDK import fails, so the server stays ``configured``
with no spawn and (before this contract) nothing in the logs: ``hermes connectors call --mcp`` and the
awareness watcher reported "did not connect (configured)" with no way to tell why.
"""

from __future__ import annotations

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp import connection


@pytest.fixture(autouse=True)
def _broken_sdk(hermes_home, monkeypatch):
    hermes_home.write_config({"mcp_servers": {"mailfeed": stdio_server_config()}})

    def missing_dependency(name):
        raise ModuleNotFoundError("No module named 'httpx_sse'", name="httpx_sse")

    with reset_mcp_state():
        monkeypatch.setattr(connection, "_import_with_deadlock_retry", missing_dependency)
        monkeypatch.setattr(connection, "_MCP_AVAILABLE", True)
        monkeypatch.setattr(connection, "_MCP_SDK_IMPORT_ATTEMPTED", False)
        monkeypatch.setattr(connection, "_MCP_SDK_IMPORT_ERROR", None)
        yield


def test_connectors_call_names_the_sdk_import_error():
    from tools.connectors import ConnectorReadError, ReadRequest, connector_read

    request = ReadRequest.parse({"app": "mailfeed", "tool": "GMAIL_GET_PROFILE", "arguments": {}, "mcp": True})
    with pytest.raises(ConnectorReadError) as raised:
        connector_read(request, connect_mcp=True)
    assert "MCP SDK cannot be imported" in str(raised.value) and "httpx_sse" in str(raised.value)


def test_the_mcp_watcher_names_the_sdk_import_error():
    from awareness import pull

    with pytest.raises(pull.WatcherBroken) as raised:
        pull._mcp_definition("mailfeed")
    assert "MCP SDK cannot be imported" in str(raised.value) and "httpx_sse" in str(raised.value)
