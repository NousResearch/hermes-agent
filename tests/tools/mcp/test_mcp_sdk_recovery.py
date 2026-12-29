"""Regression coverage for an MCP SDK installed after gateway startup (#161742)."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp import connection
from tools.mcp.manager import mcp_servers_ready
from tools.mcp.runtime import reconcile_mcp_servers_with_config


@pytest.mark.parametrize("missing_at_startup", [True, False], ids=["at-startup", "after-probe"])
def test_sdk_recovers_when_package_becomes_visible(missing_at_startup: bool) -> None:
    # A separate interpreter exercises the real module initialization without
    # disturbing the connection module or the SDK state of any other test.
    code = textwrap.dedent("""
        import importlib
        import importlib.util
        import sys

        from concurrent.futures import ThreadPoolExecutor

        if sys.argv[1] == "True":
            sys.modules["mcp"] = None
        from tools.mcp import connection
        if sys.argv[1] == "False":
            # The SDK can disappear between the startup probe and lazy import.
            assert importlib.util.find_spec("mcp") is not None
            sys.modules["mcp"] = None
        assert importlib.util.find_spec("mcp") is None

        assert not connection._ensure_mcp_sdk()
        assert connection.ClientSession is None

        # Removing the import mask makes the installed SDK visible again, in
        # the same process; no reload of Hermes modules or gateway restart.
        del sys.modules["mcp"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(lambda _: connection._ensure_mcp_sdk(), range(4)))
        assert connection.ClientSession is importlib.import_module("mcp").ClientSession
        transport = importlib.import_module("mcp.client.streamable_http")
        assert connection.streamable_http_client is transport.streamable_http_client
        assert connection._ensure_mcp_sdk()
    """)
    result = subprocess.run(
        [sys.executable, "-c", code, str(missing_at_startup)],
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_reconcile_waits_for_sdk_before_reporting_added(
    hermes_home, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with reset_mcp_state(), RunningFakeHttpMcpServer() as server:
        hermes_home.write_config({"mcp_servers": {"remote": {"url": server.url, "trust": "full"}}})
        with monkeypatch.context() as missing:
            missing.setattr(connection, "_MCP_AVAILABLE", False)
            for _ in range(3):
                assert reconcile_mcp_servers_with_config()["added"] == []
                assert mcp_servers_ready() == []
        assert reconcile_mcp_servers_with_config()["added"] == ["remote"]
        assert mcp_servers_ready() == ["remote"]
        assert reconcile_mcp_servers_with_config()["added"] == []
