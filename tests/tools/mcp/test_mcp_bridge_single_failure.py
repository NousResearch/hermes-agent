"""Regression test for #50394.

A single failing stdio MCP server must not churn the whole MCP bridge.

Root cause: a server that fails to connect is never recorded in
``_servers`` (``start()`` raises before the ``_servers[name] = server``
line in ``_discover_and_register_server``). Without a post-failure
cooldown, every subsequent ``register_mcp_servers`` pass (one per agent
worker session) re-spawns the failing server from scratch -- a restart
storm that destabilises the healthy co-located servers. The fix arms a
per-server exponential backoff so a chronically failing server is retried
on a schedule, isolated from the rest of the bridge.
"""

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
from tools.mcp import models as _mcp_models
from unittest.mock import patch

import pytest

import tools.mcp.connection as mcp_mod
from tools.mcp import manager as _mcp_discovery
from tools.mcp import runtime as _mcp_lifecycle


@pytest.fixture(autouse=True)
def _reset_mcp_state():
    """Snapshot and restore the module-level MCP state around each test."""
    snapshot = (
        dict(_mcp_store.servers),
        set(_mcp_store.connecting),
        dict(_mcp_store.connect_errors),
        dict(_mcp_store.connect_retry_after),
        dict(_mcp_store.connect_failures),
    )
    _mcp_store.servers.clear()
    _mcp_store.connecting.clear()
    _mcp_store.connect_errors.clear()
    _mcp_store.connect_retry_after.clear()
    _mcp_store.connect_failures.clear()
    try:
        yield
    finally:
        (servers, connecting, errs, retry_after, failures) = snapshot
        _mcp_store.servers.clear(); _mcp_store.servers.update(servers)
        _mcp_store.connecting.clear(); _mcp_store.connecting.update(connecting)
        _mcp_store.connect_errors.clear(); _mcp_store.connect_errors.update(errs)
        _mcp_store.connect_retry_after.clear(); _mcp_store.connect_retry_after.update(retry_after)
        _mcp_store.connect_failures.clear(); _mcp_store.connect_failures.update(failures)


class TestConnectCooldownHelpers:
    def test_failure_arms_exponential_backoff(self):
        now = 1000.0
        with patch("tools.mcp.models.time.monotonic", return_value=now):
            _mcp_discovery._record_connect_failure("bad")
            d1 = _mcp_store.connect_retry_after["bad"]
            _mcp_discovery._record_connect_failure("bad")
            d2 = _mcp_store.connect_retry_after["bad"]
        assert d1 == now + _mcp_models._CONNECT_RETRY_BASE_BACKOFF_SEC
        assert d2 == now + _mcp_models._CONNECT_RETRY_BASE_BACKOFF_SEC * 2
        assert _mcp_store.connect_failures["bad"] == 2


@pytest.mark.skipif(not mcp_mod._MCP_AVAILABLE, reason="mcp SDK not installed")
class TestRegisterMcpServersIsolation:
    """register_mcp_servers must not re-spawn a server still in cooldown."""

    def _run_with_mocked_connect(self, attempts):
        async def fake_connect(name, config):
            attempts.append(name)
            if name == "bad":
                raise ConnectionError("exec: bad: not found")
            server = mcp_mod.MCPServerTask(name)
            server._registered_tool_names = []
            server._tools = []
            return server

        return patch("tools.mcp.manager._connect_server", side_effect=fake_connect)

    def test_failing_server_skipped_on_second_pass(self):
        attempts = []
        cfg = {
            "good": {"command": "good-cmd"},
            "bad": {"command": "bad-cmd"},
        }
        with self._run_with_mocked_connect(attempts), \
                patch("tools.mcp.handlers._register_server_tools", return_value=[]), \
                patch("tools.mcp.transport._filter_suspicious_mcp_servers", side_effect=lambda x: x):
            _mcp_discovery.register_mcp_servers(cfg)
            assert "good" in _mcp_store.servers
            assert "bad" not in _mcp_store.servers
            assert _mcp_discovery._connect_cooldown_active("bad") is True
            assert "bad" in attempts

            attempts.clear()
            _mcp_discovery.register_mcp_servers(cfg)
            assert "bad" not in attempts, (
                "failing server was re-spawned despite active cooldown -- "
                "restart storm not isolated (#50394)"
            )

    def test_cooldown_expiry_allows_retry(self):
        attempts = []
        cfg = {"bad": {"command": "bad-cmd"}}
        with self._run_with_mocked_connect(attempts), \
                patch("tools.mcp.handlers._register_server_tools", return_value=[]), \
                patch("tools.mcp.transport._filter_suspicious_mcp_servers", side_effect=lambda x: x):
            _mcp_discovery.register_mcp_servers(cfg)
            assert _mcp_discovery._connect_cooldown_active("bad") is True

            _mcp_store.connect_retry_after["bad"] = mcp_mod.time.monotonic() - 1
            attempts.clear()
            _mcp_discovery.register_mcp_servers(cfg)
            assert "bad" in attempts, "elapsed cooldown should permit a retry"


class TestShutdownClearsCooldownState:
    """shutdown_mcp_servers must drop cooldown state on EVERY path.

    A server that failed to connect is never recorded in ``_servers``, so
    the empty-``_servers`` fast path is the most common state in which
    stale cooldown entries exist. The original #50394 fix only cleared the
    maps inside the async ``_shutdown`` coroutine, which the fast path
    (and the loop-not-running path) never executes.
    """

    def test_fast_path_clears_cooldown_state(self):
        _mcp_discovery._record_connect_failure("bad")
        assert _mcp_store.connect_retry_after
        assert not _mcp_store.servers  # precondition: fast path taken

        with patch("tools.mcp.runtime._stop_mcp_loop"):
            _mcp_lifecycle.shutdown_mcp_servers()

        assert _mcp_store.connect_retry_after == {}
        assert _mcp_store.connect_failures == {}

    def test_loop_not_running_path_clears_cooldown_state(self):
        _mcp_discovery._record_connect_failure("bad")

        class _DeadServer:
            name = "dead"

            async def shutdown(self):  # pragma: no cover - never awaited
                pass

        _mcp_store.servers["dead"] = _DeadServer()  # type: ignore[assignment]
        # _mcp_loop is None in this test process, so the async _shutdown
        # coroutine is never scheduled; only the final sweep can clear.
        with patch("tools.mcp.runtime._stop_mcp_loop"):
            _mcp_lifecycle.shutdown_mcp_servers()

        assert _mcp_store.connect_retry_after == {}
        assert _mcp_store.connect_failures == {}
