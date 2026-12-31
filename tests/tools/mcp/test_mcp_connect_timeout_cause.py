"""A server that never answers within ``connect_timeout`` fails as a timeout, not ``CancelledError``,
and a host that stays down warns once per failure streak instead of every cooldown retry."""

import asyncio
import logging

import pytest

from tools.mcp import manager as disc
from tools.mcp import transport as mcp_config
from tools.mcp.connection import MCPServerTask
from tools.mcp.models import get_runtime_store

store = get_runtime_store()


async def _never_ready(self, config):
    await asyncio.Event().wait()


@pytest.fixture
def unreachable(monkeypatch):
    async def no_scope():
        return None

    monkeypatch.setattr(MCPServerTask, "run", _never_ready)
    monkeypatch.setattr(disc, "_install_owner_secret_scope", no_scope)
    monkeypatch.setattr(mcp_config, "_require_rendered_remote", lambda name, cfg: cfg)
    monkeypatch.setattr(mcp_config, "_suspicious_mcp_issues", lambda name, cfg: [])
    yield {"pc": {"command": "/usr/bin/ssh", "connect_timeout": 0.05}}
    disc._clear_connect_failure("pc")
    store.connect_errors.pop(disc._server_key("pc"), None)


def _failures(caplog):
    return [r for r in caplog.records if "Failed to connect to MCP server 'pc'" in r.getMessage()]


def test_connect_timeout_is_reported_as_timeout(unreachable, caplog):
    caplog.set_level(logging.INFO, logger="tools.mcp")
    asyncio.run(disc._discover_all(unreachable))
    error = store.connect_errors[disc._server_key("pc")]
    assert "CancelledError" not in error
    assert "TimeoutError" in error


def test_repeat_failures_of_a_streak_log_at_info(unreachable, caplog):
    caplog.set_level(logging.INFO, logger="tools.mcp")
    for _ in range(3):
        asyncio.run(disc._discover_all(unreachable))
    assert [r.levelno for r in _failures(caplog)] == [logging.WARNING, logging.INFO, logging.INFO]

    disc._clear_connect_failure("pc")  # a successful connect or an explicit reload ends the streak
    asyncio.run(disc._discover_all(unreachable))
    assert _failures(caplog)[-1].levelno == logging.WARNING


def test_shutdown_after_start_timeout_completes():
    async def scenario():
        server = MCPServerTask("pc")
        server.run = _never_ready.__get__(server)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(server.start({}), timeout=0.05)
        await server.shutdown()
        return server

    server = asyncio.run(scenario())
    assert server._task.cancelled()


def test_shutdown_still_propagates_its_own_cancellation():
    async def scenario():
        server = MCPServerTask("pc")
        server._task = asyncio.ensure_future(_never_ready(server, {}))
        stopper = asyncio.ensure_future(server.shutdown())
        await server._reconnect_event.wait()  # shutdown() sets it just before it waits on the task
        stopper.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopper
        server._task.cancel()

    asyncio.run(scenario())
