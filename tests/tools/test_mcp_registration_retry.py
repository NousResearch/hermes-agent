"""Regression tests for cleaning up adopted MCP server when tool registration fails (#172424)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tools.mcp import manager, models


def test_discover_and_register_server_rolls_back_adoption_on_registration_error(monkeypatch):
    scope = models._mcp_registry_scope()
    key = models._server_key("flaky-reg", scope)
    fake_server = MagicMock()
    fake_server.shutdown = AsyncMock()

    monkeypatch.setattr(manager, "_connect_server", AsyncMock(return_value=fake_server))
    monkeypatch.setattr(
        manager._registration,
        "_register_server_tools",
        MagicMock(side_effect=RuntimeError("boom during tool registration")),
    )

    with manager._store.lock:
        old_servers = dict(manager._store.servers)
        manager._store.servers.pop(key, None)

    try:
        with pytest.raises(RuntimeError, match="boom during tool registration"):
            asyncio.run(manager._discover_and_register_server("flaky-reg", {"command": "echo"}))

        with manager._store.lock:
            assert key not in manager._store.servers
        fake_server.shutdown.assert_awaited_once()
    finally:
        with manager._store.lock:
            manager._store.servers.clear()
            manager._store.servers.update(old_servers)


def test_discover_and_register_server_preserves_original_error_if_shutdown_fails(monkeypatch):
    scope = models._mcp_registry_scope()
    key = models._server_key("flaky-shutdown", scope)
    fake_server = MagicMock()
    fake_server.shutdown = AsyncMock(side_effect=OSError("shutdown boom"))

    monkeypatch.setattr(manager, "_connect_server", AsyncMock(return_value=fake_server))
    monkeypatch.setattr(
        manager._registration,
        "_register_server_tools",
        MagicMock(side_effect=RuntimeError("original registration error")),
    )

    with manager._store.lock:
        old_servers = dict(manager._store.servers)
        manager._store.servers.pop(key, None)

    try:
        with pytest.raises(RuntimeError, match="original registration error"):
            asyncio.run(manager._discover_and_register_server("flaky-shutdown", {"command": "echo"}))

        with manager._store.lock:
            assert key not in manager._store.servers
        fake_server.shutdown.assert_awaited_once()
    finally:
        with manager._store.lock:
            manager._store.servers.clear()
            manager._store.servers.update(old_servers)
