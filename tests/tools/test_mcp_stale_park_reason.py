"""Regression tests for _not_connected ignoring stale _park_reason on live MCP sessions (#172431)."""

from types import SimpleNamespace

from tools.mcp import manager, models


def test_not_connected_ignores_stale_park_reason_when_session_is_live(monkeypatch):
    scope = models._mcp_registry_scope()
    key = models._server_key("oauth-srv", scope)
    live_server = SimpleNamespace(session=object(), _park_reason="auth_required")

    with manager._store.lock:
        old_servers = dict(manager._store.servers)
        old_errors = dict(manager._store.connect_errors)
        manager._store.servers[key] = live_server
        manager._store.connect_errors[key] = "previous connect error"
    try:
        assert manager._not_connected({"oauth-srv"}, scope) == set()
    finally:
        with manager._store.lock:
            manager._store.servers.clear()
            manager._store.servers.update(old_servers)
            manager._store.connect_errors.clear()
            manager._store.connect_errors.update(old_errors)


def test_not_connected_still_reports_parked_server_without_session():
    scope = models._mcp_registry_scope()
    key = models._server_key("dead-srv", scope)
    parked_server = SimpleNamespace(session=None, _park_reason="auth_required")

    with manager._store.lock:
        old_servers = dict(manager._store.servers)
        old_errors = dict(manager._store.connect_errors)
        manager._store.servers[key] = parked_server
        manager._store.connect_errors.pop(key, None)
    try:
        assert manager._not_connected({"dead-srv"}, scope) == {"dead-srv"}
    finally:
        with manager._store.lock:
            manager._store.servers.clear()
            manager._store.servers.update(old_servers)
            manager._store.connect_errors.clear()
            manager._store.connect_errors.update(old_errors)
