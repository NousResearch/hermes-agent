"""reload.mcp must scope teardown, rediscovery, and session refresh to the requesting profile."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import hermes_constants
from agent import secret_scope
from agent import tool_snapshot as _mcp_agent
from tools.mcp import connection as mcp_tool
from tools.mcp import manager as _mcp_discovery
from tools.mcp import runtime as _mcp_loop
import tui_gateway.server as srv


def test_reload_mcp_scoped_to_requesting_profile_leaves_sibling_profile_untouched(monkeypatch, tmp_path):
    """Profile A invoking reload.mcp must tear down only Profile A's servers and leave Profile B live."""
    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()
    scope_a = hermes_constants.hermes_home_key(home_a)
    scope_b = hermes_constants.hermes_home_key(home_b)

    srv_a = SimpleNamespace(name="srv_a", session=object(), shutdown=AsyncMock())
    srv_b = SimpleNamespace(name="srv_b", session=object(), shutdown=AsyncMock())
    key_a = (scope_a, "srv_a")
    key_b = (scope_b, "srv_b")

    refreshed: list[str] = []
    discovered_homes: list[str] = []

    monkeypatch.setattr(_mcp_store, "servers", {key_a: srv_a, key_b: srv_b})
    monkeypatch.setattr(_mcp_store, "scope_keys", {key_a: scope_a, key_b: scope_b})
    monkeypatch.setattr(_mcp_store, "tool_scopes", {key_a: {scope_a}, key_b: {scope_b}})
    monkeypatch.setattr(_mcp_store, "adopted_identities", {})
    monkeypatch.setattr(_mcp_store, "connecting", set())
    monkeypatch.setattr(_mcp_store, "connect_errors", {})
    monkeypatch.setattr(_mcp_store, "orphaned_adopters", {})
    monkeypatch.setattr(_mcp_discovery, "discover_mcp_tools",
                        lambda: discovered_homes.append(hermes_constants.hermes_home_key()))
    monkeypatch.setattr(_mcp_agent, "refresh_agent_mcp_tools",
                        lambda agent, **_kw: refreshed.append(agent.name) or set())
    monkeypatch.setattr(_mcp_agent, "reprobe_tool_availability", lambda: None)
    monkeypatch.setattr(srv, "_compute_mcp_rev", lambda: "rev-a")
    monkeypatch.setattr(srv, "_emit", lambda *_a, **_k: True)
    monkeypatch.setattr(srv, "_session_info", lambda agent, session=None: {})
    monkeypatch.setattr(srv, "_mcp_reload_gen", 0)
    monkeypatch.setattr(srv, "_mcp_reload_loaded_rev", "")

    def _sess(name: str, home: str):
        return {
            "agent": SimpleNamespace(name=name),
            "history": [],
            "history_lock": threading.RLock(),
            "running": False,
            "profile_home": home,
        }

    monkeypatch.setattr(srv, "_sessions", {
        "sess-a": _sess("agent-A", str(home_a)),
        "sess-b": _sess("agent-B", str(home_b)),
    })

    _mcp_loop._ensure_mcp_loop()
    secret_scope.set_multiplex_active(True)
    try:
        resp = srv._methods["reload.mcp"](1, {"session_id": "sess-a", "confirm": True})
    finally:
        secret_scope.set_multiplex_active(False)
        _mcp_loop._stop_mcp_loop()

    assert resp["result"]["status"] == "reloaded"
    srv_a.shutdown.assert_awaited_once()
    assert key_a not in _mcp_store.servers
    srv_b.shutdown.assert_not_awaited()
    assert _mcp_store.servers.get(key_b) is srv_b
    assert refreshed == ["agent-A"]
