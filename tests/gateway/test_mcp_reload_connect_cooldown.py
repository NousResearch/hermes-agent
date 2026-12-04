"""Explicit MCP reload retries a recovered server without waiting for backoff (#160034)."""

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
from tools.mcp import models as _mcp_models
import asyncio
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
# ``watcher``: the TUI config watcher names ``rev`` and re-polls a refusal on its own timer, so
# clearing the backoff for it would retry a down server every few seconds instead of 30-600 s.
@pytest.mark.parametrize("surface, expected", [
    ("desktop", ["recovered"]), ("chat", ["recovered"]), ("watcher", [])])
async def test_explicit_reload_retries_only_the_requesting_profiles_enabled_servers(
        monkeypatch, surface, expected):
    from gateway import session_ancillary
    from tests.gateway.test_mcp_reload_refreshes_cached_agents import (
        _make_event,
        _make_runner_with_cached_agents,
    )
    from tools.mcp import connection as core
    from tools.mcp import transport as config
    from tools.mcp import manager as discovery

    monkeypatch.setattr(_mcp_models, "_mcp_registry_scope", lambda: "requester")
    monkeypatch.setattr(config, "_load_mcp_config", lambda: {
        "recovered": {"url": "http://127.0.0.1:9/mcp"},
        "disabled": {"url": "http://127.0.0.1:9/mcp", "enabled": False},
    })
    for name in ("servers", "scope_keys", "connect_errors",
                 "connect_failures", "connect_retry_after",
                 "lazy_configs", "tool_scopes"):
        monkeypatch.setattr(_mcp_store, name, {})
    monkeypatch.setattr(_mcp_store, "connecting", set())
    monkeypatch.setattr(_mcp_store, "parallel_safe", set())
    discovery._note_connect_failure("recovered", RuntimeError("offline"))
    discovery._note_connect_failure("disabled", RuntimeError("disabled"))
    other_key = ("other", "recovered")
    _mcp_store.connect_failures[other_key] = 5
    _mcp_store.connect_retry_after[other_key] = float("inf")
    attempts = []

    def discover():
        selected = discovery._select_new_servers(config._load_mcp_config())
        attempts.extend(selected)
        # A failed explicit attempt must re-arm automatic backoff.
        for name in selected:
            _mcp_store.connecting.discard(("requester", name))
            discovery._note_connect_failure(name, RuntimeError("still offline"))
        return []

    monkeypatch.setattr(discovery, "discover_mcp_tools", discover)
    runner = _make_runner_with_cached_agents(num_agents=0)
    runner._mcp_reload_refresh_cached_agents = lambda *args: None
    if surface in ("desktop", "watcher"):
        async def no_session(*args):
            return None

        monkeypatch.setattr(session_ancillary, "_commit_session_mcp", no_session)
        monkeypatch.setattr("gateway.session_authorities.served_profile_name", lambda _: "default")
        connection = SimpleNamespace(
            actor=SimpleNamespace(capabilities={"session:control"}),
            authority=SimpleNamespace(runner=runner, profile_id="requester"),
        )
        from gateway.session_authority import AuthorityRefusal
        with pytest.raises(AuthorityRefusal, match="mcp_servers_unavailable"):
            params = {"confirm": True, **({"rev": "1"} if surface == "watcher" else {})}
            await session_ancillary.reload_mcp(connection, None, params)
    else:
        async def execute(fn):
            return await asyncio.to_thread(fn)

        runner._run_in_executor_with_context = execute
        monkeypatch.setattr("tools.mcp.runtime.shutdown_mcp_servers", lambda **kwargs: None)
        monkeypatch.setattr("agent.tool_snapshot.reprobe_tool_availability", lambda: None)
        await runner._execute_mcp_reload(_make_event())

    assert attempts == expected
    assert discovery._connect_cooldown_active("recovered")
    assert discovery._connect_cooldown_active("disabled")
    assert _mcp_store.connect_failures[other_key] == 5
    assert _mcp_store.connect_retry_after[other_key] == float("inf")
    assert discovery.reconcile_mcp_servers_with_config()["added"] == []
    assert attempts == expected, "automatic reconcile must keep honoring the new backoff"
