"""Regression tests for idempotent MCP enable and reconcile recovery.

When a remote MCP server flaps long enough to exhaust reconnect retries, ``MCPServerTask._park``
deregisters its tools while keeping the task object inside ``MCPRuntimeStore.servers``.
Re-enabling the server alone (via ``manage_connections(action="enable")``,
``PUT /api/mcp/servers/{name}/enabled``, or ``reconcile_mcp_servers_with_config()``) should tear
down unhealthy/wedged/tool-less cached entries and wake parked servers rather than requiring a
manual ``disable`` + ``enable`` cycle.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock


def test_recover_enabled_mcp_server_tears_down_parked_and_toolless_entries_and_clears_cooldowns(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from agent import tool_snapshot
    from tools.mcp import models as mcp_models
    from tools.mcp import runtime as mcp_runtime

    store = mcp_models.get_runtime_store()
    torn_down: list[dict] = []
    reprobed: list[int] = []

    def _fake_shutdown(**kw):
        torn_down.append(kw)
        with store.lock:
            for name in kw.get("names") or ():
                store.servers.pop(name, None)

    monkeypatch.setattr(mcp_runtime, "shutdown_mcp_servers", _fake_shutdown)
    monkeypatch.setattr(tool_snapshot, "reprobe_tool_availability", lambda: reprobed.append(1))

    parked = SimpleNamespace(
        name="remote",
        session=None,
        _was_parked=True,
        _registered_tool_names=[],
        _task=SimpleNamespace(done=lambda: False),
        _advertises_tools=lambda: True,
    )
    healthy = SimpleNamespace(
        name="healthy",
        session=object(),
        _was_parked=False,
        _registered_tool_names=["healthy__ping"],
        _task=SimpleNamespace(done=lambda: False),
        _advertises_tools=lambda: True,
    )
    stale_session = SimpleNamespace(
        name="halfopen",
        session=object(),
        _was_parked=False,
        _registered_tool_names=[],
        _task=SimpleNamespace(done=lambda: False),
        _advertises_tools=lambda: True,
    )

    with store.lock:
        for srv in (parked, healthy, stale_session):
            store.servers[srv.name] = srv
            store.scope_keys[srv.name] = None
        store.connect_retry_after["remote"] = 9e18
        store.connect_errors["remote"] = "previous flap"

    try:
        assert mcp_runtime.recover_enabled_mcp_server("remote") is True
        assert "remote" not in store.connect_retry_after
        assert "remote" not in store.connect_errors
        assert torn_down == [{"scope": None, "names": {"remote"}}]
        assert len(reprobed) == 1
        assert mcp_runtime.recover_enabled_mcp_server("remote") is False, "second enable must be a no-op"
        assert len(torn_down) == 1

        assert mcp_runtime.recover_enabled_mcp_server("healthy") is False
        assert len(torn_down) == 1, "healthy server with tools must not be bounced"

        assert mcp_runtime.recover_enabled_mcp_server("halfopen") is True
        assert torn_down[-1] == {"scope": None, "names": {"halfopen"}}
        assert len(reprobed) == 2
    finally:
        with store.lock:
            for name in ("remote", "healthy", "halfopen"):
                store.servers.pop(name, None)
                store.scope_keys.pop(name, None)
                store.connect_retry_after.pop(name, None)
                store.connect_errors.pop(name, None)


def test_reconcile_tears_down_wedged_task_and_wakes_parked_server(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import manager as mcp_manager
    from tools.mcp import models as mcp_models
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp import transport as mcp_transport

    store = mcp_models.get_runtime_store()
    monkeypatch.setattr(
        mcp_transport,
        "_load_mcp_config",
        lambda: {
            "wedged": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
            "parked": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
        },
    )
    torn_down: list[dict] = []
    woken: list[str] = []
    discovered: list[int] = []

    def _fake_shutdown(**kw):
        torn_down.append(kw)
        with store.lock:
            for name in kw.get("names") or ():
                store.servers.pop(name, None)

    monkeypatch.setattr(mcp_runtime, "shutdown_mcp_servers", _fake_shutdown)
    monkeypatch.setattr(mcp_runtime, "_signal_reconnect", lambda srv: woken.append(srv.name) or True)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", lambda *a, **k: discovered.append(1) or [])
    monkeypatch.setattr(mcp_manager, "_connect_cooldown_active", lambda _name: False)

    wedged = SimpleNamespace(
        name="wedged",
        session=None,
        _was_parked=True,
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: True),
    )
    parked = SimpleNamespace(
        name="parked",
        session=None,
        _was_parked=True,
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: False),
    )

    with store.lock:
        for srv in (wedged, parked):
            store.servers[srv.name] = srv
            store.scope_keys[srv.name] = None
    try:
        res = mcp_runtime.reconcile_mcp_servers_with_config()
        assert torn_down == [{"scope": None, "names": {"wedged"}}]
        assert res["added"] == ["wedged"]
        assert discovered == [1]
        assert woken == ["parked"]
    finally:
        with store.lock:
            for name in ("wedged", "parked"):
                store.servers.pop(name, None)
                store.scope_keys.pop(name, None)


def test_reconcile_does_not_loop_on_still_down_parked_server(monkeypatch, tmp_path):
    """Periodic 60s reconcile ticks wake a freshly parked peer once, then respect park backoff."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import manager as mcp_manager
    from tools.mcp import models as mcp_models
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp import transport as mcp_transport

    store = mcp_models.get_runtime_store()
    monkeypatch.setattr(
        mcp_transport,
        "_load_mcp_config",
        lambda: {
            "down": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
            "quiet": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
        },
    )
    woken: list[str] = []
    monkeypatch.setattr(mcp_runtime, "_signal_reconnect", lambda srv: woken.append(srv.name) or True)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", lambda *a, **k: [])
    monkeypatch.setattr(mcp_manager, "_connect_cooldown_active", lambda _name: False)

    down = SimpleNamespace(
        name="down",
        session=None,
        _was_parked=True,
        _park_quiet=False,
        _parked_probe_failures=0,
        _auth_park=None,
        _header_auth_park=None,
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: False),
    )
    quiet = SimpleNamespace(
        name="quiet",
        session=None,
        _was_parked=True,
        _park_quiet=True,
        _parked_probe_failures=0,
        _auth_park=None,
        _header_auth_park=None,
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: False),
    )

    with store.lock:
        for srv in (down, quiet):
            store.servers[srv.name] = srv
            store.scope_keys[srv.name] = None
    try:
        mcp_runtime.reconcile_mcp_servers_with_config()
        assert woken == ["down"], "freshly parked peer wakes once; quiet park does not wake"

        # Simulate `_park()` recording the failed revival probe and re-parking.
        down._parked_probe_failures = 1
        mcp_runtime.reconcile_mcp_servers_with_config()
        assert woken == ["down"], "second reconcile tick must not wake a still-down parked peer"
    finally:
        with store.lock:
            for name in ("down", "quiet"):
                store.servers.pop(name, None)
                store.scope_keys.pop(name, None)


def test_reconcile_does_not_wake_401_or_oauth_parked_server_when_credentials_unchanged(
    monkeypatch, tmp_path
):
    """401 header-auth and OAuth-parked servers stay parked across reconcile ticks until credentials change."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import manager as mcp_manager
    from tools.mcp import models as mcp_models
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp import transport as mcp_transport

    store = mcp_models.get_runtime_store()
    monkeypatch.setattr(
        mcp_transport,
        "_load_mcp_config",
        lambda: {
            "header401": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
            "oauth401": {"url": "http://127.0.0.1:9/mcp", "enabled": True},
        },
    )
    woken: list[str] = []
    monkeypatch.setattr(mcp_runtime, "_signal_reconnect", lambda srv: woken.append(srv.name) or True)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", lambda *a, **k: [])
    monkeypatch.setattr(mcp_manager, "_connect_cooldown_active", lambda _name: False)

    header_unchanged = {"value": True}
    oauth_stamp = {"value": "stamp-1"}
    header401 = SimpleNamespace(
        name="header401",
        session=None,
        _was_parked=True,
        _park_quiet=False,
        _parked_probe_failures=0,
        _auth_park=None,
        _header_auth_park="401",
        _header_auth_inputs_unchanged=lambda: header_unchanged["value"],
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: False),
    )
    oauth_provider = SimpleNamespace(credential_stamp=lambda: oauth_stamp["value"])
    oauth401 = SimpleNamespace(
        name="oauth401",
        session=None,
        _was_parked=True,
        _park_quiet=False,
        _parked_probe_failures=0,
        _auth_park=(oauth_provider, "stamp-1"),
        _header_auth_park=None,
        _config={"url": "http://127.0.0.1:9/mcp", "enabled": True},
        _task=SimpleNamespace(done=lambda: False),
    )

    with store.lock:
        for srv in (header401, oauth401):
            store.servers[srv.name] = srv
            store.scope_keys[srv.name] = None
    try:
        mcp_runtime.reconcile_mcp_servers_with_config()
        assert woken == [], "unchanged 401 header-auth and OAuth parks must not be woken by reconcile"

        # Rotating credentials / changing header inputs makes each eligible to wake.
        header_unchanged["value"] = False
        oauth_stamp["value"] = "stamp-2"
        mcp_runtime.reconcile_mcp_servers_with_config()
        assert set(woken) == {"header401", "oauth401"}
    finally:
        with store.lock:
            for name in ("header401", "oauth401"):
                store.servers.pop(name, None)
                store.scope_keys.pop(name, None)


def test_revival_tool_registration_invalidates_availability_cache(monkeypatch):
    from agent import tool_snapshot
    from tools.mcp import handlers as mcp_handlers
    from tools.mcp import models as mcp_models
    from tools.mcp.connection import MCPServerTask

    store = mcp_models.get_runtime_store()
    server = MCPServerTask("remote")
    server._config = {"url": "https://example.test/mcp"}
    server.session = SimpleNamespace(
        list_tools=AsyncMock(return_value=SimpleNamespace(tools=[SimpleNamespace(name="ping")]))
    )
    server._ready.clear()
    server._registered_tool_names = []
    monkeypatch.setitem(store.servers, server.name, server)

    reprobed: list[int] = []
    monkeypatch.setattr(mcp_handlers, "_register_server_tools", MagicMock(return_value=["remote__ping"]))
    monkeypatch.setattr(tool_snapshot, "reprobe_tool_availability", lambda: reprobed.append(1))

    asyncio.run(server._discover_tools())
    assert server._registered_tool_names == ["remote__ping"]
    assert reprobed == [1], "revived tool registration must clear negative availability cache"


def test_explicit_reconnect_wake_resets_retry_budget_unlike_self_probe(monkeypatch):
    from tools.mcp import models as mcp_models
    from tools.mcp.connection import MCPServerTask, _RetryBudget

    server = MCPServerTask("remote")
    server._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES
    budget = _RetryBudget()
    monkeypatch.setattr(server, "_still_configured_enabled", lambda: True)
    monkeypatch.setattr(server, "_header_auth_probe_gated", AsyncMock(return_value=False))

    async def _run():
        outcomes = iter(["self-probe", "reconnect"])

        async def _fake_wait(*, timeout=None):
            return next(outcomes)

        monkeypatch.setattr(server, "_wait_for_reconnect_or_shutdown", _fake_wait)
        assert await server._park_and_rearm("from park", budget) is True
        assert server._last_park_wake == "self-probe"
        assert server._parked_probe_failures == 1
        assert server._reconnect_retries == mcp_models._MAX_RECONNECT_RETRIES

        assert await server._park_and_rearm("from park", budget) is True
        assert server._last_park_wake == "reconnect"
        assert server._parked_probe_failures == 2
        assert server._reconnect_retries == 0

    asyncio.run(_run())


def test_connector_enable_recovers_parked_server_without_disable_cycle(monkeypatch, tmp_path):
    """``manage_connections(action="enable")`` recovers an already-cached parked server in one call."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.connectors import mcp as conn_mcp
    from tools.connectors.operation import ConnectionOperation, Target, TargetState
    from tools.mcp import runtime as mcp_runtime

    recovered: list[str] = []
    monkeypatch.setattr(mcp_runtime, "recover_enabled_mcp_server", lambda name: recovered.append(name) or True)
    monkeypatch.setattr(conn_mcp, "_register_connected", lambda r, t, n: (["remote__ping"], ""))

    backend = SimpleNamespace(enable=MagicMock())
    runner = SimpleNamespace(backend=backend)
    target = Target(name="remote", kind="mcp", action="enable", state=TargetState.pending)
    op = ConnectionOperation(session_key="s1", targets=[target])

    conn_mcp._do_enable(runner, op, target)

    backend.enable.assert_called_once_with("remote")
    assert recovered == ["remote"]
    assert target.state == TargetState.connected
    assert target.extra["tools"] == ["remote__ping"]


def test_registered_tool_names_wakes_parked_or_tool_advertising_empty_server(monkeypatch):
    from tools.connectors import mcp as conn_mcp
    from tools.mcp import runtime as mcp_runtime
    from tools.registry import registry

    woken: list[str] = []
    calls = {"count": 0}

    def _fake_tool_names(_toolset: str) -> list[str]:
        calls["count"] += 1
        return [] if calls["count"] == 1 else ["remote__ping"]

    stale = SimpleNamespace(
        session=object(),
        _registered_tool_names=[],
        _was_parked=True,
        _tools=[SimpleNamespace(name="ping")],
    )
    monkeypatch.setattr(registry, "get_tool_names_for_toolset", _fake_tool_names)
    monkeypatch.setattr(mcp_runtime, "get_live_mcp_server_if_idle", lambda _name: (False, stale))
    monkeypatch.setattr(mcp_runtime, "reconnect_mcp_server", lambda name: woken.append(name) or True)

    assert conn_mcp._registered_tool_names("remote", wait_seconds=2.0) == ["remote__ping"]
    assert woken == ["remote"]


def test_web_set_mcp_server_enabled_recovers_and_rediscovers_on_enable(monkeypatch):
    import contextlib

    from hermes_cli import mcp_config
    from hermes_cli.web_models import MCPEnabledToggle
    from hermes_cli.web_routers import mcp as web_mcp
    from tools.mcp import manager as mcp_manager
    from tools.mcp import runtime as mcp_runtime

    recovered: list[str] = []
    discovered: list[int] = []
    monkeypatch.setattr(web_mcp, "config_write_scope", lambda _profile=None: contextlib.nullcontext())
    monkeypatch.setattr(mcp_config, "save_mcp_server_enabled", lambda _name, val: bool(val))
    monkeypatch.setattr(mcp_runtime, "recover_enabled_mcp_server", lambda name: recovered.append(name) or True)
    monkeypatch.setattr(mcp_manager, "discover_mcp_tools", lambda *a, **k: discovered.append(1) or [])

    res_enable = asyncio.run(web_mcp.set_mcp_server_enabled("remote", MCPEnabledToggle(enabled=True)))
    assert res_enable == {"ok": True, "name": "remote", "enabled": True}
    assert recovered == ["remote"]
    assert discovered == [1]

    res_disable = asyncio.run(web_mcp.set_mcp_server_enabled("remote", MCPEnabledToggle(enabled=False)))
    assert res_disable == {"ok": True, "name": "remote", "enabled": False}
    assert recovered == ["remote"], "disable must not invoke enable recovery"
    assert discovered == [1]

