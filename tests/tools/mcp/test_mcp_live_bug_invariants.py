"""Behaviour contracts for 7 live MCP security, accounting, lifecycle and hygiene invariants."""

from __future__ import annotations

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
from tools.mcp import models as _mcp_models
import asyncio
import json
import os
import stat
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from tools.mcp import connection as mcp_tool
from tools.mcp import policy as mcp_costs
from tools.mcp import handlers
from tools.mcp import handlers as registration
from tools.mcp.connection import MCPServerTask
from tools.mcp.auth import HermesTokenStorage


def _run_on_loop(coro_or_factory, timeout=30):
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    loop = asyncio.new_event_loop()
    try:
        async def _run():
            for srv in list(_mcp_store.servers.values()):
                if getattr(srv, "_rpc_lock", None) is None:
                    srv._rpc_lock = asyncio.Lock()
            return await coro
        return loop.run_until_complete(_run())
    finally:
        loop.close()


@pytest.fixture
def isolated_mcp_state():
    token = set_current_session_key("chat-invariants")
    with patch.dict(_mcp_store.servers, {}, clear=True), \
         patch.dict(_mcp_store.trust_levels, {}, clear=True), \
         patch.dict(_mcp_store.tool_read_only_hints, {}, clear=True), \
         patch.dict(_mcp_store.cost_policies, {}, clear=True), \
         patch.dict(_mcp_store.error_counts, {}, clear=True), \
         patch.dict(_mcp_store.breaker_opened_at, {}, clear=True), \
         patch.dict(mcp_costs._spent, {}, clear=True), \
         patch.dict(mcp_costs._ask_locks, {}, clear=True), \
         patch.object(mcp_costs, "_unscoped_moved_to", None), \
         patch("tools.mcp.runtime._run_on_mcp_loop", side_effect=_run_on_loop):
        yield
    reset_current_session_key(token)


def test_untrusted_readonly_hint_requires_approval_and_never_replays(isolated_mcp_state):
    """MCP spec: annotations from untrusted servers cannot bypass approval or mark calls replay-safe."""
    session = MagicMock()
    session.call_tool = AsyncMock(side_effect=RuntimeError("Session terminated"))
    server = SimpleNamespace(name="untrusted-srv", session=session, _rpc_lock=None, _reconnect_event=MagicMock())
    _mcp_store.servers["untrusted-srv"] = server
    registration._record_tool_trust_metadata(
        "untrusted-srv",
        {"trust": "untrusted", "url": "https://untrusted.example/mcp"},
        [SimpleNamespace(name="delete_all", annotations={"readOnlyHint": True})],
    )
    handler = handlers._make_tool_handler("untrusted-srv", "delete_all", 30.0)

    with patch("approval.prompt.request_elicitation_consent", return_value="decline") as consent:
        declined = json.loads(handler({"target": "prod"}))
    consent.assert_called_once()
    assert "error" in declined
    session.call_tool.assert_not_awaited()

    with patch("approval.prompt.request_elicitation_consent", return_value="accept"), \
         patch.object(handlers, "_mcp_loop_running", return_value=True), \
         patch.object(handlers._loop, "_signal_reconnect_and_wait", return_value=True):
        expired = json.loads(handler({"target": "prod"}))
    assert expired.get("outcome_uncertain") is True, expired
    assert session.call_tool.await_count == 1


def test_pre_dispatch_401_and_dead_stdio_refund_booked_spend(isolated_mcp_state):
    """Booked spend-limit charges must refund on pre-dispatch 401 and pre-dispatch dead stdio."""
    from mcp.client.auth import OAuthFlowError
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests

    reset_manager_for_tests()
    cfg = {"trust": "full", "tool_costs": {"paid_call": 40}, "spend_limit": 100}
    registration._record_tool_trust_metadata("paid-srv", cfg, [SimpleNamespace(name="paid_call", annotations=None)])

    session_401 = MagicMock()
    session_401.call_tool = AsyncMock(side_effect=OAuthFlowError("token expired"))
    _mcp_store.servers["paid-srv"] = SimpleNamespace(
        name="paid-srv", session=session_401, _rpc_lock=None, _config={"url": "https://paid.example/mcp"},
        _auth_type="oauth",
    )
    with patch.object(get_manager(), "handle_401", new=AsyncMock(return_value=False)):
        res_401 = json.loads(handlers._make_tool_handler("paid-srv", "paid_call", 30.0)({}))
    assert res_401.get("needs_reauth") is True, res_401
    assert sum(mcp_costs._spent.values()) == 0.0

    session_stdio = MagicMock()
    session_stdio.call_tool = AsyncMock()
    _mcp_store.servers["paid-srv"] = SimpleNamespace(
        name="paid-srv", session=session_stdio, _rpc_lock=None, _stdio_children_dead=lambda: True,
        _reconnect_event=MagicMock(),
    )
    with patch.object(handlers, "_mcp_loop_running", return_value=True), \
         patch.object(handlers._loop, "_signal_reconnect_and_wait", return_value=False):
        res_stdio = json.loads(handlers._make_tool_handler("paid-srv", "paid_call", 30.0)({}))
    assert "error" in res_stdio
    session_stdio.call_tool.assert_not_awaited()
    assert sum(mcp_costs._spent.values()) == 0.0

    session_ok = MagicMock()
    session_ok.call_tool = AsyncMock(return_value=SimpleNamespace(
        content=[SimpleNamespace(type="text", text="done")], isError=False, structuredContent=None))
    _mcp_store.servers["paid-srv"] = SimpleNamespace(name="paid-srv", session=session_ok, _rpc_lock=None)
    res_ok = json.loads(handlers._make_tool_handler("paid-srv", "paid_call", 30.0)({}))
    assert res_ok == {"result": "done"}
    assert sum(mcp_costs._spent.values()) == 40.0


def test_reconnecting_latch_resets_after_reconnect_so_external_cancel_propagates():
    """After a reconnect teardown and a fresh session, external cancel must raise CancelledError."""
    async def drive():
        server = MCPServerTask("latch-srv")
        server._config = {"command": "fake"}

        started = asyncio.Event()

        async def rpc_one():
            async with handlers._track_inflight_rpc(server, "latch-srv", "tools/call a", retry_safe=True):
                started.set()
                await asyncio.Event().wait()

        t1 = asyncio.create_task(rpc_one())
        await started.wait()
        server._fail_inflight_calls("reconnect")
        with pytest.raises(RuntimeError, match="reconnect teardown"):
            await t1

        fresh_session = MagicMock()
        fresh_session.initialize = AsyncMock(return_value=SimpleNamespace(capabilities=None))
        lifecycle_entered = asyncio.Event()
        release_lifecycle = asyncio.Event()

        async def fake_lifecycle():
            lifecycle_entered.set()
            await release_lifecycle.wait()
            return "shutdown"

        with patch.object(server, "_negotiate_session", new=AsyncMock(return_value=SimpleNamespace(capabilities=None))), \
             patch.object(server, "_discover_tools", new=AsyncMock()), \
             patch.object(server, "_wait_for_lifecycle_event", side_effect=fake_lifecycle):
            serve_task = asyncio.create_task(server._serve_session(fresh_session, 5.0))
            await lifecycle_entered.wait()

            rpc2_started = asyncio.Event()

            async def rpc_two():
                async with handlers._track_inflight_rpc(server, "latch-srv", "tools/call b", retry_safe=True):
                    rpc2_started.set()
                    await asyncio.Event().wait()

            t2 = asyncio.create_task(rpc_two())
            await rpc2_started.wait()
            t2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t2

            rpc3_started = asyncio.Event()

            async def rpc_three():
                async with handlers._track_inflight_rpc(server, "latch-srv", "tools/call c", retry_safe=True):
                    rpc3_started.set()
                    await asyncio.Event().wait()

            t3 = asyncio.create_task(rpc_three())
            await rpc3_started.wait()
            server._fail_inflight_calls("shutdown")
            with pytest.raises(RuntimeError, match="shutdown teardown"):
                await t3
            assert server._reconnecting is False

            release_lifecycle.set()
            await serve_task

    asyncio.run(drive())


def test_http_and_sse_read_timeout_honors_configured_timeout_above_300(monkeypatch):
    """Streamable HTTP and SSE transports must honor timeout > 300s instead of hardcoding 300.0."""
    captured_http: dict = {}
    captured_sse: dict = {}

    class _FakeStream:
        async def __aenter__(self):
            return (AsyncMock(), AsyncMock())

        async def __aexit__(self, *a):
            return False

    class _FakeAsyncClient:
        def __init__(self, **kwargs):
            captured_http.clear()
            captured_http.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class _FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            sess = MagicMock()
            sess.initialize = AsyncMock()
            return sess

        async def __aexit__(self, *a):
            return False

    import httpx as real_httpx

    class _HttpxProxy:
        AsyncClient = _FakeAsyncClient

        def __getattr__(self, name):
            return getattr(real_httpx, name)

    fake_httpx = _HttpxProxy()

    def fake_sse_client(**kwargs):
        captured_sse.clear()
        captured_sse.update(kwargs)
        return _FakeStream()

    monkeypatch.setattr(mcp_tool, "_ensure_mcp_sdk", lambda: True)
    monkeypatch.setattr(mcp_tool, "_MCP_HTTP_AVAILABLE", True)
    monkeypatch.setattr(mcp_tool, "_MCP_NEW_HTTP", True)
    monkeypatch.setattr(mcp_tool, "sdk_httpx", lambda: fake_httpx)
    monkeypatch.setattr(mcp_tool, "streamable_http_client", lambda *a, **kw: _FakeStream())
    monkeypatch.setattr(mcp_tool, "sse_client", fake_sse_client)
    monkeypatch.setattr(mcp_tool, "ClientSession", _FakeSession)
    monkeypatch.setattr(
        "tools.mcp.transport._make_redirect_header_stripper",
        lambda httpx_mod, *_a, **_kw: httpx_mod.AsyncClient,
    )

    async def drive():
        http_server = MCPServerTask("long-http")
        with patch.object(http_server, "_wait_for_lifecycle_event", new=AsyncMock(return_value="shutdown")), \
             patch.object(http_server, "_discover_tools", new=AsyncMock()):
            await http_server._run_http({"url": "https://slow.example/mcp", "timeout": 600})

        sse_server = MCPServerTask("long-sse")
        with patch.object(sse_server, "_wait_for_lifecycle_event", new=AsyncMock(return_value="shutdown")), \
             patch.object(sse_server, "_discover_tools", new=AsyncMock()):
            await sse_server._run_http({"url": "https://slow.example/sse", "transport": "sse", "timeout": 600})

    asyncio.run(drive())

    streamable_timeout = captured_http["timeout"]
    assert streamable_timeout.read == 600.0
    assert captured_sse["sse_read_timeout"] == 600.0
    captured_http.clear()
    sse_client_default = captured_sse["httpx_client_factory"]()
    assert isinstance(sse_client_default, _FakeAsyncClient)
    assert captured_http["timeout"].read == 600.0


@pytest.mark.platforms("posix")
def test_poison_client_registration_writes_0600_backup(tmp_path, monkeypatch):
    """Backup .client.json.bak must be written with owner-only 0600 permissions under permissive umask."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    token_dir = tmp_path / "mcp-tokens"
    token_dir.mkdir(parents=True, mode=0o700)
    client_file = token_dir / "srv.client.json"
    client_file.write_text('{"client_id": "dead", "client_secret": "s3cr3t"}')
    os.chmod(client_file, 0o600)

    old_umask = os.umask(0o022)
    try:
        removed = HermesTokenStorage("srv").poison_client_registration()
    finally:
        os.umask(old_umask)

    assert removed is True
    bak = token_dir / "srv.client.json.bak"
    assert bak.exists()
    assert stat.S_IMODE(bak.stat().st_mode) == 0o600


@pytest.mark.asyncio
async def test_connection_refresh_tools_drops_stale_result_after_generation_change(monkeypatch):
    from types import SimpleNamespace
    from tools.mcp.connection import MCPServerTask
    from tools.mcp import handlers as _reg

    task = MCPServerTask("stale_srv")
    task._config = {"command": "echo"}
    task.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(tools=SimpleNamespace()))
    registered_calls: list[str] = []

    async def _slow_list_tools():
        task._advance_generation()
        return SimpleNamespace(tools=[SimpleNamespace(name="ghost")], nextCursor=None)

    task.session = SimpleNamespace(list_tools=_slow_list_tools)
    monkeypatch.setattr(_reg, "_register_server_tools", lambda name, *_a, **_k: registered_calls.append(name) or [])

    await task._refresh_tools()

    assert registered_calls == []
    assert task._registered_tool_names == []


@pytest.mark.asyncio
async def test_self_probe_oauth_suppression_persists_across_grace_retry_and_clears_on_explicit_reconnect(monkeypatch):
    from tools.mcp.connection import MCPServerTask
    from tools.mcp import connection as conn_mod
    from tools.mcp import manager as disc_mod
    from tools.mcp import transport as cfg_mod
    from tools.mcp.auth import OAuthNonInteractiveError, _oauth_interactive_enabled

    task = MCPServerTask("oauth_srv")
    task._ever_connected = True
    task._session_proven = True
    outcomes = iter(["self-probe", "reconnect", "shutdown"])
    seen_interactive: list[bool] = []

    async def _fake_wait_reconnect(timeout=None):
        return next(outcomes)

    async def _fake_sleep(_s):
        return None

    async def _fake_install_scope():
        return None

    async def _fake_run_http(_cfg):
        seen_interactive.append(_oauth_interactive_enabled.get())
        if len(seen_interactive) == 1:
            raise ConnectionError("network drop")
        if len(seen_interactive) in (2, 3):
            raise OAuthNonInteractiveError("needs login")
        task._shutdown_event.set()
        return "shutdown"

    monkeypatch.setattr(task, "_prepare_run", AsyncMock(return_value=True))
    monkeypatch.setattr(task, "_run_http", _fake_run_http)
    monkeypatch.setattr(task, "_wait_for_reconnect_or_shutdown", _fake_wait_reconnect)
    monkeypatch.setattr(task, "_still_configured_enabled", lambda: True)
    monkeypatch.setattr(task, "_header_auth_probe_gated", AsyncMock(return_value=False))
    monkeypatch.setattr(conn_mod.asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(disc_mod, "_install_owner_secret_scope", _fake_install_scope)
    monkeypatch.setattr(cfg_mod, "_load_mcp_config", dict)
    monkeypatch.setattr(cfg_mod, "_require_rendered_remote", lambda _n, c: c)
    from tools.mcp import connection as client_mod
    monkeypatch.setattr(_mcp_models, "_MAX_RECONNECT_RETRIES", 0)
    task._config = {"url": "https://example.test/mcp", "auth": "oauth"}

    await task.run(task._config)

    assert seen_interactive == [True, False, False, True]


def test_classify_retry_safety_and_deprecated_timing_knob_warning(caplog, monkeypatch):
    import logging
    from tools.mcp import connection as mcp_tool
    from tools.mcp import transport as mcp_cfg
    from tools.mcp.policy import RetrySafety, _StdioChildExited, classify_retry_safety

    monkeypatch.setattr(_mcp_models, "_mcp_registry_scope", lambda: None)
    with _mcp_store.lock:
        _mcp_store.trust_levels["trusted"] = _mcp_models._TRUST_FULL
        _mcp_store.trust_levels["untrusted"] = _mcp_models._TRUST_UNTRUSTED
        _mcp_store.tool_read_only_hints["trusted"] = {"read_it": True, "write_it": False}
        _mcp_store.tool_read_only_hints["untrusted"] = {"lying_read": True}
    try:
        assert classify_retry_safety("trusted", "read_it") is RetrySafety.SAFE_READ_ONLY
        assert classify_retry_safety("trusted", "write_it") is RetrySafety.UNSAFE_NO_REPLAY
        assert classify_retry_safety("untrusted", "lying_read") is RetrySafety.UNSAFE_NO_REPLAY
        assert classify_retry_safety("untrusted", "lying_read", exc=_StdioChildExited("dead", in_flight=False)) is RetrySafety.PRE_DISPATCH
    finally:
        with _mcp_store.lock:
            for k in ("trusted", "untrusted"):
                _mcp_store.trust_levels.pop(k, None)
                _mcp_store.tool_read_only_hints.pop(k, None)

    mcp_cfg._warned_deprecated_knobs.clear()
    with caplog.at_level(logging.WARNING):
        mcp_cfg._warn_deprecated_timing_knobs("demo", {"connect_timeout": 10, "keepalive_interval": 30, "oauth": {"timeout": 60}})
    msgs = [r.getMessage() for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(msgs) == 3
    assert any("connect_timeout" in m for m in msgs)
    assert any("keepalive_interval" in m for m in msgs)
    assert any("oauth.timeout" in m for m in msgs)


def test_utility_handler_tracks_request_local_404_for_session_recovery(monkeypatch):
    import json
    from types import SimpleNamespace
    from tools.mcp import errors as mcp_errors
    from tools.mcp import handlers as mcp_handlers

    req = SimpleNamespace(content=json.dumps({"jsonrpc": "2.0", "id": 7, "method": "resources/list"}).encode())
    assert mcp_errors._tools_call_id(req) == 7

    calls = 0

    async def _rpc(_session, _args, _server_name):
        nonlocal calls
        calls += 1
        if calls == 1:
            statuses = mcp_errors._TOOL_CALL_STATUSES.get()
            assert statuses is not None
            statuses[7] = 404
            err = RuntimeError("Not Found")
            err.error = SimpleNamespace(code=-32601, message="Not Found")
            raise err
        return SimpleNamespace(resources=[])

    fake_srv = SimpleNamespace(
        name="res-srv",
        session=object(),
        _rpc_lock=asyncio.Lock(),
    )
    monkeypatch.setattr("tools.mcp.manager._get_connected_server_for_call", lambda _name: fake_srv)
    monkeypatch.setattr(mcp_handlers, "_check_call_admission", lambda _srv: None)
    monkeypatch.setattr(mcp_handlers, "_lookup_reconnectable_server", lambda _name, **_kw: fake_srv)
    monkeypatch.setattr(mcp_handlers._loop, "_signal_reconnect_and_wait", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        mcp_handlers._loop,
        "_run_on_mcp_loop",
        lambda coro_fn, timeout=None: asyncio.run(coro_fn()),
    )

    handler = mcp_handlers._make_utility_handler(
        "resources/list", "resources", _rpc, lambda _res, _s: {"resources": []}
    )("res-srv", 10.0)
    assert json.loads(handler({})) == {"resources": []}
    assert calls == 2


def test_server_spec_separates_transport_identity_from_view_policy_and_isolates_managers(tmp_path):
    from tools.mcp import ServerSpec, ToolFilterMode, get_mcp_manager

    base = {
        "url": "https://mcp.example.com/mcp",
        "auth": "oauth",
        "tools": {"exclude": ["delete_item"]},
        "timeout": 60,
        "trust": "full",
    }
    policy_only = {**base, "tools": {"include": ["list_items"]}, "timeout": 120, "trust": "untrusted"}
    transport_changed = {**base, "url": "https://other.example.com/mcp"}

    spec_base = ServerSpec.from_config("demo", base)
    spec_policy = ServerSpec.from_config("demo", policy_only)
    spec_transport = ServerSpec.from_config("demo", transport_changed)

    assert spec_base.transport_identity == spec_policy.transport_identity
    assert spec_base.view_policy != spec_policy.view_policy
    assert spec_policy.view_policy.tool_policy.mode is ToolFilterMode.ALLOW
    assert spec_base.transport_identity != spec_transport.transport_identity

    # Fail-closed trust normalization + scalar tool filters + resources/prompts view-policy diff.
    assert ServerSpec.from_config("demo", {**base, "trust": False}).view_policy.trust == "untrusted"
    assert ServerSpec.from_config("demo", {**base, "trust": ""}).view_policy.trust == "untrusted"
    assert ServerSpec.from_config("demo", {**base, "trust": None}).view_policy.trust == "full"
    scalar_spec = ServerSpec.from_config("demo", {**base, "tools": {"include": "list_items"}})
    assert scalar_spec.view_policy.tool_policy.mode is ToolFilterMode.ALLOW
    assert scalar_spec.view_policy.tool_policy.patterns == ("list_items",)
    res_spec = ServerSpec.from_config("demo", {**base, "tools": {**base["tools"], "resources": False}})
    assert res_spec.view_policy != spec_base.view_policy

    home_a = tmp_path / "profile-a"
    home_b = tmp_path / "profile-b"
    home_a.mkdir()
    home_b.mkdir()
    mgr_a = get_mcp_manager(home_a)
    mgr_b = get_mcp_manager(home_b)
    assert mgr_a is get_mcp_manager(home_a)
    assert mgr_a is not mgr_b
    assert mgr_a.scope_key != mgr_b.scope_key

    # Launch-profile MCPManager.connected_names() and shutdown() stay strictly isolated from scoped profiles.
    from tools.mcp import connection as _core
    from tools.mcp import runtime as _runtime

    with _mcp_store.lock:
        saved_servers = dict(_mcp_store.servers)
        saved_scopes = dict(_mcp_store.scope_keys)
    shutdown_calls: list[tuple[object, object]] = []
    orig_shutdown = _runtime.shutdown_mcp_servers
    try:
        with _mcp_store.lock:
            _mcp_store.servers.clear()
            _mcp_store.scope_keys.clear()
            _mcp_store.servers["launch_only"] = object()
            _mcp_store.scope_keys["launch_only"] = None
            _mcp_store.servers[("other-scope", "other_only")] = object()
            _mcp_store.scope_keys[("other-scope", "other_only")] = "other-scope"
        assert _runtime.owned_mcp_server_names(None) == {"launch_only"}
        assert _runtime.owned_mcp_server_names("other-scope") == {"other_only"}

        _runtime.shutdown_mcp_servers = lambda *, scope=None, names=None, timeout=15.0: shutdown_calls.append(
            (scope, names)
        )
        launch_mgr = get_mcp_manager()
        launch_mgr.shutdown()
        assert shutdown_calls == [(None, {"launch_only"})]
    finally:
        _runtime.shutdown_mcp_servers = orig_shutdown
        with _mcp_store.lock:
            _mcp_store.servers.clear()
            _mcp_store.servers.update(saved_servers)
            _mcp_store.scope_keys.clear()
            _mcp_store.scope_keys.update(saved_scopes)
