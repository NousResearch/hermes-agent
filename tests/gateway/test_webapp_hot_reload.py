"""Hot-startable dual-listener Webapp tests.

Covers the core architecture invariants:
- Permanent private ``session_api`` stays up on its original port/socket across Webapp hot-enable,
  hot-disable, hot-rebind (same-address ``dup()`` and port move), and auth-gate refusal.
- Strict cross-listener security isolation (browser credential, Webapp routes, native grants,
  ``private_launch``).
- Port-collision refusal, pinned ``--listen`` override across reload, drain refusal, and
  per-listener ``host_terminals`` lifecycle.
- Caller integration: ``hermes webapp`` launcher, Desktop Web Access router, and port-holder
  detection across both listeners.
"""
from __future__ import annotations

import asyncio
from argparse import Namespace
import json
from pathlib import Path
import socket
import types

import httpx
import pytest

from gateway.control_socket import GatewayControlServer
from gateway.run_runtime import settle_gateway_runtime
from gateway.run_runtime_listener import start_gateway_runtime_api
from gateway.session_authority import initialize_session_authority
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.web_server_surface import private_launch
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

pytestmark = pytest.mark.platforms("linux")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _write_config(home: Path, webapp_block: dict | None) -> None:
    config: dict = {
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "no-inference", "base_url": "http://127.0.0.1:1/v1"},
        "auxiliary": {"title_generation": {"enabled": False}},
    }
    if webapp_block is not None:
        config["webapp"] = webapp_block
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


def _make_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist-webapp"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "index.html").write_text("<!doctype html><html><body>HOT_WEBAPP_BUNDLE</body></html>", encoding="utf-8")
    return dist


async def _make_runner(home: Path):
    from gateway.run import GatewayRunner

    runner = GatewayRunner()
    runner.session_control_server = GatewayControlServer(home)
    runner.session_runtime_descriptor = {
        "runtime_protocol": 1, "instance_id": "hot-reload", "state": "ready",
        "capabilities": [], "served_profiles": [{"profile_id": str(home), "home": str(home)}],
    }
    await initialize_session_authority(runner, profile_id=str(home), instance_id="hot-reload")
    return runner


def _port_accepts(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def test_hot_enable_and_disable_preserves_session_api_and_active_ws(tmp_path, monkeypatch):
    """Starting with Webapp off, hot-enabling via reload, then hot-disabling leaves session_api,
    its bound port, active native /api/ws connections, and PTY_REGISTRY uninterrupted."""
    from websockets.asyncio.client import connect

    from gateway.run_runtime_listener import reload_webapp_listener
    from gateway.runtime_bootstrap import TicketStore
    import hermes_cli.webapp
    from hermes_cli import web_server
    from tests.gateway.fixtures.local_recovery_probe import rpc

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": False})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            assert runner.webapp_api is None
            assert runner.webapp_status["state"] == "off"
            private_origin = runner.session_api.api_origin
            private_socket = runner.session_api.socket

            authority = runner.session_authority
            runner.session_ticket_store = TicketStore("hot-reload", frozenset({authority.profile_id}))
            native_ticket = runner.session_ticket_store.mint(
                profile_id=authority.profile_id, subject="same-user", purpose="interactive",
            )
            ws_url = private_origin.replace("http:", "ws:") + "/api/ws"
            async with connect(ws_url, subprotocols=["hermes-gateway-v1", f"hermes-gateway-ticket.{native_ticket}"]) as ws:
                assert "result" in await rpc(ws, "session.list")

                # Hot-enable Webapp on a dedicated port.
                webapp_port = _free_port()
                _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": webapp_port})
                status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
                assert status["state"] == "serving"
                assert status["url"] == f"http://127.0.0.1:{webapp_port}"
                assert runner.webapp_api is not None
                assert runner.session_api.api_origin == private_origin
                assert runner.session_api.socket is private_socket
                assert runner.session_runtime_descriptor["api_origin"] == private_origin
                assert hasattr(runner.webapp_api.app.state, "host_terminals")
                assert not hasattr(runner.session_api.app.state, "host_terminals")
                assert not hasattr(web_server.app.state, "host_terminals")

                # Active native WS survived hot-enable!
                assert "result" in await rpc(ws, "session.list")

                # Webapp serves its bundle on webapp_port.
                async with httpx.AsyncClient(base_url=runner.webapp_api.api_origin, timeout=10) as browser:
                    page = await browser.get("/")
                    assert page.status_code == 200
                    assert "HOT_WEBAPP_BUNDLE" in page.text

                # Hot-disable Webapp.
                _write_config(home, {"enabled": False})
                off_status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
                assert off_status["state"] == "off"
                assert runner.webapp_api is None
                assert not _port_accepts(webapp_port)

                # Private listener, native WS, and gateway surface stayed up untouched.
                assert runner.session_api.api_origin == private_origin
                assert runner.session_api.app.state.ui_surface == "gateway"
                assert "result" in await rpc(ws, "session.list")
                async with httpx.AsyncClient(base_url=private_origin, timeout=10) as native_http:
                    assert (await native_http.get("/api/status")).status_code == 200
        finally:
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())


def test_cross_listener_security_isolation(tmp_path, monkeypatch):
    """Webapp browser credential, Webapp routes, private_launch, and native HTTP grants never
    cross between webapp_api and session_api."""
    from gateway.runtime_bootstrap import TicketStore
    import hermes_cli.webapp
    from hermes_cli.web_server_surface import session_token_for

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    webapp_port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": webapp_port})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            assert runner.session_api is not None and runner.webapp_api is not None
            assert not private_launch(runner.session_api.app.state)
            assert private_launch(runner.webapp_api.app.state)

            webapp_token = session_token_for(runner.webapp_api.app.state)
            assert webapp_token
            assert session_token_for(runner.session_api.app.state) != webapp_token

            authority = runner.session_authority
            runner.session_ticket_store = TicketStore("hot-reload", frozenset({authority.profile_id}))

            async with httpx.AsyncClient(base_url=runner.webapp_api.api_origin, timeout=10) as web_client, \
                    httpx.AsyncClient(base_url=runner.session_api.api_origin, timeout=10) as priv_client:
                # Browser credential works on webapp_api.
                ok_ticket = await web_client.post(
                    "/api/webapp/socket-ticket?socket=gateway",
                    headers={"X-Hermes-Session-Token": webapp_token},
                )
                assert ok_ticket.status_code == 200

                # Webapp routes 404 on session_api, and Webapp credential is rejected there.
                assert (await priv_client.get("/webapp/launch")).status_code == 404
                assert (await priv_client.post("/webapp/window-session")).status_code == 404
                assert (await priv_client.post(
                    "/api/webapp/socket-ticket?socket=gateway",
                    headers={"X-Hermes-Session-Token": webapp_token},
                )).status_code == 401
                assert (await priv_client.get(
                    "/api/sessions",
                    headers={"X-Hermes-Session-Token": webapp_token},
                )).status_code == 401

                # Native HTTP ticket works on session_api (and Webapp-only route 404s even when authenticated),
                # while native HTTP ticket is rejected on webapp_api (native=False).
                priv_http_ticket = runner.session_ticket_store.mint(
                    profile_id=authority.profile_id, subject="same-user", purpose="native-http",
                )
                assert (await priv_client.get(
                    "/api/sessions",
                    headers={"X-Hermes-Gateway-Ticket": priv_http_ticket},
                )).status_code == 200

                priv_route_ticket = runner.session_ticket_store.mint(
                    profile_id=authority.profile_id, subject="same-user", purpose="native-http",
                )
                assert (await priv_client.post(
                    "/api/webapp/socket-ticket?socket=gateway",
                    headers={"X-Hermes-Gateway-Ticket": priv_route_ticket},
                )).status_code == 404

                web_http_ticket = runner.session_ticket_store.mint(
                    profile_id=authority.profile_id, subject="same-user", purpose="native-http",
                )
                assert (await web_client.get(
                    "/api/sessions",
                    headers={"X-Hermes-Gateway-Ticket": web_http_ticket},
                )).status_code == 401
        finally:
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())


def test_auth_gate_refusal_on_hot_enable_keeps_gateway_and_session_api_alive(tmp_path, monkeypatch):
    """Hot-enabling 0.0.0.0 without a sign-in provider catches DashboardAuthRefusal(SystemExit),
    marks Webapp unavailable with the reason, and leaves session_api serving."""
    from gateway.run_runtime_listener import reload_webapp_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.registry.refresh_dashboard_auth_providers",
        lambda: None,
    )
    _write_config(home, {"enabled": False})
    clear_providers()

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            _write_config(home, {"enabled": True, "host": "0.0.0.0", "port": _free_port()})
            status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert status["state"] == "unavailable"
            assert "0.0.0.0" in (status["reason"] or "")
            assert runner.webapp_api is None
            async with httpx.AsyncClient(base_url=runner.session_api.api_origin, timeout=10) as client:
                assert (await client.get("/api/status")).status_code == 200
        finally:
            await settle_gateway_runtime(runner)

    try:
        asyncio.run(scenario())
    finally:
        clear_providers()


def test_port_collision_with_session_api_refused_cleanly(tmp_path, monkeypatch):
    """Hot-enabling Webapp on session_api's exact port refuses cleanly as unavailable."""
    from gateway.run_runtime_listener import reload_webapp_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": False})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            session_port = runner.session_api.app.state.bound_port
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": session_port})
            status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert status["state"] == "unavailable"
            assert "collides" in (status["reason"] or "")
            assert runner.webapp_api is None
            assert _port_accepts(session_port)
        finally:
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())


def test_port_move_same_address_dup_cycle_listen_override_and_drain_refusal(tmp_path, monkeypatch):
    """Hot-reloading moves ports, performs same-address dup() auth-mode cycles, preserves pinned
    --listen overrides, and refuses during drain."""
    from gateway.run_runtime_listener import reload_webapp_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    port1, port2 = _free_port(), _free_port()
    while port2 == port1:
        port2 = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.registry.refresh_dashboard_auth_providers",
        lambda: None,
    )
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port1})
    clear_providers()
    register_provider(StubAuthProvider())

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            assert runner.webapp_api is not None
            assert runner.webapp_status["url"] == f"http://127.0.0.1:{port1}"

            # Move port1 -> port2.
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port2})
            moved = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert moved["state"] == "serving" and moved["url"] == f"http://127.0.0.1:{port2}"
            assert not _port_accepts(port1) and _port_accepts(port2)
            assert runner.webapp_api.app.state.auth_required is False

            # Same-address dup() cycle: flip auth_required False -> True on port2 via public_url.
            _write_config(home, {
                "enabled": True, "host": "127.0.0.1", "port": port2,
                "public_url": "https://webapp.example.net",
            })
            cycled = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert cycled["state"] == "serving" and cycled["url"] == f"http://127.0.0.1:{port2}"
            assert runner.webapp_api.app.state.auth_required is True
            assert _port_accepts(port2)

            # Pinned --listen override stays pinned across reload even when config.yaml changes port.
            pinned_port = _free_port()
            runner._listen_override = ("127.0.0.1", pinned_port)
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": _free_port()})
            pinned = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert pinned["state"] == "serving" and pinned["url"] == f"http://127.0.0.1:{pinned_port}"

            # Refused while gateway is draining.
            runner._draining = True
            with pytest.raises(RuntimeError, match="draining"):
                await reload_webapp_listener(runner, home=home, address_wait=1.0)
        finally:
            runner._draining = False
            await settle_gateway_runtime(runner)

    try:
        asyncio.run(scenario())
    finally:
        clear_providers()


def test_webapp_launcher_uses_hot_reload_without_restarting_gateway(tmp_path, monkeypatch):
    """``hermes webapp`` calls ``webapp-reload`` on a running gateway instead of restarting it."""
    from hermes_cli import webapp_launcher as launcher

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("webapp:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_HOSTING", raising=False)

    verbs: list[str] = []
    restarted: list[Path] = []
    opened: list[str] = []
    link = "http://127.0.0.1:9200/webapp/launch#ticket=" + "a" * 43
    reloaded = [False]

    def control(_home, verb, _params=None):
        verbs.append(verb)
        if verb == "webapp-status":
            if reloaded[0]:
                return {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9200", "reason": None}}
            return {"ok": True, "result": {"state": "off", "url": None, "reason": None}}
        if verb == "webapp-reload":
            reloaded[0] = True
            return {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9200", "reason": None}}
        if verb == "webapp-launch":
            if reloaded[0]:
                return {"ok": True, "result": {"url": link, "private": False, "expires_in_seconds": 60}}
            return {"ok": False, "error": "RuntimeError: The Webapp is off."}
        raise AssertionError(f"unexpected verb {verb}")

    monkeypatch.setattr(launcher, "_build", lambda _args: None)
    monkeypatch.setattr(launcher, "_ensure", lambda _home: None)
    monkeypatch.setattr(launcher, "_control", control)
    monkeypatch.setattr(launcher, "_open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(launcher, "_restart_gateway", lambda h: restarted.append(Path(h)))
    monkeypatch.setattr(launcher, "_gateway_state", lambda _home: "ready")

    args = Namespace(no_open=False, status=False, sign_out=False, build_only=False,
                     force_build=False, skip_build=False, host=None, port=9200)
    assert launcher.cmd_webapp(args) == 0
    assert "webapp-reload" in verbs
    assert restarted == []
    assert opened == [link]


def test_webapp_access_router_uses_hot_reload_without_restarting_gateway(monkeypatch):
    """Desktop Web Access Start/Stop/Restart call ``webapp-reload`` and settle with no gateway restart."""
    from hermes_cli import webapp, webapp_access, webapp_launcher
    import hermes_cli.web_server_gateway as gw
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    client = native_desktop_client(monkeypatch)
    verbs: list[str] = []
    restarts: list[str] = []

    def control(_home, verb, _params=None):
        verbs.append(verb)
        if verb == "webapp-reload":
            return {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}}
        if verb == "webapp-status":
            return {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}}
        return {"ok": False, "error": f"unknown verb: {verb!r}"}

    monkeypatch.setattr(webapp_launcher, "_control", control)
    monkeypatch.setattr(gw, "_restart_gateway_after", lambda *a, **k: restarts.append("restarted") or {})
    monkeypatch.setattr(webapp_access, "nous_signed_in", lambda: True)
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", lambda _cb: None)
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.168.1.50")
    monkeypatch.setattr(webapp, "prepare_webapp_renderer", lambda root, **_kw: webapp.webapp_dist_dir(root))

    start_res = client.post("/api/webapp-access/start", json={"mode": "lan"})
    assert start_res.status_code == 200, start_res.text
    start_body = start_res.json()
    assert start_body["restart_started"] is True
    assert "restart_pid" not in start_body
    assert start_body["start_progress"] is None

    stop_res = client.post("/api/webapp-access/stop")
    assert stop_res.status_code == 200, stop_res.text
    assert stop_res.json()["restart_started"] is True

    restart_res = client.post("/api/webapp-access/restart")
    assert restart_res.status_code == 200, restart_res.text
    assert restart_res.json()["restart_started"] is True

    assert verbs.count("webapp-reload") == 3
    assert restarts == []


def test_port_holder_detects_webapp_port_distinct_from_private_api_origin(tmp_path, monkeypatch):
    """``gateway_holding_port`` matches both private ``api_origin`` and separate Webapp port from
    ``webapp-status`` (serving or ``NOT_BUILT`` ``listener_url``)."""
    from gateway.webapp_listener import NOT_BUILT
    from hermes_cli import web_server_port_holder as holder

    home = tmp_path / "home"
    home.mkdir()
    fake_endpoint = types.SimpleNamespace(api_origin="http://127.0.0.1:50123", control_home=home)
    monkeypatch.setattr(holder, "_live_endpoint", lambda _target: fake_endpoint)
    monkeypatch.setattr(holder, "_gateway_pid", lambda _home: 4242)

    # Serving Webapp on 9119 while private api_origin is on 50123.
    monkeypatch.setattr(holder, "_webapp_status", lambda _home: {
        "state": "serving", "url": "http://127.0.0.1:9119", "reason": None,
    })
    web_holder = holder.gateway_holding_port(9119, home)
    assert web_holder is not None
    assert holder._listener_serves_webapp(web_holder) is True
    assert web_holder.listener_address == "http://127.0.0.1:9119"

    priv_holder = holder.gateway_holding_port(50123, home)
    assert priv_holder is not None
    assert holder._listener_serves_webapp(priv_holder) is False
    assert priv_holder.listener_address == "http://127.0.0.1:50123"

    assert holder.gateway_holding_port(9999, home) is None

    # Unbuilt bundle still holds port 9119 via listener_url.
    monkeypatch.setattr(holder, "_webapp_status", lambda _home: {
        "state": "unavailable", "url": None, "listener_url": "http://127.0.0.1:9119",
        "reason": f"{NOT_BUILT} (missing)",
    })
    unbuilt_holder = holder.gateway_holding_port(9119, home)
    assert unbuilt_holder is not None
    assert holder._listener_serves_webapp(unbuilt_holder) is True
    assert unbuilt_holder.listener_address == "http://127.0.0.1:9119"


def test_same_port_host_change_succeeds_without_eaddrinuse(tmp_path, monkeypatch):
    """Finding 1: Switching host on the same port (127.0.0.1:P -> 0.0.0.0:P -> 127.0.0.1:P)
    stops the overlapping bind cleanly after pre-validation without EADDRINUSE or touching session_api."""
    from gateway.run_runtime_listener import reload_webapp_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.registry.refresh_dashboard_auth_providers",
        lambda: None,
    )
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port})
    clear_providers()
    register_provider(StubAuthProvider())

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            private_origin = runner.session_api.api_origin
            private_socket = runner.session_api.socket
            assert runner.webapp_status["state"] == "serving"
            assert runner.webapp_api.app.state.bound_host == "127.0.0.1"
            assert runner.webapp_api.app.state.auth_required is False

            # Same port, different host: 127.0.0.1:P -> 0.0.0.0:P.
            _write_config(home, {"enabled": True, "host": "0.0.0.0", "port": port})
            lan_status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert lan_status["state"] == "serving", lan_status
            assert lan_status["bind_host"] == "0.0.0.0"
            assert runner.webapp_api.app.state.bound_host == "0.0.0.0"
            assert runner.webapp_api.app.state.auth_required is True
            assert _port_accepts(port)
            assert runner.session_api.api_origin == private_origin
            assert runner.session_api.socket is private_socket

            # Switch back on the same port: 0.0.0.0:P -> 127.0.0.1:P.
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port})
            local_status = await reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert local_status["state"] == "serving", local_status
            assert local_status["bind_host"] == "127.0.0.1"
            assert runner.webapp_api.app.state.bound_host == "127.0.0.1"
            assert runner.webapp_api.app.state.auth_required is False
            assert _port_accepts(port)
            assert runner.session_api.api_origin == private_origin
            assert runner.session_api.socket is private_socket
        finally:
            await settle_gateway_runtime(runner)

    try:
        asyncio.run(scenario())
    finally:
        clear_providers()


def test_refresh_dashboard_auth_providers_removes_disabled_boot_basic_provider(tmp_path, monkeypatch):
    """Finding 2: Real non-stubbed refresh_dashboard_auth_providers() removes a boot-registered
    basic provider via PluginManager._ownership_ledger when disabled, and respects object identity."""
    from hermes_cli.dashboard_auth.registry import (
        get_provider, refresh_dashboard_auth_providers, register_global_provider,
    )
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from plugins.dashboard_auth.basic import hash_password

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: home)
    pw_hash = hash_password("test-password-123")
    cfg = {
        "dashboard": {
            "basic_auth": {
                "username": "operator",
                "password_hash": pw_hash,
                "secret": "a-very-long-test-signing-secret-0123456789",
            },
        },
        "plugins": {"disabled": []},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    clear_providers()
    manager = get_plugin_manager()
    try:
        discover_plugins(force=True)
        boot_provider = get_provider("basic")
        assert boot_provider is not None
        owned = [
            reg for reg in manager._ownership_ledger.get("dashboard_auth/basic", ())
            if reg.kind == "dashboard_auth_provider" and reg.active
        ]
        assert len(owned) == 1

        # Disable dashboard_auth/basic in config and refresh without full plugin rediscovery.
        cfg["plugins"]["disabled"] = ["dashboard_auth/basic"]
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        refresh_dashboard_auth_providers()
        assert get_provider("basic") is None

        # Re-enable, confirm it registers again, then replace the slot with an unrelated provider
        # object and disable again: identity-conditional disposal must NOT remove the unrelated object.
        cfg["plugins"]["disabled"] = []
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        refresh_dashboard_auth_providers()
        re_enabled = get_provider("basic")
        assert re_enabled is not None

        unrelated = StubAuthProvider()
        unrelated.name = "basic"
        register_global_provider(unrelated)
        cfg["plugins"]["disabled"] = ["dashboard_auth/basic"]
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        refresh_dashboard_auth_providers()
        assert get_provider("basic") is unrelated
    finally:
        manager.unload()
        clear_providers()


def test_private_credential_ws_tracking_and_file_ticket_surface_isolation(tmp_path, monkeypatch):
    """Finding 3: browser_credential.current() under a private overlay returns the private token
    (never the Webapp credential), private ?token= WS is never tracked/closed as a Webapp browser
    socket, and file tickets cannot be redeemed across surfaces."""
    from websockets.asyncio.client import connect

    from hermes_cli import browser_credential, web_server, web_server_file_tickets as file_tickets
    from hermes_cli import web_session_sockets
    import hermes_cli.webapp
    from hermes_cli.web_server_surface import bind_listener_state, session_token_for

    home = tmp_path / "home"
    home.mkdir()
    files_root = tmp_path / "files"
    files_root.mkdir()
    clip = files_root / "clip.mp4"
    clip.write_bytes(b"surface-isolated-payload")
    dist = _make_dist(tmp_path)
    webapp_port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_DASHBOARD_FILES_ROOT", str(files_root))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": webapp_port})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            webapp_token = session_token_for(runner.webapp_api.app.state)
            private_token = session_token_for(runner.session_api.app.state)
            assert webapp_token and private_token and webapp_token != private_token

            # Bug A1: browser_credential.current() respects private overlay and never leaks Webapp token.
            with bind_listener_state(runner.session_api.app.overlay):
                assert browser_credential.current() == private_token
                assert browser_credential.current() != webapp_token
            with bind_listener_state(runner.webapp_api.app.overlay):
                assert browser_credential.current() == webapp_token

            # Bug A2: Private ?token= WS on session_api stays open and is NOT tracked/closed by sign-out.
            priv_ws_url = (
                runner.session_api.api_origin.replace("http:", "ws:")
                + f"/api/events?channel=priv-isolation&token={private_token}"
            )
            async with connect(priv_ws_url) as priv_ws:
                await asyncio.wait_for(await priv_ws.ping(), timeout=2.0)
                assert priv_ws.close_code is None
                # Rotating the Webapp browser credential must close 0 sockets and keep priv_ws open.
                rotated = browser_credential.rotate("rotated-" + "b" * 35)
                assert rotated.get("sockets", 0) == 0
                await asyncio.wait_for(await priv_ws.ping(), timeout=2.0)
                assert priv_ws.close_code is None
                # Restore the Webapp token on the overlay so the file-ticket request below works.
                browser_credential.set_webapp_credential(webapp_token, runner.webapp_api.app.overlay)

            # Bug B: File ticket minted on webapp cannot be redeemed on session_api, and vice versa.
            async with httpx.AsyncClient(base_url=runner.webapp_api.api_origin, timeout=10) as web_client, \
                    httpx.AsyncClient(base_url=runner.session_api.api_origin, timeout=10) as priv_client:
                minted = await web_client.post(
                    "/api/files/ticket",
                    json={"route": "stream", "path": str(clip)},
                    headers={"X-Hermes-Session-Token": webapp_token},
                )
                assert minted.status_code == 200, minted.text
                web_ticket = minted.json()["ticket"]

                cross_resp = await priv_client.get(
                    "/api/files/stream", params={"path": str(clip), "ticket": web_ticket},
                )
                assert cross_resp.status_code == 401

                same_resp = await web_client.get(
                    "/api/files/stream", params={"path": str(clip), "ticket": web_ticket},
                )
                assert same_resp.status_code == 200
                assert same_resp.content == b"surface-isolated-payload"

                # Reverse direction: gateway-surface ticket cannot be redeemed on webapp_api.
                gw_ticket = file_tickets.mint(
                    "stream",
                    {"path": str(clip)},
                    authority=file_tickets.FileAuthority(clip, ()),
                    surface="gateway",
                )
                assert (await web_client.get(
                    "/api/files/stream", params={"path": str(clip), "ticket": gw_ticket},
                )).status_code == 401
                gw_ok = await priv_client.get(
                    "/api/files/stream", params={"path": str(clip), "ticket": gw_ticket},
                )
                assert gw_ok.status_code == 200
                assert gw_ok.content == b"surface-isolated-payload"
        finally:
            await settle_gateway_runtime(runner)
            web_session_sockets.close_all()
            assert web_server._SESSION_TOKEN

    asyncio.run(scenario())


def test_slow_reload_returns_starting_within_budget_and_callers_never_restart_on_timeout(tmp_path, monkeypatch):
    """Finding 4: webapp-reload returns starting well below the 5 s client timeout, and neither
    webapp_access nor webapp_launcher falls back to gateway restart on starting or timeout
    (only on explicit unknown verb)."""
    import threading
    import time

    from gateway import run_runtime_listener, webapp_listener
    from hermes_cli import webapp, webapp_access, webapp_launcher
    import hermes_cli.web_server_gateway as gw
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    # Part A: Control verb budget is strictly below 5s and returns STARTING while shielded task finishes.
    assert webapp_listener._RELOAD_VERB_TIMEOUT_SECONDS < 5.0
    monkeypatch.setattr(webapp_listener, "_RELOAD_VERB_TIMEOUT_SECONDS", 0.15)

    home = tmp_path / "home"
    home.mkdir()
    started_evt: list[asyncio.Event] = []
    release_evt: list[asyncio.Event] = []
    completed: list[bool] = []

    async def slow_reload(runner, home=None, *, address_wait=None):
        runner.webapp_status = dict(webapp_listener.STARTING)
        started_evt[0].set()
        await release_evt[0].wait()
        runner.webapp_status = {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}
        completed.append(True)
        return dict(runner.webapp_status)

    monkeypatch.setattr(run_runtime_listener, "reload_webapp_listener", slow_reload)

    async def part_a():
        started_evt.append(asyncio.Event())
        release_evt.append(asyncio.Event())
        runner = types.SimpleNamespace(
            session_control_server=GatewayControlServer(home),
            webapp_status={"state": "off", "url": None, "reason": None},
            _draining=False,
        )
        loop = asyncio.get_running_loop()
        webapp_listener.register_control_verbs(runner, home, loop=loop)
        handler = runner.session_control_server.private_handlers["webapp-reload"]

        result_box: list[dict] = []
        t0 = time.monotonic()

        def call_verb():
            result_box.append(handler({}, "same-user"))

        worker = threading.Thread(target=call_verb, daemon=True)
        worker.start()
        await asyncio.wait_for(started_evt[0].wait(), timeout=2.0)
        await asyncio.to_thread(worker.join, 2.0)
        elapsed = time.monotonic() - t0
        assert not worker.is_alive()
        assert elapsed < 1.5
        assert result_box == [{"state": "starting", "url": None, "reason": None}]
        assert not completed  # still running in background

        release_evt[0].set()
        await asyncio.wait_for(runner._webapp_reload_task, timeout=2.0)
        assert completed == [True]
        assert runner.webapp_status["state"] == "serving"

    asyncio.run(part_a())

    # Part B: webapp_access does NOT restart on timeout or starting; DOES restart on unknown verb.
    client = native_desktop_client(monkeypatch)
    restarts: list[str] = []
    monkeypatch.setattr(gw, "_restart_gateway_after", lambda *a, **k: restarts.append("restart") or {"restart_started": True})
    monkeypatch.setattr(webapp_access, "nous_signed_in", lambda: True)
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", lambda _cb: None)
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.168.1.50")
    monkeypatch.setattr(webapp, "prepare_webapp_renderer", lambda root, **_kw: webapp.webapp_dist_dir(root))

    def timeout_control(_home, verb, _params=None):
        if verb == "webapp-reload":
            raise webapp_launcher.GatewayTimeout("Gateway bootstrap timed out")
        return {"ok": True, "result": {"state": "starting", "url": None, "reason": None}}

    monkeypatch.setattr(webapp_launcher, "_control", timeout_control)
    res_timeout = client.post("/api/webapp-access/restart")
    assert res_timeout.status_code == 200
    assert res_timeout.json()["restart_started"] is True
    assert res_timeout.json()["reloaded"] is True
    assert restarts == []

    def unknown_verb_control(_home, verb, _params=None):
        if verb == "webapp-reload":
            return {"ok": False, "error": "unknown verb: 'webapp-reload'"}
        return {"ok": True, "result": {"state": "off", "url": None, "reason": None}}

    monkeypatch.setattr(webapp_launcher, "_control", unknown_verb_control)
    res_old = client.post("/api/webapp-access/restart")
    assert res_old.status_code == 200
    assert restarts == ["restart"]

    # Part C: webapp_launcher._reload_or_restart polls on timeout/starting and only restarts on unknown verb.
    launcher_restarts: list[Path] = []
    poll_states = iter([
        {"ok": True, "result": {"state": "starting", "url": None, "reason": None}},
        {"ok": True, "result": {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}},
    ])
    monkeypatch.setattr(webapp_launcher, "_restart_once", lambda t: launcher_restarts.append(t) or None)
    monkeypatch.setattr(webapp_launcher, "_START_WAIT_INTERVAL", 0.01)

    def launcher_timeout_ctrl(_home, verb, _params=None):
        if verb == "webapp-reload":
            raise webapp_launcher.GatewayTimeout("Gateway bootstrap timed out")
        if verb == "webapp-status":
            return next(poll_states)
        raise AssertionError(verb)

    monkeypatch.setattr(webapp_launcher, "_control", launcher_timeout_ctrl)
    assert webapp_launcher._reload_or_restart(home, moved=True) == (True, None)
    assert launcher_restarts == []

    monkeypatch.setattr(webapp_launcher, "_control", lambda _h, v, _p=None: {"ok": False, "error": "unknown verb: 'webapp-reload'"})
    assert webapp_launcher._reload_or_restart(home, moved=True) == (True, None)
    assert launcher_restarts == [home]


def test_back_to_back_reloads_reconcile_to_final_config(tmp_path, monkeypatch):
    """Finding 5: A second config write arriving while the first reload is mid-flight (after reading
    config.yaml) triggers a follow-up pass so the listener ends on the final config (off)."""
    import threading

    from gateway import run_runtime_listener, webapp_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": False})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            pass1_entered = asyncio.Event()
            release_pass1 = asyncio.Event()
            real_cycle = run_runtime_listener._cycle_webapp_listener
            calls = 0

            async def gated_cycle(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    pass1_entered.set()
                    await release_pass1.wait()
                return await real_cycle(*args, **kwargs)

            monkeypatch.setattr(run_runtime_listener, "_cycle_webapp_listener", gated_cycle)
            handler = runner.session_control_server.private_handlers["webapp-reload"]

            # Write #1: enable Webapp.
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port})
            res1: list[dict] = []
            res2: list[dict] = []
            t1 = threading.Thread(target=lambda: res1.append(handler({}, "same-user")), daemon=True)
            t1.start()
            await asyncio.wait_for(pass1_entered.wait(), timeout=5.0)

            # Write #2 while pass 1 is already inside _cycle_webapp_listener (past listener_plan!): disable.
            _write_config(home, {"enabled": False})
            t2 = threading.Thread(target=lambda: res2.append(handler({}, "same-user")), daemon=True)
            t2.start()
            # Give thread 2 a moment to enqueue seq=2 on the event loop before releasing pass 1.
            for _ in range(50):
                if getattr(runner, "_webapp_reload_seq", 0) >= 2:
                    break
                await asyncio.sleep(0.01)
            assert getattr(runner, "_webapp_reload_seq", 0) == 2

            release_pass1.set()
            await asyncio.to_thread(t1.join, 10.0)
            await asyncio.to_thread(t2.join, 10.0)
            assert not t1.is_alive() and not t2.is_alive()
            assert runner.webapp_api is None
            assert runner.webapp_status["state"] == "off"
            assert res2 and res2[0]["state"] == "off"
            assert not _port_accepts(port)
        finally:
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())


def test_boot_failure_serialized_against_concurrent_webapp_reload(tmp_path, monkeypatch):
    """Finding 6: Initial Webapp startup holds _webapp_lifecycle_lock so a boot bind failure can
    never overwrite a concurrent hot-reload's live handle."""
    import errno

    from gateway import run_runtime_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    bad_port = _free_port()
    good_port = _free_port()
    while good_port == bad_port:
        good_port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": bad_port})

    async def scenario():
        runner = await _make_runner(home)
        boot_binding = asyncio.Event()
        release_boot = asyncio.Event()
        real_start = run_runtime_listener._start_gateway_api_waiting_for_address
        first = [True]

        async def flaky_boot_start(*args, **kwargs):
            if first[0]:
                first[0] = False
                boot_binding.set()
                await release_boot.wait()
                raise OSError(errno.EADDRINUSE, "Address already in use")
            return await real_start(*args, **kwargs)

        monkeypatch.setattr(run_runtime_listener, "_start_gateway_api_waiting_for_address", flaky_boot_start)
        boot_task = asyncio.create_task(start_gateway_runtime_api(runner, address_wait=0.5))
        try:
            await asyncio.wait_for(boot_binding.wait(), timeout=5.0)
            # Concurrent reload with a valid port queues behind boot's _webapp_lifecycle_lock.
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": good_port})
            reload_task = asyncio.create_task(
                run_runtime_listener.reload_webapp_listener(runner, home=home, address_wait=1.0),
            )
            for _ in range(5):
                await asyncio.sleep(0)
            assert not reload_task.done()  # serialized behind boot!

            release_boot.set()
            await boot_task
            reload_status = await reload_task
            assert reload_status["state"] == "serving"
            assert reload_status["url"] == f"http://127.0.0.1:{good_port}"
            assert runner.webapp_api is not None
            assert runner.webapp_status["state"] == "serving"
            assert _port_accepts(good_port)
        finally:
            if not boot_task.done():
                release_boot.set()
                await boot_task
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())


def test_webapp_access_tracks_nested_gateway_starting_state_until_settled(monkeypatch):
    """Finding 7: _restart_settled and start_webapp_access read status['gateway']['state'] so
    nested {'gateway': {'state': 'starting'}} keeps start_progress active until terminal."""
    from hermes_cli import webapp, webapp_access, webapp_launcher
    from hermes_cli.web_routers import webapp_access as router_mod
    from tests.hermes_cli.native_gateway_client import native_desktop_client

    assert not router_mod._restart_settled(
        {"reloaded": True},
        {"enabled": True, "port": 9120, "gateway": {"state": "starting", "url": None, "reason": None}},
        None,
    )
    assert router_mod._restart_settled(
        {"reloaded": True},
        {"enabled": True, "port": 9120, "gateway": {"state": "serving", "url": "http://127.0.0.1:9120", "reason": None}},
        None,
    )

    client = native_desktop_client(monkeypatch)
    current_status = [{"state": "starting", "url": None, "reason": None}]

    def control(_home, verb, _params=None):
        if verb == "webapp-reload":
            return {"ok": True, "result": dict(current_status[0])}
        if verb == "webapp-status":
            return {"ok": True, "result": dict(current_status[0])}
        return {"ok": False, "error": f"unknown verb: {verb!r}"}

    monkeypatch.setattr(webapp_launcher, "_control", control)
    monkeypatch.setattr(webapp_access, "nous_signed_in", lambda: True)
    monkeypatch.setattr(webapp_access, "_register_nous_sign_in", lambda _cb: None)
    monkeypatch.setattr(webapp_access, "lan_address", lambda: "192.168.1.50")
    monkeypatch.setattr(webapp, "prepare_webapp_renderer", lambda root, **_kw: webapp.webapp_dist_dir(root))

    start_res = client.post("/api/webapp-access/start", json={"mode": "lan"})
    assert start_res.status_code == 200, start_res.text
    start_body = start_res.json()
    assert start_body["gateway"]["state"] == "starting"
    assert (start_body["start_progress"] or {}).get("step") == "restarting"

    # Still starting -> progress stays visible on poll.
    poll_starting = client.get("/api/webapp-access/status").json()
    assert poll_starting["gateway"]["state"] == "starting"
    assert (poll_starting["start_progress"] or {}).get("step") == "restarting"

    # Settles to serving on the configured port -> start_progress clears.
    current_status[0] = {"state": "serving", "url": f"http://127.0.0.1:{start_body['port']}", "reason": None}
    poll_done = client.get("/api/webapp-access/status").json()
    assert poll_done["gateway"]["state"] == "serving"
    assert poll_done["start_progress"] is None


def test_pool_claim_resolves_active_webapp_handle_inside_lifecycle_lock(tmp_path, monkeypatch):
    """Finding 8: apply_claim acquires _webapp_lifecycle_lock BEFORE reading runner.webapp_api,
    so a concurrent reload swapping handles never causes pool_claim to refresh a retired handle."""
    from gateway import pool_claim
    from gateway.run_runtime_listener import _webapp_lifecycle_lock

    home = tmp_path / "home"
    home.mkdir()
    app_url = "https://claimed.example.com"
    (home / "config.yaml").write_text(f"webapp:\n  public_url: {app_url}\n", encoding="utf-8")

    old_calls: list[str] = []
    new_calls: list[str] = []
    old_handle = types.SimpleNamespace(app=types.SimpleNamespace(refresh_public_url=old_calls.append))
    new_handle = types.SimpleNamespace(app=types.SimpleNamespace(refresh_public_url=new_calls.append))

    async def noop_async(*_a, **_k):
        return None

    monkeypatch.setattr("gateway.run._reload_runtime_env_preserving_config_authority", lambda: None)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: home)
    monkeypatch.setattr(pool_claim, "_swap_cron_scheduler", noop_async)
    monkeypatch.setattr(pool_claim, "_connect_relay", noop_async)

    async def scenario():
        tasks: list[asyncio.Task] = []
        runner = types.SimpleNamespace(
            webapp_api=old_handle,
            session_api=None,
            _scale_to_zero_should_arm=lambda: False,
            _retain_background_task=tasks.append,
        )
        lock = _webapp_lifecycle_lock(runner)
        await lock.acquire()
        claim_task = asyncio.create_task(pool_claim.apply_claim(runner))
        for _ in range(5):
            await asyncio.sleep(0)
        assert not claim_task.done()
        # Simulate reload replacing runner.webapp_api while holding the lock.
        runner.webapp_api = new_handle
        lock.release()

        result = await claim_task
        await asyncio.gather(*tasks)
        assert result == {"applied": True}
        assert old_calls == []
        assert new_calls == [app_url]

    asyncio.run(scenario())


def test_listener_client_out_of_order_undo_and_client_removal_detection(tmp_path, monkeypatch):
    """Finding 9: Out-of-order use(old); use(new); undo_old(); undo_new() restores None (and the
    true base provider), and _can_refresh_in_place detects removal of a sign-in client."""
    from gateway.run_runtime_listener import _can_refresh_in_place
    from gateway.webapp_listener import WebappMount
    from hermes_cli.dashboard_auth import listener_client

    applied: list[tuple[str, str] | None] = []
    restored_count = [0]

    def fake_swap():
        snap = listener_client.current()
        applied.append(snap)

        def _restore():
            restored_count[0] += 1

        return _restore

    prev_swap = listener_client._swap
    prev_owner = listener_client._swap_owner
    prev_current = listener_client._current
    prev_stack = list(listener_client._stack)
    prev_restore = listener_client._active_restore
    try:
        listener_client._stack.clear()
        listener_client._current = None
        listener_client._active_restore = None
        listener_client.offer(fake_swap)

        undo_old = listener_client.use("agent:old", "https://portal.example")
        undo_new = listener_client.use("agent:new", "https://portal.example")
        assert undo_old is not None and undo_new is not None
        assert listener_client.current() == ("agent:new", "https://portal.example")

        # Bug B: Removing desired sign-in client (None while active is non-None) must NOT refresh in place.
        monkeypatch.setattr("hermes_cli.webapp_access.sign_in_client", lambda _home: None)
        fake_handle = types.SimpleNamespace(
            app=types.SimpleNamespace(
                state=types.SimpleNamespace(
                    bound_host="127.0.0.1",
                    bound_port=9120,
                    loopback_companion=None,
                    auth_required=True,
                ),
            ),
        )
        mount = WebappMount(dist=tmp_path, home=tmp_path)
        assert _can_refresh_in_place(fake_handle, "127.0.0.1", 9120, mount, True) is False

        # Bug A: Out-of-order undo_old() then undo_new() restores None (never retired 'old').
        undo_old()
        assert listener_client.current() == ("agent:new", "https://portal.example")
        undo_new()
        assert listener_client.current() is None
        # Idempotent repeat undos are harmless.
        undo_old()
        undo_new()
        assert listener_client.current() is None
    finally:
        listener_client._swap = prev_swap
        listener_client._swap_owner = prev_owner
        listener_client._current = prev_current
        listener_client._stack[:] = prev_stack
        listener_client._active_restore = prev_restore


def test_overlapping_webapp_surface_lifespan_refcounts_ssh_close_all(monkeypatch):
    """Finding 10: Retiring an old Webapp surface while a replacement is active does NOT call
    gateway_connections_ssh.close_all until the last Webapp surface exits."""
    from contextlib import asynccontextmanager

    from hermes_cli import gateway_connections_ssh, gateway_connections_watch, web_server_app
    from hermes_cli.web_server_surface import ListenerOverlay

    closed: list[int] = []

    @asynccontextmanager
    async def noop_ctx(*_a, **_k):
        yield

    monkeypatch.setattr(gateway_connections_ssh, "close_all", lambda: closed.append(1))
    monkeypatch.setattr(gateway_connections_watch, "watch_store", noop_ctx)
    monkeypatch.setattr(web_server_app, "_bound_host_terminal_lifespan", noop_ctx)

    async def scenario():
        from hermes_cli import web_server

        ov1 = ListenerOverlay(ui_surface="webapp")
        ov2 = ListenerOverlay(ui_surface="webapp")
        ctx1 = web_server_app.webapp_surface_lifespan(web_server.app, ov1)
        ctx2 = web_server_app.webapp_surface_lifespan(web_server.app, ov2)
        await ctx1.__aenter__()
        await ctx2.__aenter__()
        try:
            # Retire first surface while second is still live: SSH tunnels stay open.
            await ctx1.__aexit__(None, None, None)
            assert closed == []
        finally:
            await ctx2.__aexit__(None, None, None)
        # Last surface exited: SSH tunnels close once.
        assert closed == [1]

    asyncio.run(scenario())


def test_socket_dup_emfile_preserves_live_serving_status(tmp_path, monkeypatch):
    """Finding 11: dup() raising EMFILE leaves the existing live Webapp listener running with
    state == 'serving' rather than stranding status at 'starting'."""
    import errno

    from gateway import run_runtime_listener
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    monkeypatch.setattr(
        "hermes_cli.dashboard_auth.registry.refresh_dashboard_auth_providers",
        lambda: None,
    )
    _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port})
    clear_providers()
    register_provider(StubAuthProvider())

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        try:
            original_handle = runner.webapp_api
            assert original_handle is not None
            assert runner.webapp_status["state"] == "serving"

            def fail_dup(_handle):
                raise OSError(errno.EMFILE, "Too many open files")

            monkeypatch.setattr(run_runtime_listener, "_dup_handle_sockets", fail_dup)
            # Trigger a same-address dup() cycle (flip auth_required via public_url).
            _write_config(home, {
                "enabled": True, "host": "127.0.0.1", "port": port,
                "public_url": "https://emfile.example.net",
            })
            status = await run_runtime_listener.reload_webapp_listener(runner, home=home, address_wait=1.0)
            assert status["state"] == "serving"
            assert runner.webapp_status["state"] == "serving"
            assert runner.webapp_api is original_handle
            assert _port_accepts(port)
        finally:
            await settle_gateway_runtime(runner)

    try:
        asyncio.run(scenario())
    finally:
        clear_providers()


def test_real_nous_plugin_disabled_under_active_listener_client_removes_provider(tmp_path, monkeypatch):
    """Delta Finding 2: Disabling real dashboard_auth/nous in config.yaml while listener_client.use()
    is active removes the Nous provider on refresh_dashboard_auth_providers() instead of leaving the
    swapped override behind."""
    from hermes_cli.dashboard_auth import listener_client
    from hermes_cli.dashboard_auth.registry import get_provider, refresh_dashboard_auth_providers
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_PORTAL_URL", raising=False)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: home)

    cfg = {
        "dashboard": {"oauth": {"client_id": "agent:base", "portal_url": "https://portal.base.example"}},
        "plugins": {"disabled": []},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    prev_swap = listener_client._swap
    prev_owner = listener_client._swap_owner
    prev_current = listener_client._current
    prev_stack = list(listener_client._stack)
    prev_restore = listener_client._active_restore
    clear_providers()
    manager = get_plugin_manager()
    undo = None
    try:
        listener_client._stack.clear()
        listener_client._current = None
        listener_client._active_restore = None
        listener_client._swap = None
        listener_client._swap_owner = None

        discover_plugins(force=True)
        base_provider = get_provider("nous")
        assert base_provider is not None
        assert base_provider._client_id == "agent:base"

        undo = listener_client.use("agent:old", "https://portal.override.example")
        assert undo is not None
        swapped = get_provider("nous")
        assert swapped is not None
        assert swapped._client_id == "agent:old"

        # Disable dashboard_auth/nous in config and refresh without unloading unrelated plugins.
        cfg["plugins"]["disabled"] = ["dashboard_auth/nous"]
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        refresh_dashboard_auth_providers()

        assert get_provider("nous") is None
        assert listener_client.current() is None
    finally:
        if undo is not None:
            undo()
        manager.unload()
        clear_providers()
        listener_client._swap = prev_swap
        listener_client._swap_owner = prev_owner
        listener_client._current = prev_current
        listener_client._stack[:] = prev_stack
        listener_client._active_restore = prev_restore


def test_real_nous_plugin_use_refresh_undo_restores_configured_base_client(tmp_path, monkeypatch):
    """Delta Finding 9: With real dashboard_auth/nous configured with 'agent:base', running
    use('agent:old') -> refresh_dashboard_auth_providers() -> undo() restores 'agent:base' and
    leaves listener_client.current() as None."""
    from hermes_cli.dashboard_auth import listener_client
    from hermes_cli.dashboard_auth.registry import get_provider, refresh_dashboard_auth_providers
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_PORTAL_URL", raising=False)
    monkeypatch.setattr("hermes_constants.get_process_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: home)

    cfg = {
        "dashboard": {"oauth": {"client_id": "agent:base", "portal_url": "https://portal.base.example"}},
        "plugins": {"disabled": []},
    }
    (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")

    prev_swap = listener_client._swap
    prev_owner = listener_client._swap_owner
    prev_current = listener_client._current
    prev_stack = list(listener_client._stack)
    prev_restore = listener_client._active_restore
    clear_providers()
    manager = get_plugin_manager()
    undo = None
    try:
        listener_client._stack.clear()
        listener_client._current = None
        listener_client._active_restore = None
        listener_client._swap = None
        listener_client._swap_owner = None

        discover_plugins(force=True)
        assert get_provider("nous") is not None
        assert get_provider("nous")._client_id == "agent:base"

        undo = listener_client.use("agent:old", "https://portal.override.example")
        assert undo is not None
        assert get_provider("nous")._client_id == "agent:old"

        # Refresh while override is active: override stays effective until undo().
        refresh_dashboard_auth_providers()
        during = get_provider("nous")
        assert during is not None
        assert during._client_id == "agent:old"
        assert listener_client.current() == ("agent:old", "https://portal.override.example")

        # Undoing restores the real configured base provider ('agent:base'), never leaving 'agent:old'.
        undo()
        undo = None
        restored = get_provider("nous")
        assert restored is not None
        assert restored._client_id == "agent:base"
        assert listener_client.current() is None
    finally:
        if undo is not None:
            undo()
        manager.unload()
        clear_providers()
        listener_client._swap = prev_swap
        listener_client._swap_owner = prev_owner
        listener_client._current = prev_current
        listener_client._stack[:] = prev_stack
        listener_client._active_restore = prev_restore


def test_queued_webapp_reload_reports_starting_on_immediate_webapp_status_poll(tmp_path, monkeypatch):
    """Delta Finding 4/7: While _webapp_lifecycle_lock is held and a real webapp-reload is queued,
    an immediate real webapp-status poll reports 'starting' (never stale 'off'), sign-out refuses
    with _STILL_STARTING, and status settles to 'serving' once the lock is released."""
    import threading

    from gateway import webapp_listener
    from gateway.run_runtime_listener import _webapp_lifecycle_lock
    import hermes_cli.webapp

    home = tmp_path / "home"
    home.mkdir()
    dist = _make_dist(tmp_path)
    port = _free_port()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(hermes_cli.webapp, "webapp_dist_dir", lambda _root: dist)
    monkeypatch.setattr(webapp_listener, "_RELOAD_VERB_TIMEOUT_SECONDS", 0.05)
    _write_config(home, {"enabled": False})

    async def scenario():
        runner = await _make_runner(home)
        await start_gateway_runtime_api(runner)
        lock = _webapp_lifecycle_lock(runner)
        lock_held = False
        try:
            assert runner.webapp_status["state"] == "off"
            handlers = runner.session_control_server.private_handlers
            reload_verb = handlers["webapp-reload"]
            status_verb = handlers["webapp-status"]
            sign_out_verb = handlers["webapp-sign-out"]

            # Hold the real lifecycle lock so the real webapp-reload queues without entering reload_webapp_listener.
            await lock.acquire()
            lock_held = True
            _write_config(home, {"enabled": True, "host": "127.0.0.1", "port": port})

            reload_result: list[dict] = []
            worker = threading.Thread(target=lambda: reload_result.append(reload_verb({}, "same-user")), daemon=True)
            worker.start()
            await asyncio.to_thread(worker.join, 5.0)
            assert not worker.is_alive()
            assert reload_result and reload_result[0]["state"] == "starting"

            # BEFORE releasing the lock, real webapp-status must report 'starting', NOT stale 'off'!
            polled = status_verb({}, "same-user")
            assert polled["state"] == "starting", polled
            assert runner.webapp_status["state"] == "off"  # underlying state not yet overwritten

            # Sign-out while queued reload is pending also refuses consistently with _STILL_STARTING.
            sign_out_err: list[Exception] = []

            def run_sign_out():
                try:
                    sign_out_verb({}, "same-user")
                except Exception as exc:
                    sign_out_err.append(exc)

            so_thread = threading.Thread(target=run_sign_out, daemon=True)
            so_thread.start()
            await asyncio.to_thread(so_thread.join, 5.0)
            assert not so_thread.is_alive()
            assert sign_out_err and webapp_listener._STILL_STARTING in str(sign_out_err[0])

            # Release the lock and let the real queued drain task finish binding the Webapp listener.
            lock.release()
            lock_held = False
            await asyncio.wait_for(runner._webapp_reload_task, timeout=10.0)

            settled = status_verb({}, "same-user")
            assert settled["state"] == "serving", settled
            assert settled["url"] == f"http://127.0.0.1:{port}"
            assert _port_accepts(port)
        finally:
            if lock_held:
                lock.release()
            await settle_gateway_runtime(runner)

    asyncio.run(scenario())
