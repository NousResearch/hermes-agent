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
