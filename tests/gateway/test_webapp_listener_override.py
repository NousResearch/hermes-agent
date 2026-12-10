"""Runtime listener override (``--listen`` / ``HERMES_GATEWAY_LISTEN``), ``dashboard.public_url``
fallback, and loopback ``HERMES_DASHBOARD_SESSION_TOKEN`` parity on the gateway's HTTP/WS listener.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from gateway import run_api, run_runtime_listener, webapp_listener as webapp


def _home(tmp_path: Path, config: str | None = None) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.mark.parametrize(("raw", "expected"), [
    ("127.0.0.1:9119", ("127.0.0.1", 9119)),
    ("0.0.0.0:9119", ("0.0.0.0", 9119)),
    ("[::1]:9119", ("::1", 9119)),
    ("[::]:9119", ("::", 9119)),
    ("[0:0:0:0:0:0:0:1]:9119", ("::1", 9119)),
    ("localhost:9119", ("localhost", 9119)),
    ("LocalHost:9119", ("localhost", 9119)),
    ("100.64.1.5:9119", ("100.64.1.5", 9119)),
])
def test_parse_listen_address_accepts_ipv4_ipv6_and_localhost(raw, expected):
    assert webapp.parse_listen_address(raw) == expected


@pytest.mark.parametrize("bad", [
    "",
    "   ",
    "127.0.0.1",
    ":9119",
    "::1:9119",
    "[::1]",
    "[::1]:",
    "[127.0.0.1]:9119",
    "[localhost]:9119",
    "127.0.0.1:0",
    "127.0.0.1:65536",
    "127.0.0.1:-1",
    "127.0.0.1:abc",
    "127.0.0.1: 9119",
    "127.0.0.1 :9119",
    "example.com:9119",
    "127.0.0.2:9119",
])
def test_parse_listen_address_rejects_malformed_or_disallowed_values(bad):
    with pytest.raises(webapp.ListenAddressError):
        webapp.parse_listen_address(bad)


def test_env_and_cli_listen_override_precedence_without_mutating_config(tmp_path, monkeypatch):
    cfg_text = "webapp:\n  enabled: false\n  host: 127.0.0.1\n  port: 9120\n"
    home = _home(tmp_path, cfg_text)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_GATEWAY_LISTEN", "127.0.0.1:9119")

    host, port, mount, reason = webapp.listener_plan(home)
    assert (host, port, reason) == ("127.0.0.1", 9119, None)
    assert mount is not None and mount.public_url is None

    # CLI --listen (or scoped_listen_override) wins over HERMES_GATEWAY_LISTEN and config.yaml.
    with webapp.scoped_listen_override("[::1]:9222"):
        host2, port2, mount2, reason2 = webapp.listener_plan(home)
    assert (host2, port2, reason2) == ("::1", 9222, None)
    assert mount2 is not None and mount2.public_url is None
    assert (home / "config.yaml").read_text(encoding="utf-8") == cfg_text


def test_listen_override_keeps_explicit_webapp_public_url_and_falls_back_when_unset(tmp_path, monkeypatch):
    home = _home(tmp_path, (
        "webapp:\n  enabled: false\n  public_url: https://webapp.example.net\n"
        "dashboard:\n  public_url: https://dash.example.net\n"
    ))
    monkeypatch.setenv("HERMES_HOME", str(home))
    _, _, mount, _ = webapp.listener_plan(home, listen="127.0.0.1:9119")
    assert mount is not None and mount.public_url == "https://webapp.example.net"
    assert run_api._listener_public_url(mount) == "https://webapp.example.net"

    home2 = _home(tmp_path / "fallback", "dashboard:\n  public_url: https://dash.example.net\n")
    monkeypatch.setenv("HERMES_HOME", str(home2))
    _, _, mount2, _ = webapp.listener_plan(home2, listen="127.0.0.1:9119")
    assert mount2 is not None and mount2.public_url is None
    assert run_api._listener_public_url(mount2) is None


def test_cli_gateway_run_parses_listen_and_rejects_malformed_value(monkeypatch, capsys):
    from hermes_cli import gateway as gw
    from hermes_cli.subcommands.gateway import build_gateway_parser

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    build_gateway_parser(sub, cmd_gateway=gw.gateway_command, cmd_proxy=lambda _a: None,
                         cmd_gateway_enroll=lambda _a: None)

    args = parser.parse_args(["gateway", "run", "--listen", "[::1]:9119"])
    assert args.listen == "[::1]:9119"

    seen: list[dict] = []
    monkeypatch.setattr(gw, "_maybe_redirect_run_to_s6_supervision", lambda _a: False)
    monkeypatch.setattr(gw, "run_gateway", lambda *a, **k: seen.append(k))
    gw._cmd_run(args)
    assert seen == [{"quiet": False, "replace": False, "force": False,
                     "idle_exit": False, "sessions_only": False, "listen": "[::1]:9119"}]

    bad_args = parser.parse_args(["gateway", "run", "--listen", "127.0.0.1:99999"])
    with pytest.raises(SystemExit) as exc_info:
        gw._cmd_run(bad_args)
    assert exc_info.value.code == 2
    assert "port" in capsys.readouterr().err.lower()


def test_invalid_env_listen_exits_fatal_config(monkeypatch, tmp_path):
    from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE

    home = _home(tmp_path, "")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_GATEWAY_LISTEN", "not-a-valid-listen")
    with pytest.raises(SystemExit) as exc_info:
        run_runtime_listener.exit_on_invalid_api_port()
    assert exc_info.value.code == GATEWAY_FATAL_CONFIG_EXIT_CODE


@pytest.mark.parametrize("token_form", ["literal", "file"])
def test_loopback_listen_accepts_provisioned_session_token_and_blocks_unauthenticated(
    tmp_path, monkeypatch, token_form,
):
    """Live ungated loopback listener (withhold_session_token=True, auth_required=False):
    - Unauthenticated /api/status -> 200; /api/config -> 401; /api/ws & /api/pty -> 4401; / -> 404.
    - Provisioned HERMES_DASHBOARD_SESSION_TOKEN (literal or file:) -> 200 on Bearer and
      X-Hermes-Session-Token, accepted on /api/ws?token=, survives browser_session_token rotation.
    """
    from gateway import webapp_listener as wl
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import browser_credential

    home = _home(tmp_path, json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "test-model", "base_url": "http://127.0.0.1:1/v1"},
        "auxiliary": {"title_generation": {"enabled": False}},
    }))
    provisioned = "loopback-provisioned-session-token-0123456789"
    if token_form == "file":
        tok_file = tmp_path / "session-token.txt"
        tok_file.write_text(provisioned + "\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", f"file:{tok_file}")
    else:
        monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", provisioned)
    monkeypatch.setenv("HERMES_HOME", str(home))

    port = _free_port()
    dist = tmp_path / "missing-dist-webapp"
    mount = wl.WebappMount(dist=dist, home=home, public_url=None)

    async def exercise():
        runner = GatewayRunner()
        runner.session_runtime_descriptor = {
            "runtime_protocol": 1, "state": "ready", "capabilities": [], "served_profiles": [],
        }
        await initialize_session_authority(runner, profile_id=str(home), instance_id="loopback-token-test")
        handle = await run_api.start_gateway_api(runner, host="127.0.0.1", port=port, webapp=mount)
        try:
            assert handle.app.state.withhold_session_token is True
            assert handle.app.state.auth_required is False
            origin = handle.api_origin
            ws_origin = origin.replace("http:", "ws:")

            async with httpx.AsyncClient(base_url=origin, timeout=15) as client:
                assert (await client.get("/api/status")).status_code == 200
                assert (await client.get("/")).status_code == 404
                assert (await client.get("/api/config")).status_code == 401
                assert (await client.get("/api/config", headers={"Authorization": "Bearer wrong"})).status_code == 401

                bearer = await client.get("/api/config", headers={"Authorization": f"Bearer {provisioned}"})
                assert bearer.status_code == 200, bearer.text
                header = await client.get("/api/config", headers={"X-Hermes-Session-Token": provisioned})
                assert header.status_code == 200, header.text

                # Browser credential rotation must not break the provisioned deployment token.
                browser_credential.rotate(wl.browser_session_token(home, rotate=True))
                after_rotate = await client.get("/api/config", headers={"Authorization": f"Bearer {provisioned}"})
                assert after_rotate.status_code == 200, after_rotate.text

            # Unauthenticated /api/ws and /api/pty are rejected pre-accept (HTTP 403).
            for ws_path in ("/api/ws", "/api/pty"):
                with pytest.raises(InvalidStatus) as rejected:
                    async with connect(f"{ws_origin}{ws_path}"):
                        pass
                assert rejected.value.response.status_code == 403

            # Provisioned token on /api/ws?token= must work.
            async with connect(f"{ws_origin}/api/ws?token={provisioned}") as ws:
                await ws.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session.list", "params": {}}))
                reply = {}
                for _ in range(10):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                    if msg.get("id") == 1:
                        reply = msg
                        break
                assert "result" in reply, reply

            # Wrong token on /api/ws?token= is rejected pre-accept (HTTP 403).
            with pytest.raises(InvalidStatus) as bad_ws:
                async with connect(f"{ws_origin}/api/ws?token=wrong-token"):
                    pass
            assert bad_ws.value.response.status_code == 403
        finally:
            await run_api.stop_gateway_api(handle)

    asyncio.run(exercise())


def test_live_listen_override_falls_back_to_dashboard_public_url(tmp_path, monkeypatch):
    """When ``--listen`` / ``HERMES_GATEWAY_LISTEN`` is used with ``webapp.public_url`` unset,
    ``dashboard.public_url`` engages the sign-in gate and is trusted as the public Host."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    import plugins.dashboard_auth.session_token as session_token_plugin

    home = _home(tmp_path, json.dumps({
        "gateway": {"multiplex_profiles": False},
        "model": {"provider": "custom", "default": "test-model", "base_url": "http://127.0.0.1:1/v1"},
        "auxiliary": {"title_generation": {"enabled": False}},
        "dashboard": {"public_url": "https://dash.example.net"},
    }))
    token = "listen-fallback-public-url-session-token-012345"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", token)
    monkeypatch.setattr(session_token_plugin, "_load_session_token_auth_section", dict)
    clear_providers()
    session_token_plugin.register(SimpleNamespace(register_dashboard_auth_provider=register_provider))

    port = _free_port()
    host, bound_port, mount, reason = webapp.listener_plan(home, listen=f"127.0.0.1:{port}")
    assert (host, bound_port, reason) == ("127.0.0.1", port, None)
    assert mount is not None and mount.public_url is None

    async def exercise():
        runner = GatewayRunner()
        runner.session_runtime_descriptor = {
            "runtime_protocol": 1, "state": "ready", "capabilities": [], "served_profiles": [],
        }
        await initialize_session_authority(runner, profile_id=str(home), instance_id="listen-public-url-test")
        handle = await run_api.start_gateway_api(runner, host=host, port=bound_port, webapp=mount)
        try:
            assert handle.app.state.auth_required is True
            assert handle.app.state.trusted_public_hosts == frozenset({"dash.example.net"})
            async with httpx.AsyncClient(base_url=handle.api_origin, timeout=15) as client:
                status_resp = await client.get("/api/status", headers={"Host": "dash.example.net"})
                assert status_resp.status_code == 200
                me = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
                assert me.status_code == 200 and me.json()["provider"] == "session-token"
        finally:
            await run_api.stop_gateway_api(handle)

    try:
        asyncio.run(exercise())
    finally:
        clear_providers()
