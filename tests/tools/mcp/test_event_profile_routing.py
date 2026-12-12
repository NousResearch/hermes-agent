"""MCP Events subscriptions belong to the caller, callbacks to the listener (#160415).

Real local MCP and HTTP transports; HTTPS termination and agent execution are not exercised.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent.secret_scope import is_multiplex_active, set_multiplex_active
from gateway.config import GatewayConfig, PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from hermes_constants import (
    get_routing_process_hermes_home, pin_process_hermes_home, process_hermes_home_is_pinned,
)
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer
from tests.tools.mcp.fixtures.fake_mcp_server import _FaultASGIWrapper
from tools.mcp import events
from tui_gateway.launch_profile_policy import launch_profile_runtime_scope, profile_config_scope


@contextmanager
def _scope(home):
    host = get_routing_process_hermes_home()
    scope = (launch_profile_runtime_scope(host) if home.resolve() == host.resolve()
             else profile_config_scope(home, launch_home=host))
    with scope:
        yield


@pytest.fixture
def homes(tmp_path, monkeypatch):
    host = tmp_path / ".hermes"
    for name in ("p2", "p3"):
        profile = host / "profiles" / name
        profile.mkdir(parents=True)
        profile.joinpath("config.yaml").write_text("{}\n", encoding="utf-8")
    host.joinpath("config.yaml").write_text(
        "gateway:\n  multiplex_profiles: true\nplatforms:\n  webhook:\n"
        "    enabled: true\n    extra:\n      public_url: https://hooks.example\n",
        encoding="utf-8",
    )
    prior_home = get_routing_process_hermes_home() if process_hermes_home_is_pinned() else None
    prior_multiplex = is_multiplex_active()
    monkeypatch.setenv("HERMES_HOME", str(host))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pin_process_hermes_home(host)
    set_multiplex_active(True)
    try:
        yield host, host / "profiles" / "p2"
    finally:
        pin_process_hermes_home(prior_home)
        set_multiplex_active(prior_multiplex)


def _signed_headers(body, secret, message_id):
    stamp = str(int(time.time()))
    signature = hmac.new(secret, f"{message_id}.{stamp}.".encode() + body, hashlib.sha256).digest()
    return {"Content-Type": "application/json", "webhook-id": message_id,
            "webhook-timestamp": stamp, "webhook-signature": "v1," + base64.b64encode(signature).decode()}


def _callback_app():
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "routes": {}}))
    adapter.gateway_runner = SimpleNamespace(config=GatewayConfig(multiplex_profiles=True))
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    app.router.add_post("/p/{profile}/webhooks/{route_name}", adapter._handle_webhook)
    return app


async def _wait_for_challenge(challenged, subscription):
    waiter = asyncio.create_task(challenged.wait())
    try:
        done, _ = await asyncio.wait({subscription, waiter}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        if subscription in done:
            assert "error" not in subscription.result(), subscription.result()
        assert challenged.is_set(), "MCP server did not verify the callback"
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["default", "p2"])
@pytest.mark.parametrize("kind", ["verification", "gap", "terminated"])
async def test_signed_control_callback_changes_only_the_route_owner(homes, owner, kind):
    from hermes_cli.webhook import _mutate_subscriptions

    host, served = homes
    other = host / "profiles" / "p3"
    secret = b"test-callback-key-32-bytes-long!!!"
    route_name = f"mcp-control-{owner}"
    route = {"profile": owner, "secret": "whsec_" + base64.b64encode(secret).decode(),
             "signature": "generic", "deliver": "log", "prompt": "Event: {data}",
             "mcp_event": {"server": "same", "name": "issue.opened", "arguments": {}}}
    owner_home = host if owner == "default" else served
    state_path = owner_home / "mcp_event_subscriptions.json"
    state_path.write_text(json.dumps({route_name: {"cursor": "before", "subscription_id": "test-sub"}}))
    host_state = host / "mcp_event_subscriptions.json"
    if owner != "default":
        host_state.write_text('{"host-control":{"cursor":"host-only"}}')
    other_state = other / "mcp_event_subscriptions.json"
    other_state.write_text('{"peer-control":{"cursor":"peer-only"}}')
    payload = {"type": kind, "challenge": "test-challenge", "cursor": "after"}
    body = json.dumps(payload).encode()
    prefix = "" if owner == "default" else "/p/p2"

    with _scope(host):
        _mutate_subscriptions(lambda subscriptions: subscriptions.update({route_name: route}))
        async with TestClient(TestServer(_callback_app())) as client:
            invalid = await client.post(prefix + f"/webhooks/{route_name}", data=body,
                                        headers=_signed_headers(body, b"wrong-key", "wrong-signature"))
            assert invalid.status == 404
            wrong_profile = await client.post(f"/p/p3/webhooks/{route_name}", data=body,
                                              headers=_signed_headers(body, secret, "wrong-profile"))
            assert wrong_profile.status == 404
            response = await client.post(prefix + f"/webhooks/{route_name}", data=body,
                                         headers=_signed_headers(body, secret, "right-profile"))
            assert response.status == 200, await response.text()
            result = await response.json()

    if kind == "verification":
        assert result == {"challenge": "test-challenge"}
        assert json.loads(state_path.read_text())[route_name]["cursor"] == "before"
    elif kind == "gap":
        assert json.loads(state_path.read_text())[route_name]["cursor"] == "after"
    else:
        assert route_name not in json.loads(state_path.read_text())
        assert route_name not in json.loads((host / "webhook_subscriptions.json").read_text())
    if owner != "default":
        assert json.loads(host_state.read_text()) == {"host-control": {"cursor": "host-only"}}
    assert json.loads(other_state.read_text()) == {"peer-control": {"cursor": "peer-only"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", ["default", "p2", "mirrored-env", "mirrored-inactive", "standalone", "cancelled"])
async def test_subscribe_verifies_callback_before_grant_and_keeps_owner_state(homes, monkeypatch, topology):
    host, served = homes
    home = host if topology == "default" else served
    listener = served if topology == "standalone" else host
    owner = "default" if topology in ("default", "standalone") else "p2"
    if topology in ("mirrored-env", "mirrored-inactive", "standalone"):
        monkeypatch.setenv("HERMES_HOME", str(served))
    if topology == "mirrored-inactive":
        set_multiplex_active(False)
    if topology == "standalone":
        pin_process_hermes_home(served)
        served.joinpath("config.yaml").write_text(json.dumps({
            "platforms": {"webhook": {"extra": {"public_url": "https://hooks.example"}}}}))
    original = _FaultASGIWrapper._maybe_inject_tool_fault
    verified = []
    challenged, release = asyncio.Event(), asyncio.Event()
    callback_loop = asyncio.get_running_loop()

    with _scope(listener):
        async with TestClient(TestServer(_callback_app())) as callback:
            async def verify_then_grant(wrapper, method, raw_body, send):
                if method == "events/subscribe":
                    delivery = json.loads(raw_body)["params"]["delivery"]
                    parsed = urlsplit(delivery["url"])
                    assert parsed.scheme == "https" and parsed.netloc == "hooks.example"
                    prefix = "" if owner == "default" else "/p/p2"
                    assert parsed.path.startswith(prefix + "/webhooks/")
                    # Only HTTPS termination is replaced by loopback; the path and
                    # secret come from the actual MCP request, not expected values.
                    target = str(callback.make_url(parsed.path))
                    key = base64.b64decode(delivery["secret"].removeprefix("whsec_"))
                    body = b'{"type":"verification","challenge":"subscribe-challenge"}'
                    if not verified:
                        assert not home.joinpath("mcp_event_subscriptions.json").exists()
                    async with httpx.AsyncClient(trust_env=False) as client:
                        denied = await client.post(target, content=body,
                                                   headers=_signed_headers(body, b"wrong-key", "subscribe-bad"))
                        assert denied.status_code == 404
                        response = await client.post(target, content=body,
                                                     headers=_signed_headers(body, key, "subscribe-good"))
                    assert response.status_code == 200, response.text
                    assert response.json() == {"challenge": "subscribe-challenge"}
                    verified.append(delivery["url"])
                    callback_loop.call_soon_threadsafe(challenged.set)
                    if topology == "cancelled":
                        future = asyncio.run_coroutine_threadsafe(release.wait(), callback_loop)
                        await asyncio.wrap_future(future)
                return await original(wrapper, method, raw_body, send)

            monkeypatch.setattr(_FaultASGIWrapper, "_maybe_inject_tool_fault", verify_then_grant)
            with RunningFakeHttpMcpServer() as srv, _scope(home):
                srv.faults.handle_events_rpc = True
                async with (streamable_http_client(srv.url) as (reader, writer),
                            ClientSession(reader, writer) as session):
                    args = {"name": "issue.opened", "arguments": {}, "deliver": "log"}
                    await session.initialize()
                    task = asyncio.create_task(events._subscribe_event(session, args, "same"))
                    try:
                        await _wait_for_challenge(challenged, task)
                        if topology == "cancelled":
                            name = next(iter(events._load_routes("same")))
                            await asyncio.to_thread(events._write_route, name, None)
                            release.set()
                        result = await asyncio.wait_for(task, timeout=10)
                    finally:
                        release.set()
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    if topology == "cancelled":
                        assert "error" in result
                        assert name not in events._load_state()
                    else:
                        assert "error" not in result, result
                        routes = events._load_routes("same")
                        name, route = next(iter(routes.items()))
                        assert route["profile"] == owner
                        assert events._load_state()[name]["url"] == verified[0]
                        assert events._load_state()[name]["subscription_id"] == "sub-wire-1"
                        peer = host / "profiles" / "p3"
                        with _scope(peer):
                            peer_name = events._route_name("same", "issue.opened", {})
                            events._write_route(peer_name, {**route, "profile": "p3"})
                            events._store_grant(peer_name, {"id": "peer-grant"}, "https://hooks.example/peer")
                        assert name != peer_name
                        assert set(events._load_routes("same")) == {name}
                        with pytest.raises(ValueError):
                            events._write_route(peer_name, None)
                        events.store_cursor(peer_name, "wrong-owner")
                        assert peer_name not in events._load_state()
                        server = SimpleNamespace(name="same", session=session, _rpc_lock=asyncio.Lock())
                        assert await events.refresh_server_subscriptions(server, force=True) > 0
                        assert len(verified) == 2 and verified[0] == verified[1]
                        refresh = [p for method, p in srv.faults.events_seen
                                   if method == "events/subscribe" and p.get("cursor") == "cur-wire-1"]
                        assert len(refresh) == 1
                        removed = await events._unsubscribe_event(session, args, "same")
                        assert "error" not in removed, removed
                        assert name not in events._load_state()
                        with _scope(peer):
                            peer_state = events._load_state()[peer_name]
                            assert peer_state["subscription_id"] == "peer-grant"
                            assert "cursor" not in peer_state
                    assert name not in json.loads(listener.joinpath("webhook_subscriptions.json").read_text())
                    assert srv.faults.events_seen[-1][0] == "events/unsubscribe"
                    assert srv.faults.events_seen[-1][1]["delivery"]["url"] == verified[0]
                    if owner == "p2":
                        assert not host.joinpath("mcp_event_subscriptions.json").exists()
                        assert not served.joinpath("webhook_subscriptions.json").exists()
