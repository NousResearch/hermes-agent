"""Real gateway MCP reload, cooldown, disabled-reconcile, and multiplex discovery journeys."""

from __future__ import annotations

import json

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import (
    discover_mcp_tools,
    mcp_servers_not_connected,
    mcp_servers_ready,
    retry_mcp_connections_now,
)
from tools.mcp.runtime import reconcile_mcp_servers_with_config, wake_disconnected_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_gateway_reconcile_adds_updates_and_disables_without_respawning_disabled(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv1, RunningFakeHttpMcpServer() as srv2:
        hermes_home.write_config({"mcp_servers": {"s1": {"url": srv1.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "s1" in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is not None

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        res = reconcile_mcp_servers_with_config()
        assert "s2" in res.get("added", []) or "s2" in mcp_servers_ready()
        entry2 = registry.get_entry("mcp__s2__read_item")
        assert entry2 is not None
        assert json.loads(json.loads(entry2.handler({"item_id": "g2"}))["result"])["item_id"] == "g2"

        hermes_home.write_config({
            "mcp_servers": {
                "s1": {"url": srv1.url, "enabled": False, "trust": "full"},
                "s2": {"url": srv2.url, "trust": "full"},
            }
        })
        reconcile_mcp_servers_with_config()
        wake_disconnected_mcp_servers()
        assert "s1" not in mcp_servers_ready()
        assert registry.get_entry("mcp__s1__read_item") is None
        assert "s2" in mcp_servers_ready()


def test_gateway_failed_server_respects_cooldown_until_explicit_retry(hermes_home, fake_clock) -> None:
    from tools.mcp import manager as mcp_manager

    fake_clock.install(mcp_manager)
    hermes_home.write_config({"mcp_servers": {"dead": {"url": "http://127.0.0.1:1/mcp", "connect_timeout": 1}}})
    discover_mcp_tools()
    assert "dead" in mcp_servers_not_connected()

    retry_mcp_connections_now()
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"dead": {"url": srv.url, "trust": "full"}}})
        reconcile_mcp_servers_with_config()
        assert "dead" in mcp_servers_ready()


@pytest.mark.asyncio
async def test_gateway_webhook_mcp_event_route_challenge_dedup_and_control_envelopes(hermes_home) -> None:
    import base64
    import hashlib
    import hmac
    import time
    import uuid

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    from tests.waiting import async_wait_until

    secret = "whsec_" + base64.b64encode(b"k" * 32).decode()
    wrong_secret = "whsec_" + base64.b64encode(b"x" * 32).decode()
    route = "mcp-ambush-0123456789ab"
    route_doc = {
        route: {
            "secret": secret,
            "prompt": "Event {eventId}: {data.feed_id}",
            "deliver": "log",
            "profile": "default",
            "mcp_event": {"server": "ambush", "name": "feed.emission.created", "arguments": {}},
        }
    }
    (hermes_home.path / "webhook_subscriptions.json").write_text(json.dumps(route_doc), encoding="utf-8")

    def _signed_headers(body: bytes, signing_secret: str = secret) -> dict[str, str]:
        msg_id, ts = f"msg_{uuid.uuid4().hex}", str(int(time.time()))
        key = base64.b64decode(signing_secret.removeprefix("whsec_"))
        sig = hmac.new(key, f"{msg_id}.{ts}.".encode() + body, hashlib.sha256).digest()
        return {
            "webhook-id": msg_id,
            "webhook-timestamp": ts,
            "webhook-signature": "v1," + base64.b64encode(sig).decode(),
            "X-MCP-Subscription-Id": "sub_1",
            "Content-Type": "application/json",
        }

    dispatched: list[object] = []

    async def _record(event) -> None:
        dispatched.append(event)

    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    adapter.handle_message = _record  # type: ignore[method-assign]
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)

    async with TestClient(TestServer(app)) as cli:
        challenge_body = json.dumps({"type": "verification", "challenge": "nonce-123"}).encode()
        resp = await cli.post(f"/webhooks/{route}", data=challenge_body, headers=_signed_headers(challenge_body))
        assert resp.status == 200 and await resp.json() == {"challenge": "nonce-123"}
        forged = await cli.post(f"/webhooks/{route}", data=challenge_body, headers=_signed_headers(challenge_body, wrong_secret))
        assert forged.status == 404
        assert dispatched == []

        occ_body = json.dumps({
            "eventId": "e-1",
            "name": "feed.emission.created",
            "timestamp": "2026-10-16T00:00:00Z",
            "data": {"feed_id": "f-1"},
            "cursor": None,
        }).encode()
        first = await cli.post(f"/webhooks/{route}", data=occ_body, headers=_signed_headers(occ_body))
        retry = await cli.post(f"/webhooks/{route}", data=occ_body, headers=_signed_headers(occ_body))
        assert first.status == 202
        assert retry.status == 200 and (await retry.json())["status"] == "duplicate"
        await async_wait_until(lambda: len(dispatched) == 1, timeout=5.0, what="webhook event dispatch")
        assert getattr(dispatched[0], "text", "") == "Event e-1: f-1"

        gap_body = json.dumps({"type": "gap", "cursor": "c-9"}).encode()
        gap_resp = await cli.post(f"/webhooks/{route}", data=gap_body, headers=_signed_headers(gap_body))
        assert gap_resp.status == 200
        assert json.loads((hermes_home.path / "mcp_event_subscriptions.json").read_text(encoding="utf-8"))[route]["cursor"] == "c-9"
        assert len(dispatched) == 1

        term_body = json.dumps({"type": "terminated", "error": {"code": -32024, "message": "Forbidden"}}).encode()
        term_resp = await cli.post(f"/webhooks/{route}", data=term_body, headers=_signed_headers(term_body))
        assert term_resp.status == 200
        assert route not in json.loads((hermes_home.path / "webhook_subscriptions.json").read_text(encoding="utf-8"))
        assert route not in json.loads((hermes_home.path / "mcp_event_subscriptions.json").read_text(encoding="utf-8"))
        assert len(dispatched) == 1


@pytest.mark.asyncio
async def test_gateway_headless_discovery_suppresses_interactive_oauth_even_under_force(
    hermes_home,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import webbrowser

    from gateway.run import _discover_gateway_mcp_tools
    from tests.tools.mcp.fixtures import RunningFakeOAuthServer
    from tools.mcp.auth import force_interactive_oauth

    browser_opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **kw: browser_opened.append(url) or False)

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        hermes_home.write_config({
            "mcp_servers": {
                "headless_oauth": {"url": mcp_srv.url, "auth": "oauth", "connect_timeout": 5}
            }
        })
        with force_interactive_oauth():
            await _discover_gateway_mcp_tools(types.SimpleNamespace(multiplex_profiles=False))

    assert browser_opened == []
    assert "headless_oauth" not in mcp_servers_ready()


@pytest.mark.asyncio
async def test_gateway_polled_mcp_events_reach_the_webhook_route_once_and_keep_their_cursor(hermes_home) -> None:
    """Without a public URL a subscription is polled: each event is posted, signed, to the real local
    listener, a repeat is dropped by eventId, and the cursor moves only after its page is delivered."""
    import asyncio
    import socket
    import time

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    from tests.waiting import async_wait_until
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.events import _load_routes, _load_state, _subscribe_event, _unsubscribe_event, refresh_server_subscriptions
    from tools.mcp.models import get_runtime_store

    dispatched: list[object] = []

    async def _record(event) -> None:
        dispatched.append(event)

    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    adapter.handle_message = _record  # type: ignore[method-assign]
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)

    def _on_mcp_loop(factory):
        return asyncio.to_thread(mcp_runtime._run_on_mcp_loop, factory, timeout=10.0)

    def _occurrence(event_id: str) -> dict:
        return {"eventId": event_id, "name": "issue.opened", "timestamp": "2026-12-17T00:00:00Z", "data": {"n": event_id}}

    async with TestServer(app, host="127.0.0.1") as listener:
        with RunningFakeHttpMcpServer() as srv:
            srv.faults.handle_events_rpc = True
            hermes_home.write_config({
                "platforms": {"webhook": {"enabled": True, "extra": {"host": "127.0.0.1", "port": listener.port}}},
                "mcp_servers": {"evsrv": {"url": srv.url, "trust": "full", "events": True}},
            })
            await asyncio.to_thread(discover_mcp_tools)
            store = get_runtime_store()
            with store.lock:
                server_task = next(iter(store.servers.values()))

            srv.faults.events_poll_pages = {None: {"events": [], "cursor": "p-0", "hasMore": False, "nextPollMs": 5}}
            out = await _on_mcp_loop(lambda: _subscribe_event(
                server_task.session, {"name": "issue.opened", "arguments": {"repo": "hermes"}}, "evsrv"))
            assert out["subscribed"]["delivery"] == "poll", out
            route = next(iter(_load_routes("evsrv")))
            assert _load_state()[route]["cursor"] == "p-0"
            method, params = srv.faults.events_seen[-1]
            assert (method, params["name"], params["arguments"], params["cursor"]) == (
                "events/poll", "issue.opened", {"repo": "hermes"}, None)
            method, headers = srv.faults.events_headers_seen[-1]
            assert (method, headers.get("mcp-name"), headers.get("mcp-param-repo")) == (
                "events/poll", "issue.opened", "hermes")

            srv.faults.events_poll_pages = {
                "p-0": {"events": [_occurrence("e-1")], "cursor": "p-1", "hasMore": True},
                "p-1": {"events": [_occurrence("e-1"), _occurrence("e-2")], "cursor": "p-2", "hasMore": False, "nextPollMs": 5},
            }
            poll_due: dict[str, float] = {}
            before = time.time()
            next_due = await _on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True, poll_due=poll_due))
            assert {"p-0", "p-1"} <= {p["cursor"] for m, p in srv.faults.events_seen if m == "events/poll"}
            assert _load_state()[route]["cursor"] == "p-2"
            assert next_due - before >= 1.0  # nextPollMs 5 is held to the 1-second floor
            await async_wait_until(lambda: len(dispatched) == 2, timeout=5.0, what="polled event dispatch")
            assert [getattr(e, "message_id", None) for e in dispatched] == ["mcp-event:e-1", "mcp-event:e-2"]

            with socket.socket() as closed:
                closed.bind(("127.0.0.1", 0))
                dead_port = closed.getsockname()[1]
            hermes_home.write_config({"platforms": {"webhook": {"extra": {"port": dead_port}}}})
            srv.faults.events_poll_pages["p-2"] = {"events": [_occurrence("e-3")], "cursor": "p-3", "hasMore": False}
            failures: dict = {}
            await _on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True, failures=failures, poll_due=poll_due))
            assert route in failures and _load_state()[route]["cursor"] == "p-2"

            hermes_home.write_config({"platforms": {"webhook": {"extra": {"port": listener.port}}}})
            await _on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True, failures=failures, poll_due=poll_due))
            assert route not in failures and _load_state()[route]["cursor"] == "p-3"
            await async_wait_until(lambda: len(dispatched) == 3, timeout=5.0, what="redelivered event dispatch")

            out = await _on_mcp_loop(lambda: _unsubscribe_event(
                server_task.session, {"name": "issue.opened", "arguments": {"repo": "hermes"}}, "evsrv"))
            assert "unsubscribed" in out and _load_routes("evsrv") == {}
            assert not [m for m, _ in srv.faults.events_seen if m == "events/unsubscribe"]


def test_gateway_mcp_event_subscribe_without_a_webhook_listener_says_what_to_enable(hermes_home) -> None:
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.events import _load_routes, _subscribe_event
    from tools.mcp.models import get_runtime_store

    with RunningFakeHttpMcpServer() as srv:
        srv.faults.handle_events_rpc = True
        hermes_home.write_config({"mcp_servers": {"evsrv": {"url": srv.url, "trust": "full", "events": True}}})
        discover_mcp_tools()
        store = get_runtime_store()
        with store.lock:
            server_task = next(iter(store.servers.values()))
        out = mcp_runtime._run_on_mcp_loop(
            lambda: _subscribe_event(server_task.session, {"name": "issue.opened", "arguments": {}}, "evsrv"), timeout=10.0)
        assert "enable platforms.webhook" in out["error"]
        assert _load_routes("evsrv") == {}
        assert not [m for m, _ in srv.faults.events_seen if m == "events/poll"]
