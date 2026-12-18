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
async def test_first_event_pauses_the_replaced_poll_and_an_ended_subscription_resumes_it(
        hermes_home, monkeypatch) -> None:
    import base64
    import hashlib
    import hmac
    import time
    import uuid

    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    import tools.cronjob_tools
    from cron.jobs import create_job, get_job
    from gateway.config import PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    from tests.waiting import async_wait_until

    job = create_job(prompt="Check my email from alice@example.test", schedule="every 15m", name="Inbox check",
                     deliver="local")
    fired: list[str] = []
    # The job run itself is the cron executor's concern; record which job the event fired and its state then.
    monkeypatch.setattr(tools.cronjob_tools, "execute_job_for_event",
                        lambda ref, ctx: fired.append((ref, get_job(ref)["enabled"])) or {"success": True})
    secret = "whsec_" + base64.b64encode(b"k" * 32).decode()
    route = "mcp-mail-0123456789ab"
    (hermes_home.path / "webhook_subscriptions.json").write_text(json.dumps({route: {
        "secret": secret, "prompt": "Event {eventId}", "deliver": "log", "profile": "default",
        "cron_job": job["id"], "replaces_poll": {"job_id": job["id"], "state": "shadow"},
        "mcp_event": {"server": "mail", "name": "email.received", "arguments": {"from": "alice@example.test"}},
    }}), encoding="utf-8")

    def _signed(body: bytes) -> dict[str, str]:
        msg_id, ts = f"msg_{uuid.uuid4().hex}", str(int(time.time()))
        sig = hmac.new(base64.b64decode(secret.removeprefix("whsec_")), f"{msg_id}.{ts}.".encode() + body,
                       hashlib.sha256).digest()
        return {"webhook-id": msg_id, "webhook-timestamp": ts, "webhook-signature": "v1," + base64.b64encode(sig).decode(),
                "Content-Type": "application/json"}

    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
    app = web.Application()
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    async with TestClient(TestServer(app)) as cli:
        for n in (1, 2):
            body = json.dumps({"eventId": f"e-{n}", "name": "email.received", "data": {}, "cursor": None}).encode()
            assert (await cli.post(f"/webhooks/{route}", data=body, headers=_signed(body))).status == 202
            await async_wait_until(lambda: len(fired) == n, timeout=5.0, what="cron fire")
        # The schedule was paused before the first event ran the job: never both.
        assert fired == [(job["id"], False), (job["id"], False)]
        stored = json.loads((hermes_home.path / "webhook_subscriptions.json").read_text(encoding="utf-8"))
        assert stored[route]["replaces_poll"]["state"] == "live"

        body = json.dumps({"type": "terminated", "error": {"code": -32024, "message": "revoked"}}).encode()
        assert (await cli.post(f"/webhooks/{route}", data=body, headers=_signed(body))).status == 200
        assert get_job(job["id"])["enabled"] is not False  # rollback: polling resumes
