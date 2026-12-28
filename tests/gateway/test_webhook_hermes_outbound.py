"""Hermes -> Hermes: a ``hooks.outbound`` delivery is accepted by Hermes's own inbound webhook route (#127471).

The delivery is built by the real ``agent.outbound_webhooks._build_delivery`` and POSTed with the
headers ``_deliver`` sends.
"""
import asyncio
import contextlib
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent import outbound_webhooks
from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter

SECRET = "peer-secret"
BODY = b'{"hook_event_name":"kanban_task_blocked","delivery_id":"d1"}'


def _adapter(route: dict) -> WebhookAdapter:
    return WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": SECRET, "routes": {"r": {"prompt": "x", **route}}}))


def _app(adapter: WebhookAdapter) -> web.Application:
    app = web.Application()
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


def _delivery(secret, delivery_id: str = "d1") -> dict:
    target = outbound_webhooks.WebhookTarget(url="http://unused/webhooks/r", events=["kanban_task_blocked"],
                                             secret=secret)
    return outbound_webhooks._build_delivery("kanban_task_blocked", target, BODY, delivery_id)


async def _post_all(adapter: WebhookAdapter, *deliveries: dict) -> list:
    out = []
    async with TestClient(TestServer(_app(adapter))) as cli:
        for delivery in deliveries:
            resp = await cli.post("/webhooks/r", data=delivery["body"], headers=delivery["headers"])
            body = await resp.json() if resp.content_type == "application/json" else {}
            out.append((resp.status, body.get("status")))
    return out


@pytest.mark.parametrize("route", [{}, {"signature": "generic"}], ids=["unpinned", "pinned-generic"])
@pytest.mark.asyncio
async def test_outbound_delivery_accepted_by_inbound_route(route):
    delivery = _delivery(SECRET)
    delivery["headers"] = outbound_webhooks._signed_headers(delivery)
    # The body-only GitHub-style header stays for existing third-party receivers.
    assert delivery["headers"]["X-Hermes-Signature-256"].startswith("sha256=")
    [(status, _)] = await _post_all(_adapter(route), delivery)
    assert status == 202


@pytest.mark.asyncio
async def test_sender_retry_after_a_lost_answer_is_not_run_twice(monkeypatch):
    """The receiver accepts, the answer is lost, the sender retries a second later: one turn, not two."""
    sent = []

    def lose_first_answer(req, timeout):
        sent.append({"body": req.data, "headers": dict(req.header_items())})
        if len(sent) == 1:
            raise TimeoutError("answer lost")
        return contextlib.nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(outbound_webhooks, "_opener", SimpleNamespace(open=lose_first_answer))
    await asyncio.to_thread(outbound_webhooks._deliver, _delivery(SECRET, "d-retry"))
    assert len(sent) == 2
    first, second = await _post_all(_adapter({"signature": "generic"}), *sent)
    assert first[0] == 202
    assert second == (200, "duplicate")
