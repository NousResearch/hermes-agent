"""Per-route ``signature`` pin: a captured body-only MAC cannot be relabelled under another header family (#84265)."""
import base64
import hashlib
import hmac
import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter

SECRET = "route-secret"
BODY = b'{"event_type":"push","n":1}'


def _adapter(route: dict) -> WebhookAdapter:
    return WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": SECRET, "routes": {"r": {"prompt": "x", **route}}}))


def _app(adapter: WebhookAdapter) -> web.Application:
    app = web.Application()
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    mount_authority(app, adapter)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


def _mac(data: bytes) -> str:
    return hmac.new(SECRET.encode(), data, hashlib.sha256).hexdigest()


def _v2_headers() -> dict:
    ts = str(int(time.time()))
    return {"X-Webhook-Signature-V2": _mac(ts.encode() + b"." + BODY), "X-Webhook-Timestamp": ts}


def _standard_headers() -> dict:
    msg_id, ts = "msg_1", str(int(time.time()))
    digest = hmac.new(SECRET.encode(), f"{msg_id}.{ts}.".encode() + BODY, hashlib.sha256).digest()
    return {"webhook-id": msg_id, "webhook-timestamp": ts, "webhook-signature": "v1," + base64.b64encode(digest).decode()}



async def _post(adapter: WebhookAdapter, headers: dict, request_id: str) -> int:
    async with TestClient(TestServer(_app(adapter))) as cli:
        resp = await cli.post("/webhooks/r", data=BODY, headers={
            "Content-Type": "application/json", "X-Request-ID": request_id, **headers})
        return resp.status


@pytest.mark.asyncio
async def test_unknown_signature_pin_fails_closed():
    adapter = _adapter({"signature": "githubb"})
    with pytest.raises(ValueError, match="signature"):
        adapter._validate_route("r", adapter._routes["r"])
    assert await _post(adapter, {"X-Hub-Signature-256": "sha256=" + _mac(BODY)}, "gh") == 403


# Each supported header family, correctly signed with the route secret, and the families each pin admits.
_FAMILY_HEADERS = {
    "v2": _v2_headers, "standard": _standard_headers, "linear": lambda: {"Linear-Signature": _mac(BODY)},
    "github": lambda: {"X-Hub-Signature-256": "sha256=" + _mac(BODY)}, "gitlab": lambda: {"X-Gitlab-Token": SECRET},
    "jira": lambda: {"X-Hub-Signature": "sha256=" + _mac(BODY)}}
_PIN_ADMITS = {"generic": {"v2", "standard"}, "github": {"github"}, "gitlab": {"gitlab", "standard"},
               "linear": {"linear"}, "jira": {"jira"}}


@pytest.mark.parametrize("family", sorted(_FAMILY_HEADERS))
@pytest.mark.parametrize("pin", sorted(_PIN_ADMITS))
@pytest.mark.asyncio
async def test_each_pin_admits_only_its_own_families(pin, family):
    expected = 202 if family in _PIN_ADMITS[pin] else 404
    assert await _post(_adapter({"signature": pin}), _FAMILY_HEADERS[family](), f"{pin}-{family}") == expected


@pytest.mark.asyncio
async def test_jira_event_filter_reads_webhook_event_from_the_body():
    """Jira names the event in the payload's ``webhookEvent``; it sends no event header."""
    adapter = _adapter({"signature": "jira", "events": ["jira:issue_created"]})
    async with TestClient(TestServer(_app(adapter))) as cli:
        async def post(event: str):
            body = json.dumps({"webhookEvent": event, "issue": {"key": "PROJ-1"}}).encode()
            resp = await cli.post("/webhooks/r", data=body, headers={
                "Content-Type": "application/json", "X-Hub-Signature": "sha256=" + _mac(body)})
            return resp.status, await resp.json()

        status, reply = await post("jira:issue_updated")
        assert (status, reply["status"], reply["event"]) == (200, "ignored", "jira:issue_updated")
        status, _ = await post("jira:issue_created")
        assert status == 202
