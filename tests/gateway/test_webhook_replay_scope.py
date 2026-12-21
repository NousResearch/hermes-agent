"""Webhook replay/credential invariants that the durable ledger does not cover (PR #106742 security lane)."""
import base64
import hashlib
import hmac
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter


def _adapter(routes):
    return WebhookAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0, "routes": routes}))


def _signed(secret, body, delivery):
    return {"X-Hub-Signature-256": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest(),
            "X-GitHub-Delivery": delivery, "X-GitHub-Event": "issues", "Content-Type": "application/json"}


@pytest.mark.asyncio
async def test_cron_route_replay_fires_the_job_once():
    """cron_job routes never reach the durable ledger, so a replayed signed delivery must not re-fire."""
    a = _adapter({"nightly": {"secret": "s", "prompt": "x", "cron_job": "job1"}})
    fired = []
    a._handle_cron_trigger = lambda *args, **kw: (fired.append(args[4]),
                                                 web.json_response({"status": "accepted"}, status=202))[1]
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", a._handle_webhook)
    body = b'{"k":1}'
    async with TestClient(TestServer(app)) as c:
        statuses = [(await c.post("/webhooks/nightly", data=body, headers=_signed("s", body, "CAP"))).status
                    for _ in range(3)]
    assert len(fired) == 1, (statuses, fired)


def test_adding_a_dynamic_route_keeps_the_adapter_credential():
    """An unrelated hot-reloaded subscription must not re-key the connector of admitted deliveries."""
    from gateway.run import GatewayRunner
    a = _adapter({"victim": {"secret": "v", "prompt": "x"}})
    before = GatewayRunner._adapter_credential_fingerprint(a)
    a._dynamic_routes = {"agent-made": {"secret": "n", "prompt": "y"}}
    a._routes = {**a._dynamic_routes, **a._static_routes}
    assert GatewayRunner._adapter_credential_fingerprint(a) == before


def _hex(secret, data):
    return hmac.new(secret.encode(), data, hashlib.sha256).hexdigest()


_WHSEC_KEY = b"k" * 24


def _family_headers(family, body, ts):
    """Headers a sender of *family* signs *body* with (secret ``s``), no delivery id header."""
    if family == "v2":
        return {"X-Webhook-Signature-V2": _hex("s", ts.encode() + b"." + body), "X-Webhook-Timestamp": ts}
    if family == "github":
        return {"X-Hub-Signature-256": "sha256=" + _hex("s", body), "X-GitHub-Event": "issues"}
    if family == "linear":
        return {"Linear-Signature": _hex("s", body)}
    if family == "gitlab":
        return {"X-Gitlab-Token": "s", "X-Gitlab-Event": "Push Hook", "webhook-timestamp": ts}
    sig = base64.b64encode(hmac.new(_WHSEC_KEY, b"msg_1." + ts.encode() + b"." + body, hashlib.sha256).digest())
    return {"svix-id": "msg_1", "svix-timestamp": ts, "svix-signature": "v1," + sig.decode()}


def _secret(family):
    return "whsec_" + base64.b64encode(_WHSEC_KEY).decode() if family == "standard" else "s"


async def _cron_runs(family, requests):
    """POST each ``(body, headers)`` to a signed cron_job route through the real handler; the runs fired."""
    a = _adapter({"r": {"secret": _secret(family), "prompt": "x", "cron_job": "job1"}})
    fired = []
    a._handle_cron_trigger = lambda *args, **kw: (fired.append(args[4]),
                                                 web.json_response({"status": "accepted"}, status=202))[1]
    app = web.Application()
    app.router.add_post("/webhooks/{route_name}", a._handle_webhook)
    async with TestClient(TestServer(app)) as c:
        for body, headers in requests:
            response = await c.post("/webhooks/r", data=body, headers={**headers, "Content-Type": "application/json"})
            assert response.status in (200, 202), await response.text()
    return fired


@pytest.mark.asyncio
@pytest.mark.parametrize("family, id_header", [
    ("v2", "X-Request-ID"), ("github", "X-GitHub-Delivery"), ("linear", "X-Request-ID"),
    ("gitlab", "webhook-id"), ("standard", "X-GitHub-Delivery"), ("standard", "webhook-id")])
async def test_signed_request_resent_under_a_fresh_id_header_runs_once(family, id_header):
    """The id header is not covered by the signature, so changing it must not make the same signed
    request a new delivery; the identity comes from what the authenticated scheme signs."""
    body, ts = b'{"k":1}', str(int(time.time()))
    signed = _family_headers(family, body, ts)
    fired = await _cron_runs(family, [(body, {**signed, id_header: delivery}) for delivery in ("A", "B", "C")])
    assert len(fired) == 1, fired


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["v2", "github", "linear", "gitlab", "standard"])
async def test_provider_redelivery_is_still_a_duplicate_and_distinct_events_still_run(family):
    ts = str(int(time.time()))
    first, second = b'{"k":1}', b'{"k":2}'
    first_headers = {**_family_headers(family, first, ts), "X-GitHub-Delivery": "D1"}
    second_headers = _family_headers(family, second, ts)
    if family == "standard":  # a Standard Webhooks sender gives every event its own signed message id
        sig = base64.b64encode(hmac.new(_WHSEC_KEY, b"msg_2." + ts.encode() + b"." + second, hashlib.sha256).digest())
        second_headers = {"svix-id": "msg_2", "svix-timestamp": ts, "svix-signature": "v1," + sig.decode()}
    fired = await _cron_runs(family, [(first, first_headers), (first, first_headers),
                                      (second, {**second_headers, "X-GitHub-Delivery": "D2"})])
    assert len(fired) == 2 and len(set(fired)) == 2, fired


@pytest.mark.asyncio
async def test_v2_identity_is_the_signed_timestamp_and_body():
    """Generic V2 signs ``<timestamp>.<body>``: the same body signed at another time is another delivery,
    and the exact signed pair stays one delivery. All three share one X-Request-ID, so only the signed
    timestamp tells the first two apart (the parametrized test above covers a changed id header)."""
    body, now = b'{"k":1}', int(time.time())
    first, later = _family_headers("v2", body, str(now)), _family_headers("v2", body, str(now - 5))
    fired = await _cron_runs("v2", [(body, {**first, "X-Request-ID": "A"}), (body, {**later, "X-Request-ID": "A"}),
                                    (body, {**first, "X-Request-ID": "A"})])
    assert len(fired) == 2, fired
