"""Per-route ``signature`` pin: a captured body-only MAC cannot be relabelled under another header family (#84265)."""
import base64
import hashlib
import hmac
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
    "github": lambda: {"X-Hub-Signature-256": "sha256=" + _mac(BODY)}, "gitlab": lambda: {"X-Gitlab-Token": SECRET}}
_PIN_ADMITS = {"generic": {"v2", "standard"}, "github": {"github"}, "gitlab": {"gitlab", "standard"},
               "linear": {"linear"}}


@pytest.mark.parametrize("family", sorted(_FAMILY_HEADERS))
@pytest.mark.parametrize("pin", sorted(_PIN_ADMITS))
@pytest.mark.asyncio
async def test_each_pin_admits_only_its_own_families(pin, family):
    expected = 202 if family in _PIN_ADMITS[pin] else 404
    assert await _post(_adapter({"signature": pin}), _FAMILY_HEADERS[family](), f"{pin}-{family}") == expected


@pytest.mark.asyncio
async def test_custom_hmac_sha256_hex_plain_style_pinned():
    """Plain-style hex HMAC-SHA256 accepts only its pinned header and rejects built-in families."""
    adapter = _adapter({"signature": "hmac-sha256", "signature_header": "Plain-Request-Signature"})
    assert await _post(adapter, {"Plain-Request-Signature": _mac(BODY)}, "plain-ok") == 202
    assert await _post(adapter, {"Plain-Request-Signature": _mac(BODY).upper()}, "plain-upper") == 200  # deduped same body
    assert await _post(adapter, {"Plain-Request-Signature": "deadbeef"}, "plain-bad") == 404
    assert await _post(adapter, {"Linear-Signature": _mac(BODY)}, "wrong-hdr") == 404
    assert await _post(adapter, _v2_headers(), "v2-rejected") == 404


@pytest.mark.asyncio
async def test_custom_hmac_sha256_base64_shopify_style():
    b64_sig = base64.b64encode(hmac.new(SECRET.encode(), BODY, hashlib.sha256).digest()).decode()
    shopify = _adapter({
        "signature": "hmac-sha256",
        "signature_header": "X-Shopify-Hmac-Sha256",
        "signature_encoding": "base64",
    })
    assert await _post(shopify, {"X-Shopify-Hmac-Sha256": b64_sig}, "shop-ok") == 202
    assert await _post(shopify, {"X-Shopify-Hmac-Sha256": _mac(BODY)}, "shop-hex-bad") == 404


@pytest.mark.asyncio
async def test_custom_hmac_sha256_prefix_notion_style():
    notion = _adapter({
        "signature": "hmac-sha256",
        "signature_header": "X-Notion-Signature",
        "signature_prefix": "sha256=",
    })
    assert await _post(notion, {"X-Notion-Signature": "sha256=" + _mac(BODY)}, "notion-ok") == 202
    assert await _post(notion, {"X-Notion-Signature": _mac(BODY)}, "notion-no-prefix") == 404


@pytest.mark.asyncio
async def test_unpinned_route_never_accepts_custom_hmac_header():
    adapter = _adapter({})
    assert await _post(adapter, {"Plain-Request-Signature": _mac(BODY)}, "unpinned-plain") == 404


@pytest.mark.parametrize("bad_route", [
    {"signature": "hmac-sha256"},
    {"signature": "hmac-sha256", "signature_header": "X-Webhook-Signature"},
    {"signature": "hmac-sha256", "signature_header": "Bad Header!"},
    {"signature": "hmac-sha256", "signature_header": "Plain-Request-Signature", "signature_encoding": "sha1"},
])
@pytest.mark.asyncio
async def test_invalid_custom_hmac_config_fails_closed(bad_route):
    adapter = _adapter(bad_route)
    with pytest.raises(ValueError):
        adapter._validate_route("r", adapter._routes["r"])
    assert await _post(adapter, {"Plain-Request-Signature": _mac(BODY)}, "bad-cfg") == 403


@pytest.mark.asyncio
async def test_declarative_event_type_matching_header_path_and_eventType():
    async def _post_body(adapter: WebhookAdapter, body: bytes, headers: dict) -> tuple[int, dict]:
        async with TestClient(TestServer(_app(adapter))) as cli:
            resp = await cli.post("/webhooks/r", data=body, headers={"Content-Type": "application/json", **headers})
            return resp.status, await resp.json()

    # 1. Default supports camelCase eventType (Plain)
    plain_body = b'{"eventType":"thread.email_received","id":"evt_1"}'
    plain_adapter = _adapter({
        "signature": "hmac-sha256",
        "signature_header": "Plain-Request-Signature",
        "events": ["thread.email_received"],
    })
    st, data = await _post_body(plain_adapter, plain_body, {"Plain-Request-Signature": _mac(plain_body)})
    assert st == 202 and data["event"] == "thread.email_received"

    # 2. Explicit event_type_header (Shopify style)
    shop_body = b'{"id":42}'
    b64_sig = base64.b64encode(hmac.new(SECRET.encode(), shop_body, hashlib.sha256).digest()).decode()
    shop_adapter = _adapter({
        "signature": "hmac-sha256",
        "signature_header": "X-Shopify-Hmac-Sha256",
        "signature_encoding": "base64",
        "event_type_header": "X-Shopify-Topic",
        "events": ["orders/create"],
    })
    st, data = await _post_body(shop_adapter, shop_body, {
        "X-Shopify-Hmac-Sha256": b64_sig, "X-Shopify-Topic": "orders/create"})
    assert st == 202 and data["event"] == "orders/create"
    st_ign, data_ign = await _post_body(shop_adapter, shop_body, {
        "X-Shopify-Hmac-Sha256": b64_sig, "X-Shopify-Topic": "orders/cancelled"})
    assert st_ign == 200 and data_ign["status"] == "ignored"

    # A numeric event code still matches a numeric ``events`` entry
    for route, code_body in (({}, b'{"type":2}'), ({"event_type_path": "meta.code"}, b'{"meta":{"code":2}}')):
        st, data = await _post_body(_adapter({"events": [2], "prompt": "code {event_type}", **route}), code_body,
                                    {"X-Hub-Signature-256": "sha256=" + _mac(code_body)})
        assert st == 202 and data["event"] == 2

    # 3. Explicit event_type_path (nested JSON)
    nested_body = b'{"meta":{"kind":"page_updated"}}'
    nested_adapter = _adapter({
        "signature": "hmac-sha256",
        "signature_header": "X-Custom-Sig",
        "event_type_path": "meta.kind",
        "events": ["page_updated"],
    })
    st, data = await _post_body(nested_adapter, nested_body, {"X-Custom-Sig": _mac(nested_body)})
    assert st == 202 and data["event"] == "page_updated"


@pytest.mark.asyncio
async def test_labelled_signature_header_binds_its_timestamp():
    """``timestamp=<unix>,signature=<hex>`` (Buildkite, Stripe): the timestamp is signed, fresh and unambiguous."""
    route = {"signature": "hmac-sha256", "signature_header": "X-Buildkite-Signature",
             "signature_key": "signature", "signature_timestamp_key": "timestamp"}

    async def post(header: str) -> int:
        return await _post(_adapter(route), {"X-Buildkite-Signature": header}, "bk")

    now = int(time.time())
    good = _mac(f"{now}.".encode() + BODY)
    assert await post(f"timestamp={now},signature={good}") == 202
    # While a secret rotates the sender lists one signature per secret.
    assert await post(f"timestamp={now},signature={'0' * 64},signature={good}") == 200  # same body: a duplicate
    refused = [
        f"timestamp={now - 1},signature={good}",  # not the signed timestamp
        f"timestamp={now - 900},signature={_mac(f'{now - 900}.'.encode() + BODY)}",  # replayed later
        f"timestamp={now},timestamp={now - 1},signature={good}",
        f"signature={good}", f"timestamp={now}", good, f"signature={_mac(BODY)}"]
    assert [await post(h) for h in refused] == [404] * len(refused)
    with pytest.raises(ValueError, match="signature_key"):
        _adapter({})._validate_route("r", {"secret": SECRET, **route, "signature_key": None})


@pytest.mark.asyncio
async def test_signature_payload_describes_what_the_provider_signs():
    """Rootly signs the timestamp and the body with nothing between them."""
    route = {"signature": "hmac-sha256", "signature_header": "X-Rootly-Signature",
             "signature_key": "v1", "signature_timestamp_key": "t"}
    now = int(time.time())
    joined = {"X-Rootly-Signature": f"t={now},v1={_mac(str(now).encode() + BODY)}"}
    dotted = {"X-Rootly-Signature": f"t={now},v1={_mac(f'{now}.'.encode() + BODY)}"}
    assert await _post(_adapter(route), joined, "rootly") == 404
    route["signature_payload"] = "{timestamp}{body}"
    assert await _post(_adapter(route), dotted, "rootly") == 404
    assert await _post(_adapter(route), joined, "rootly") == 202
    with pytest.raises(ValueError, match="signature_payload"):
        _adapter({})._validate_route("r", {"secret": SECRET, **route, "signature_payload": "{body}"})
