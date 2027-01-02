"""An ``INSECURE_NO_AUTH`` route trusts anything that reaches its loopback socket, and a web page open
in the operator's browser reaches it too: a cross-site form or ``no-cors`` fetch, or a page on a
hostname re-resolved to 127.0.0.1 (DNS rebinding). Those requests never start an agent run; local
tools (curl, scripts), pages opened at a loopback name and HMAC-authenticated routes are unchanged."""

from __future__ import annotations

import hashlib
import hmac
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from gateway.platforms.webhook import _INSECURE_NO_AUTH
from tests.gateway.test_webhook_adapter import _create_app, _make_adapter

_ROUTES = {
    "local": {"secret": _INSECURE_NO_AUTH, "prompt": "event: {action}"},
    "signed": {"secret": "s3cret", "prompt": "event: {action}"},
}


async def _post(path, body: bytes, headers: dict) -> tuple[int, AsyncMock]:
    adapter = _make_adapter(routes=_ROUTES, host="127.0.0.1")
    adapter.handle_message = AsyncMock()
    app = _create_app(adapter)
    app.router.add_post("/webhooks/{route_name}/batch", adapter._handle_batch_control)
    async with TestClient(TestServer(app)) as cli:
        resp = await cli.post(path, data=body, headers=headers)
        return resp.status, adapter.handle_message


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [
    # Cross-site <form method=POST> / fetch(..., {mode: "no-cors"}): no preflight, browsers send Origin.
    {"Origin": "https://other.example", "Content-Type": "application/x-www-form-urlencoded"},
    {"Origin": "null", "Content-Type": "text/plain"},
    # DNS rebinding: same-origin to the listener, and the browser still sends the page's Origin.
    {"Host": "rebound.example:8644", "Origin": "http://rebound.example:8644", "Content-Type": "text/plain"},
    # Names that only look like loopback, and values no browser writes.
    {"Origin": "http://127.0.0.1.other.example", "Content-Type": "text/plain"},
    {"Origin": "http://xlocalhost:3000", "Content-Type": "text/plain"},
    {"Origin": "http://localhost@other.example", "Content-Type": "text/plain"},
    {"Origin": "http://[::1", "Content-Type": "text/plain"},
    {"Origin": "", "Content-Type": "text/plain"},
    # Origin stripped on the way.
    {"Sec-Fetch-Site": "cross-site", "Content-Type": "text/plain"},
])
@pytest.mark.parametrize("path", ["/webhooks/local", "/webhooks/local/batch"])
async def test_web_page_request_to_no_auth_route_never_dispatches(path, headers):
    status, handle_message = await _post(path, json.dumps({"action": "opened"}).encode(), headers)
    assert status == 403
    handle_message.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "headers"), [
    # curl / local scripts: no Origin or fetch metadata.
    ("/webhooks/local", {"Content-Type": "application/json"}),
    ("/webhooks/local", {"Sec-Fetch-Site": "none", "Content-Type": "application/x-www-form-urlencoded"}),
    # A tunnel or container in front of the port names its own host.
    ("/webhooks/local", {"Host": "hooks.example.com", "Content-Type": "application/json"}),
    # A page served from this machine; the browser calls another local port same-site or cross-site.
    ("/webhooks/local", {"Origin": "http://localhost:3000", "Sec-Fetch-Site": "cross-site"}),
    ("/webhooks/local", {"Origin": "http://app.localhost:3000", "Sec-Fetch-Site": "cross-site"}),
    ("/webhooks/local", {"Origin": "http://[::1]:3000", "Sec-Fetch-Site": "cross-site"}),
    # HMAC routes are authenticated by the signature.
    ("/webhooks/signed", {"Host": "hooks.example.com", "Origin": "https://github.com",
                          "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}),
])
async def test_local_callers_and_signed_routes_still_dispatch(path, headers):
    body = json.dumps({"action": "opened"}).encode()
    if path.endswith("signed"):
        headers = {**headers, "X-Hub-Signature-256": "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()}
    status, _ = await _post(path, body, headers)
    assert status == 202
