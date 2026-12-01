"""An ``INSECURE_NO_AUTH`` route trusts anything that reaches its loopback socket, and a web page open
in the operator's browser reaches it too: a cross-site form or ``no-cors`` fetch, or a page on a
hostname re-resolved to 127.0.0.1 (DNS rebinding). Those requests never start an agent run; local
tools (curl, scripts) and HMAC-authenticated routes are unchanged."""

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
    async with TestClient(TestServer(_create_app(adapter))) as cli:
        resp = await cli.post(path, data=body, headers=headers)
        return resp.status, adapter.handle_message


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [
    # Cross-site <form method=POST> / fetch(..., {mode: "no-cors"}): no preflight, browsers send Origin.
    {"Origin": "https://attacker.example", "Content-Type": "application/x-www-form-urlencoded"},
    {"Origin": "null", "Content-Type": "text/plain"},
    {"Sec-Fetch-Site": "cross-site", "Content-Type": "text/plain"},
    # DNS rebinding: same-origin to the listener, but the Host names the attacker's domain.
    {"Host": "rebound.attacker.example:8644", "Content-Type": "text/plain"},
    {"Host": "127.0.0.1.nip.io:8644", "Content-Type": "text/plain"},
    {"Host": "127.0.0.1, rebound.attacker.example", "Content-Type": "text/plain"},
])
async def test_browser_reachable_request_to_no_auth_route_never_dispatches(headers):
    status, handle_message = await _post("/webhooks/local", json.dumps({"action": "pwn"}).encode(), headers)
    assert status == 403
    handle_message.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "headers"), [
    # curl / local scripts: no Origin or fetch metadata, loopback Host (any spelling).
    ("/webhooks/local", {"Content-Type": "application/json"}),
    ("/webhooks/local", {"Host": "localhost.:8644", "Content-Type": "application/x-www-form-urlencoded"}),
    ("/webhooks/local", {"Host": "[::1]:8644", "Sec-Fetch-Site": "none"}),
    # HMAC routes are authenticated by the signature: a tunnel's public Host or an Origin is fine.
    ("/webhooks/signed", {"Host": "hooks.example.com", "Origin": "https://github.com",
                          "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}),
])
async def test_local_callers_and_signed_routes_still_dispatch(path, headers):
    body = json.dumps({"action": "opened"}).encode()
    if path.endswith("signed"):
        headers = {**headers, "X-Hub-Signature-256": "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()}
    status, _ = await _post(path, body, headers)
    assert status == 202
