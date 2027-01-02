"""A sign-in server that accepts the connection and then says nothing does not hold an MCP server for good."""

from __future__ import annotations

import asyncio
import socket
import time

import pytest

from tests.tools.mcp.fixtures import RunningFakeOAuthServer, reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_refresh_outage import _SignedIn
from tools.mcp.auth import coordinator, suppress_interactive_oauth
from tools.mcp.connection import sdk_httpx
from tools.mcp.transport import _build_mcp_http_client


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_a_silent_token_endpoint_times_out_and_the_next_call_can_sign_in(hermes_home, monkeypatch) -> None:
    monkeypatch.setattr(coordinator, "_OAUTH_REQUEST_TIMEOUT_SECONDS", 2.0, raising=False)
    httpx = sdk_httpx()
    with RunningFakeOAuthServer() as srv, socket.create_server(("127.0.0.1", 0)) as silent:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        provider = signed_in.provider
        refresh = provider._refresh_token

        async def _to_the_silent_server():
            request = await refresh()
            request.url = httpx.URL(f"http://127.0.0.1:{silent.getsockname()[1]}/token")
            return request

        monkeypatch.setattr(provider, "_refresh_token", _to_the_silent_server)

        async def _calls():
            async with _build_mcp_http_client(
                httpx, signed_in.url, headers=None, timeout=httpx.Timeout(300),
                ssl_verify=True, client_cert=None, oauth_auth=provider,
            ) as client:
                with pytest.raises(httpx.TimeoutException):
                    await client.get(signed_in.url)
                assert provider._hermes_fence is None  # free now, for this process and the others, not at the next gc
                monkeypatch.setattr(provider, "_refresh_token", refresh)
                signed_in.skew = 60.0
                await client.get(signed_in.url)

        with suppress_interactive_oauth():
            asyncio.run(asyncio.wait_for(_calls(), 20))
        assert provider.context.is_token_valid() and provider.context.token_expiry_time > time.time()
