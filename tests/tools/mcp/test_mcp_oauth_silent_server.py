"""A sign-in server that accepts the connection and then says nothing does not hold an MCP server for good."""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest

from tests.tools.mcp.fixtures import RunningFakeOAuthServer, reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_refresh_outage import _SignedIn, _token
from tools.mcp.auth import RefreshFenceTimeout, coordinator, suppress_interactive_oauth
from tools.mcp.auth import refresh as refresh_exchange
from tools.mcp.auth.storage import acquire_refresh_fence, release_refresh_fence
from tools.mcp.connection import sdk_httpx
from tools.mcp.transport import _build_mcp_http_client


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


async def _refresh_ended(signed_in: _SignedIn) -> None:
    release_refresh_fence(await acquire_refresh_fence(signed_in.storage._tokens_path(), timeout=5))


def test_a_silent_token_endpoint_times_out_and_a_later_call_can_sign_in(hermes_home, monkeypatch) -> None:
    monkeypatch.setattr(coordinator, "_OAUTH_REQUEST_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(refresh_exchange, "LATE_ANSWER_SECONDS", 3.0)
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
                monkeypatch.setattr(provider, "_refresh_token", refresh)
                # The server may still answer with the only usable token: nobody may spend the old one meanwhile.
                with pytest.raises(RefreshFenceTimeout):
                    await client.get(signed_in.url)
                assert not any(r["path"] == "/token" for r in srv.config.requests)
                await _refresh_ended(signed_in)
                signed_in.skew = 60.0
                await client.get(signed_in.url)

        with suppress_interactive_oauth():
            asyncio.run(asyncio.wait_for(_calls(), 20))
        assert provider.context.is_token_valid() and provider.context.token_expiry_time > time.time()


@pytest.mark.parametrize("signed_in_again", [False, True])
def test_a_refresh_answered_after_the_caller_left_keeps_the_sign_in(hermes_home, monkeypatch, signed_in_again) -> None:
    """The server replaced the refresh token before it answered: its late answer is the only usable sign-in, unless
    the user signed in again meanwhile."""
    monkeypatch.setattr(coordinator, "_OAUTH_REQUEST_TIMEOUT_SECONDS", 0.5)
    httpx = sdk_httpx()
    with RunningFakeOAuthServer() as srv:
        answer = srv.config.refresh_gate = threading.Event()
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)

        async def _call() -> None:
            async with _build_mcp_http_client(
                httpx, signed_in.url, headers=None, timeout=httpx.Timeout(300),
                ssl_verify=True, client_cert=None, oauth_auth=signed_in.provider,
            ) as client:
                await client.get(signed_in.url)

        async def _calls() -> None:
            with pytest.raises(httpx.TimeoutException):
                await _call()  # its client is closed here, long before the answer
            if signed_in_again:
                await signed_in.storage.set_tokens(_token("A9", "R9"))
            srv.config.reject_refresh = True  # the old refresh token is spent
            answer.set()
            await _refresh_ended(signed_in)
            await _call()

        with suppress_interactive_oauth():
            asyncio.run(_calls())
        expected = ("A9", "R9") if signed_in_again else (srv.config.refreshed_token, f"{srv.config.refresh_token}-1")
        stored = asyncio.run(signed_in.storage.get_tokens())
        assert (stored.access_token, stored.refresh_token) == expected
        assert srv.config.requests[-1]["headers"].get("authorization") == f"Bearer {expected[0]}"
        assert [r["path"] for r in srv.config.requests].count("/token") == 1
