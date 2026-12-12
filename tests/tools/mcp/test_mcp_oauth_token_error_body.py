"""A failed token exchange must name the provider's error, not a transport artifact.

The auth flow hands ``_handle_token_response`` a STREAMING response whose body is
still unread. Reading ``response.text`` on the non-2xx path raised ResponseNotRead,
which is a RuntimeError, not an HTTPError, so it replaced the provider's own error:
a stale client secret read as "ResponseNotRead" instead of ``invalid_grant``.
"""

import asyncio

import pytest


def _provider():
    from tools.mcp.auth.coordinator import HermesMCPOAuthProvider

    return HermesMCPOAuthProvider.__new__(HermesMCPOAuthProvider)


def test_failed_token_exchange_on_unread_streaming_response_names_provider_error():
    """The provider's RFC 6749 error pair surfaces; ResponseNotRead does not."""
    import httpx2
    from mcp.client.auth.oauth2 import OAuthTokenError

    provider = _provider()
    body = b'{"error": "invalid_grant", "error_description": "Bad Request"}'
    response = httpx2.Response(
        400,
        request=httpx2.Request("POST", "https://oauth2.googleapis.com/token"),
        stream=httpx2.ByteStream(body),
    )
    with pytest.raises(httpx2.ResponseNotRead):
        _ = response.text

    with pytest.raises(OAuthTokenError) as exc_info:
        asyncio.run(provider._handle_token_response(response))

    message = str(exc_info.value)
    assert "invalid_grant" in message
    assert "Bad Request" in message
    assert "ResponseNotRead" not in message


def test_failed_token_exchange_unreadable_body_degrades_to_status():
    """A body that cannot be read costs the excerpt, never the status line."""
    import httpx
    from mcp.client.auth.oauth2 import OAuthTokenError

    provider = _provider()

    class _DeadBody:
        status_code = 502

        async def aread(self):
            raise httpx.ReadError("connection reset")

    with pytest.raises(OAuthTokenError, match=r"^Token exchange failed \(502\)$"):
        asyncio.run(provider._handle_token_response(_DeadBody()))
