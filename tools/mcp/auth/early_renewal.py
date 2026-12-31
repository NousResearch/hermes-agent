"""Renew the sign-in of an idle MCP connection before its access token expires.

Some issuers end the refresh token together with the access token: renewing at expiry is then too late, and the
server asked for a new sign-in after an idle hour.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from typing import Any

from tools.mcp.auth.storage import RefreshFenceTimeout, acquire_refresh_fence, release_refresh_fence
from tools.mcp.call_failures import _KEEPALIVE_PROBE

logger = logging.getLogger("tools.mcp.auth.coordinator")

# How long before expiry (half the token's lifetime when that is shorter), and the pause after an attempt.
_LEAD_SECONDS = 300.0
_RETRY_SECONDS = 60.0


class EarlyRenewal:
    """The renewal beside an idle connection's keepalive. It acts like another Hermes process: the refresh fence,
    then only the token file, which the next request reloads. It sends one token request and nothing else, so it
    never opens a sign-in; no request waits for it, and no failure costs the token in use: at expiry the normal
    refresh still runs."""

    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.retry_at = 0.0

    def on_request(self, provider: Any) -> None:
        """Called with the sign-in settled, as *provider* sends a resource request."""
        if _KEEPALIVE_PROBE.get() and (self.task is None or self.task.done()):
            self.task = asyncio.create_task(self._renew(provider))

    async def _renew(self, provider: Any) -> None:
        from pydantic import ValidationError  # health: allow PLC0415 -- loads with the mcp SDK
        from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from mcp.client.auth.oauth2 import OAuthClientProvider  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from mcp.shared.auth import OAuthToken  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from tools.mcp.auth.coordinator import _MAX_REFRESH_WAIT_SECONDS, _metadata_issuer  # health: allow PLC0415 -- coordinator imports this module
        from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- avoid coordinator<->client cycle

        context, held, httpx = provider.context, provider._hermes_storage(), sdk_httpx()
        if held is None or httpx is None or time.time() < self.retry_at:
            return
        storage = copy.copy(held)  # what the live one last loaded speaks for the grant in use

        def usable(stored: Any) -> bool:
            """Whether *stored* is the grant in use, and its server is known."""
            tokens = context.current_tokens
            return bool(stored and tokens and stored.access_token == tokens.access_token
                        and stored.refresh_token == tokens.refresh_token
                        and context.can_refresh_token() and not provider._hermes_metadata_owed())

        prior = await storage.get_tokens()
        left, issued = getattr(prior, "expires_in", None), storage.issued_lifetime
        if not usable(prior) or not left or left > (min(_LEAD_SECONDS, issued / 2) if issued else _LEAD_SECONDS):
            return
        waiting, until = provider._hermes_refresh_wait
        if waiting == prior.refresh_token and time.monotonic() < until:  # the endpoint's Retry-After
            return
        self.retry_at = time.time() + min(_RETRY_SECONDS, left / 2)
        fence = None
        try:
            fence = await acquire_refresh_fence(storage._tokens_path(), timeout=1.0)
            stored = await storage.get_tokens()
            if stored is None or stored.access_token != prior.access_token or not usable(stored):
                return  # renewed or signed out meanwhile
            provider._coerce_client_secret_post()
            request = provider._prepare_token_request(await OAuthClientProvider._refresh_token(provider))
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.send(request)
            if response.status_code == 429:
                from agent.retry_utils import parse_retry_after_seconds  # health: allow PLC0415 -- only on a failed refresh
                self.retry_at += min(parse_retry_after_seconds(response.headers) or 0, _MAX_REFRESH_WAIT_SECONDS)
            response.raise_for_status()
            renewed = OAuthToken.model_validate_json(response.content)
            # A refresh response may omit what did not change (RFC 6749 §6).
            renewed.refresh_token = renewed.refresh_token or prior.refresh_token
            renewed.scope = renewed.scope or prior.scope
            storage.bind_issuer(_metadata_issuer(context) or storage.loaded_issuer)
            with storage.holding(prior) as unchanged:  # a new sign-in or a logout meanwhile wins
                if unchanged:
                    await storage.set_tokens(renewed)
                    asked_with, not_granted = provider._hermes_not_granted
                    if asked_with == prior.access_token:
                        provider._hermes_not_granted = (renewed.access_token, not_granted)
        except (httpx.HTTPError, OAuthFlowError, ValidationError, OSError, RefreshFenceTimeout) as exc:
            logger.info("MCP OAuth '%s': early token renewal did not succeed (%s); keeping the current token",
                        provider._hermes_server_name, type(exc).__name__)
        finally:
            if fence is not None:
                release_refresh_fence(fence)
