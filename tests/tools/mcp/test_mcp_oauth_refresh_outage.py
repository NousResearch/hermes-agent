"""A token endpoint outage (429/5xx) during a refresh is not a sign-out."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from tests.tools.mcp.fixtures import RunningFakeOAuthServer, reset_mcp_state
from tools.mcp.auth import HermesTokenStorage, OAuthNonInteractiveError, suppress_interactive_oauth
from tools.mcp.auth import coordinator
from tools.mcp.auth.flows import contextvar_set
from tools.mcp.call_failures import _KEEPALIVE_PROBE
from tools.mcp.connection import sdk_httpx
from tools.mcp.errors import _classify_mcp_failure

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _token(access: str, refresh: str, expires_in: int = 3600) -> OAuthToken:
    return OAuthToken(access_token=access, refresh_token=refresh, token_type="Bearer", expires_in=expires_in)


class _SignedIn:
    """A stored, expired sign-in against a loopback authorization server that is also the resource."""

    def __init__(self, home, srv, monkeypatch) -> None:
        self.srv, self.url = srv, f"{srv.issuer}/mcp"
        self.storage = HermesTokenStorage("srv", hermes_home=home.path)
        self.storage.bind_issuer(srv.issuer)
        asyncio.run(self.storage.set_client_info(OAuthClientInformationFull(
            client_id="fake-client-1", redirect_uris=["http://127.0.0.1:1/callback"], token_endpoint_auth_method="none")))
        asyncio.run(self.storage.set_tokens(_token("A1", "R1")))
        payload = json.loads(self.storage._tokens_path().read_text(encoding="utf-8"))
        self.storage._tokens_path().write_text(json.dumps({**payload, "expires_at": 1.0, "expires_in": 1}), encoding="utf-8")
        with suppress_interactive_oauth():
            self.provider = coordinator.get_manager().get_or_build_provider("srv", self.url, {})
        self.skew = 0.0
        monkeypatch.setattr(coordinator, "time", SimpleNamespace(time=time.time, monotonic=lambda: 100.0 + self.skew))

    def get(self) -> list[tuple[str, str | None]]:
        """One resource request; returns what reached the wire as (path, bearer)."""
        seen = len(self.srv.config.requests)

        async def _get() -> None:
            async with sdk_httpx().AsyncClient(auth=self.provider) as client:
                await client.get(self.url)

        self.error = None
        try:
            with suppress_interactive_oauth():
                asyncio.run(_get())
        except Exception as exc:
            self.error = exc
        return [(r["path"], r["headers"].get("authorization")) for r in self.srv.config.requests[seen:]
                if ".well-known" not in r["path"]]


@pytest.mark.parametrize(("status", "retry_after", "delay"), [(429, "900", 900), (503, None, 1), (500, "soon", 1), (429, "-1", 1),
                                                                  (503, "86400", 3600)])
def test_refresh_outage_keeps_the_sign_in_and_waits_for_retry_after(
        hermes_home, monkeypatch, status, retry_after, delay) -> None:
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        srv.config.refresh_failure = (status, retry_after)

        assert signed_in.get() == [("/token", None)]  # no anonymous resource request, no authorization
        assert _classify_mcp_failure(signed_in.error) == "transient", signed_in.error
        for kept in (asyncio.run(signed_in.storage.get_tokens()), signed_in.provider.context.current_tokens):
            assert (kept.access_token, kept.refresh_token) == ("A1", "R1")

        srv.config.refresh_failure = None
        signed_in.skew = delay - 1  # the clock is frozen, so this is still inside Retry-After: nothing is sent
        assert signed_in.get() == []
        assert _classify_mcp_failure(signed_in.error) == "transient", signed_in.error

        signed_in.skew = delay + 1
        assert signed_in.get() == [("/token", None), ("/mcp", f"Bearer {srv.config.refreshed_token}")]
        assert signed_in.error is None


@pytest.mark.parametrize("status", [200, 400, 403, 407])
def test_a_network_filter_page_answering_the_refresh_keeps_the_sign_in(hermes_home, monkeypatch, status) -> None:
    """The page never came from the authorization server, so the grant is still good."""
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        srv.config.refresh_failure = (status, None)
        srv.config.refresh_page = "<html><body>Blocked by policy</body></html>"
        assert signed_in.get() == [("/token", None)]  # no anonymous resource request, no authorization
        assert _classify_mcp_failure(signed_in.error) == "transient", signed_in.error
        assert "network filter" in str(signed_in.error)

        srv.config.refresh_failure = None
        signed_in.skew = 2
        assert signed_in.get() == [("/token", None), ("/mcp", f"Bearer {srv.config.refreshed_token}")]


def test_another_grant_does_not_wait_out_the_first_ones_retry_after(hermes_home, monkeypatch) -> None:
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        srv.config.refresh_failure = (503, "900")
        signed_in.get()
        srv.config.refresh_failure = None
        # Reached without the manager's own disk reload, which would hide a wrongly renewed expiry.
        context = signed_in.provider.context
        expiry = context.token_expiry_time
        asyncio.run(signed_in.storage.set_tokens(_token("A2", "R2", expires_in=-60)))
        assert asyncio.run(signed_in.provider._hermes_reload_tokens_after_refresh_failure()) is False
        assert (context.current_tokens.access_token, context.token_expiry_time) == ("A1", expiry)

        # A peer's expired grant is refreshed at once; its live one is used as it is.
        assert signed_in.get() == [("/token", None), ("/mcp", f"Bearer {srv.config.refreshed_token}")]
        assert [r["body"]["refresh_token"] for r in srv.config.requests if r["path"] == "/token"] == ["R1", "R2"]
        asyncio.run(signed_in.storage.set_tokens(_token("A3", "R3")))
        assert signed_in.get() == [("/mcp", "Bearer A3")]


def test_revoked_grant_still_asks_for_a_new_sign_in(hermes_home, monkeypatch) -> None:
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        srv.config.reject_refresh = True
        srv.config.require_bearer = True
        assert signed_in.get()[:2] == [("/token", None), ("/mcp", None)]
        assert isinstance(signed_in.error, OAuthNonInteractiveError), signed_in.error


def _keepalive(signed_in: _SignedIn, left: float) -> list[tuple[str, str | None]]:
    """One keepalive request with *left* seconds on the stored token, and the renewal beside it: what reached the wire."""
    path = signed_in.storage._tokens_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "expires_in": 3600, "expires_at": time.time() + left}), encoding="utf-8")
    seen = len(signed_in.srv.config.requests)

    async def _tick() -> None:
        with contextvar_set(_KEEPALIVE_PROBE, True):
            async with sdk_httpx().AsyncClient(auth=signed_in.provider) as client:
                await client.get(signed_in.url)  # raises if the renewal could fail it
        await signed_in.provider._hermes_early.task

    asyncio.run(_tick())
    return sorted((r["path"], r["headers"].get("authorization")) for r in signed_in.srv.config.requests[seen:]
                  if ".well-known" not in r["path"])


@pytest.mark.parametrize("failure", ["refused", "outage", "unreachable"])
def test_idle_keepalive_renews_before_expiry_and_a_failed_renewal_keeps_the_token(hermes_home, monkeypatch, failure) -> None:
    """Some issuers end the refresh token together with the access token, so the keepalive of an idle connection
    renews early. Until the token really expires, no failure of that renewal may cost the sign-in or open a new one."""
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        provider, path = signed_in.provider, signed_in.storage._tokens_path()
        opened: list[str] = []

        async def _open(url: str) -> None:
            opened.append(url)

        provider.context.redirect_handler = _open
        assert _keepalive(signed_in, left=2000) == [("/mcp", "Bearer A1")]  # not due yet
        metadata = provider.context.oauth_metadata
        if failure == "refused":
            srv.config.reject_refresh = True
        elif failure == "outage":
            srv.config.refresh_failure = (503, None)
        else:
            provider.context.oauth_metadata = metadata.model_copy(
                update={"token_endpoint": type(metadata.token_endpoint)("http://127.0.0.1:1/token")})
        tried = [] if failure == "unreachable" else [("/token", None)]
        assert _keepalive(signed_in, left=200) == [("/mcp", "Bearer A1"), *tried]
        assert _keepalive(signed_in, left=200) == signed_in.get() == [("/mcp", "Bearer A1")]  # not tried again at once
        assert json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "R1"

        srv.config.reject_refresh, srv.config.refresh_failure = False, None
        provider.context.oauth_metadata, provider._hermes_early.retry_at = metadata, 0.0
        assert _keepalive(signed_in, left=100) == [("/mcp", "Bearer A1"), ("/token", None)]
        assert signed_in.get() == [("/mcp", f"Bearer {srv.config.refreshed_token}")]  # the renewed token, from disk
        assert opened == []


def test_a_sign_in_made_during_the_early_renewal_is_not_overwritten(hermes_home, monkeypatch) -> None:
    with RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        path, prepare = signed_in.storage._tokens_path(), signed_in.provider._prepare_token_request

        def _login_meanwhile(request):
            data = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps({**data, "access_token": "A9", "refresh_token": "R9"}), encoding="utf-8")
            return prepare(request)

        monkeypatch.setattr(signed_in.provider, "_prepare_token_request", _login_meanwhile)
        assert ("/token", None) in _keepalive(signed_in, left=100)
        assert json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "R9"
