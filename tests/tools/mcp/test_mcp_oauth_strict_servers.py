"""Sign-in at servers that refuse the refresh_token grant, the 127.0.0.1 callback or the client secret in the
request body, or whose authorization-server metadata only the MCP host publishes. Real loopback servers and the sign-in the dashboard and desktop app run."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx
import pytest

from tests.tools.mcp.fixtures import (
    OAuthServerConfig,
    RunningFakeHttpMcpServer,
    RunningFakeOAuthServer,
    reset_mcp_state,
)
from tests.waiting import wait_until
from tools.mcp.auth import HermesTokenStorage, login_device
from tools.mcp.auth.coordinator import get_manager, prepare_oauth_config
from tools.mcp.auth.flows import CODE_EXCHANGE, DEVICE_GRANT
from tools.mcp.connection import MCPServerTask, _RetryBudget, sdk_httpx
from tui_gateway.mcp_oauth_sessions import poll_flow, start_flow

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


@contextmanager
def _servers(**config):
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(OAuthServerConfig(**config)) as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        yield mcp_srv, oauth_srv


def _sign_in(home, mcp_srv, oauth=None) -> dict:
    started = start_flow(str(home.path), "srv", {"url": mcp_srv.url, "auth": "oauth", "oauth": oauth or {}},
                         reconnect_live=False, persist_config=False, url_timeout=15.0)
    assert httpx.get(started["auth_url"], follow_redirects=True).status_code == 200
    wait_until(lambda: poll_flow(started["session_id"], "srv").get("status") in ("approved", "error"),
               timeout=15.0, what="sign-in completion")
    return poll_flow(started["session_id"], "srv")


def _metadata_found_before_a_refresh(mcp_srv, issuer: str | None):
    """What a restarted process discovers for a stored sign-in whose metadata cache is gone. *issuer* is what
    the sign-in recorded; one made at endpoints the SDK guessed on the MCP host recorded none."""
    _cfg, storage = prepare_oauth_config("stored", mcp_srv.url, {})
    storage.remove()
    storage.bind_issuer(issuer)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at", refresh_token="rt", expires_in=1)))
    get_manager().evict("stored")
    provider = get_manager().get_or_build_provider("stored", mcp_srv.url, {})
    asyncio.run(provider._initialize())
    return provider.context.oauth_metadata


def _publish_at_mcp_host(mcp_srv, oauth_srv, **forged) -> None:
    """Move the sign-in server's metadata document to the MCP host."""
    where = "oauth-authorization-server"
    oauth_srv.config.serve_metadata = True
    document = httpx.get(f"{oauth_srv.issuer}/.well-known/{where}").json()
    oauth_srv.config.serve_metadata = False
    mcp_srv.faults.well_known = {
        "oauth-protected-resource": {"resource": mcp_srv.url, "authorization_servers": [oauth_srv.issuer]},
        where: {**document, **forged}}


def _registered_grants(oauth_srv) -> list[list[str]]:
    return [r["body"]["grant_types"] for r in oauth_srv.config.requests if r["path"] == "/register"]


@pytest.mark.parametrize("refused, moved", [(False, False), (True, False), (True, True)])
def test_registration_drops_the_refresh_grant_only_when_the_server_refuses_it(hermes_home, refused, moved) -> None:
    with _servers(refuses_refresh_grant=refused, refuses_loopback_ip=moved) as (mcp_srv, oauth_srv):
        assert _sign_in(hermes_home, mcp_srv)["status"] == "approved"
        asyncio.run(login_device("device", mcp_srv.url, {}))
        retried = ([["authorization_code"]], [[DEVICE_GRANT]]) if refused else ([], [])
        tries = 1 + moved  # the 127.0.0.1 callback is refused first
        assert _registered_grants(oauth_srv) == [*[["authorization_code", "refresh_token"]] * tries, *retried[0],
                                                 *[[DEVICE_GRANT, "refresh_token"]] * tries, *retried[1]]
    stored = json.loads(HermesTokenStorage("srv", hermes_home=hermes_home.path)._tokens_path().read_text())
    assert ("refresh_token" in stored) is not refused


def test_metadata_only_the_mcp_host_publishes_is_used(hermes_home) -> None:
    with _servers() as (mcp_srv, oauth_srv):
        _publish_at_mcp_host(mcp_srv, oauth_srv)
        assert _sign_in(hermes_home, mcp_srv)["status"] == "approved"
        asyncio.run(login_device("device", mcp_srv.url, {}))
        for name in ("srv", "device"):  # a restart uses the saved copy as it is
            assert HermesTokenStorage(name, hermes_home=hermes_home.path, server_url=mcp_srv.url).load_oauth_metadata()
        found = _metadata_found_before_a_refresh(mcp_srv, oauth_srv.issuer)
        assert str(found.token_endpoint) == f"{oauth_srv.issuer}/token"
        # A sign-in from before keeps refreshing where it was made.
        assert _metadata_found_before_a_refresh(mcp_srv, None) is None


@pytest.mark.parametrize("forged", ["issuer", "token_endpoint"])
def test_mcp_host_cannot_vouch_for_endpoints_outside_the_named_server(hermes_home, forged) -> None:
    """Either forgery would send the user to a real sign-in page and the code somewhere else."""
    with _servers() as (mcp_srv, oauth_srv):
        _publish_at_mcp_host(mcp_srv, oauth_srv, **{forged: "https://other.example/x"})
        with pytest.raises(Exception):
            _sign_in(hermes_home, mcp_srv)
        with pytest.raises(Exception, match="No OAuth authorization server metadata found"):
            asyncio.run(login_device("device", mcp_srv.url, {}))
        assert _registered_grants(oauth_srv) == []
        assert _metadata_found_before_a_refresh(mcp_srv, oauth_srv.issuer) is None


def test_an_unreachable_sign_in_server_is_not_replaced_by_the_mcp_hosts_copy(hermes_home) -> None:
    with _servers() as (mcp_srv, oauth_srv):
        _publish_at_mcp_host(mcp_srv, oauth_srv)
        issuer = oauth_srv.issuer
    with RunningFakeHttpMcpServer() as mcp_srv2:  # the named server is down now, the MCP host is up
        mcp_srv2.faults.well_known = {**mcp_srv.faults.well_known, "oauth-protected-resource": {
            "resource": mcp_srv2.url, "authorization_servers": [issuer]}}
        assert _metadata_found_before_a_refresh(mcp_srv2, issuer) is None


@pytest.mark.parametrize("server, oauth, callbacks", [
    ({"secret_methods": ["client_secret_basic"]}, {"client_id": "own", "client_secret": "s3"}, []),
    ({"secret_methods": ["client_secret_post", "client_secret_basic"]}, {"client_id": "own", "client_secret": "s3"}, []),
    ({"refuses_loopback_ip": True}, {}, ["127.0.0.1", "localhost"]),
    ({}, {}, ["127.0.0.1"]),
])
def test_sign_in_and_its_renewal_follow_what_the_server_accepts(hermes_home, server, oauth, callbacks) -> None:
    with _servers(**server) as (mcp_srv, oauth_srv):
        assert _sign_in(hermes_home, mcp_srv, oauth)["status"] == "approved"
        sent = {path: [r["body"] for r in oauth_srv.config.requests if r["path"] == path]
                for path in ("/register", "/authorize", "/token")}
        assert [urlsplit(body["redirect_uris"][0]).hostname for body in sent["/register"]] == callbacks
        used = sent["/authorize"][0]["redirect_uri"]
        assert sent["/token"][0]["redirect_uri"] == used
        assert urlsplit(used).hostname == (callbacks or ["127.0.0.1"])[-1]

        async def renew():  # as a restarted process does: from the files and the config alone
            get_manager().evict("srv")
            provider = get_manager().get_or_build_provider("srv", mcp_srv.url, oauth)
            await provider._initialize()
            async with httpx.AsyncClient() as client:
                request = await provider._refresh_token()
                await provider._hermes_release_refresh_fence()
                return await client.post(str(request.url), content=request.content, headers=dict(request.headers))
        assert asyncio.run(renew()).status_code == 200


@pytest.mark.parametrize("server, reason", [
    ({"drops_code_exchange": True}, "You approved the sign-in, but the sign-in server"),
    ({"secret_methods": ["client_secret_basic"]}, "invalid_client"),  # refuses the client it registered
])
def test_a_failed_code_exchange_ends_the_sign_in_with_its_own_error(hermes_home, server, reason) -> None:
    """The code is used up: a second sign-in page only led to "callback port is already in use"."""
    with _servers(**server) as (mcp_srv, oauth_srv):
        ended = _sign_in(hermes_home, mcp_srv)
        assert ended["status"] == "error"
        assert reason in ended["error_message"]
        assert [r["path"] for r in oauth_srv.config.requests].count("/token") == 1

    async def connected_before() -> MCPServerTask:
        task, client = MCPServerTask("srv"), sdk_httpx()
        task._ever_connected = True
        request = client.Request("POST", "http://idp.example/token", extensions={CODE_EXCHANGE: True})
        lost = client.ReadTimeout("", request=request)
        assert await asyncio.wait_for(task._on_transport_error(lost, _RetryBudget(backoff=0.05)), 10.0)
        return task
    task = asyncio.run(connected_before())  # reconnects; parking would take its tools away
    assert task._reconnect_retries == 1 and task._oauth_suppressed_for_revival
