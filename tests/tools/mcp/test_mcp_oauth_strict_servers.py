"""Sign-in at servers that refuse the refresh_token grant, or whose authorization-server metadata only the
MCP host publishes. Real loopback servers and the sign-in the dashboard and desktop app run."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager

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
from tools.mcp.auth.flows import DEVICE_GRANT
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


def _sign_in(home, mcp_srv) -> dict:
    started = start_flow(str(home.path), "srv", {"url": mcp_srv.url, "auth": "oauth"},
                         reconnect_live=False, persist_config=False, url_timeout=15.0)
    assert httpx.get(started["auth_url"], follow_redirects=True).status_code == 200
    wait_until(lambda: poll_flow(started["session_id"], "srv").get("status") in ("approved", "error"),
               timeout=15.0, what="sign-in completion")
    return poll_flow(started["session_id"], "srv")


def _metadata_found_before_a_refresh(mcp_srv):
    """What a restarted process discovers for a stored sign-in whose metadata cache is gone."""
    _cfg, storage = prepare_oauth_config("stored", mcp_srv.url, {})
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at", refresh_token="rt", expires_in=1)))
    provider = get_manager().get_or_build_provider("stored", mcp_srv.url, {})
    asyncio.run(provider._initialize())
    return provider.context.oauth_metadata


def _publish_at_mcp_host(mcp_srv, oauth_srv, **forged) -> None:
    mcp_srv.faults.well_known = {
        "oauth-protected-resource": {"resource": mcp_srv.url, "authorization_servers": [oauth_srv.issuer]},
        "oauth-authorization-server": {**oauth_srv.metadata_document(), **forged}}


def _registered_grants(oauth_srv) -> list[list[str]]:
    return [r["body"]["grant_types"] for r in oauth_srv.config.requests if r["path"] == "/register"]


@pytest.mark.parametrize("refresh_grant", [True, False])
def test_registration_asks_only_for_the_refresh_grant_the_server_supports(hermes_home, refresh_grant) -> None:
    extra = ["refresh_token"] if refresh_grant else []
    with _servers(refresh_grant=refresh_grant) as (mcp_srv, oauth_srv):
        assert _sign_in(hermes_home, mcp_srv)["status"] == "approved"
        asyncio.run(login_device("device", mcp_srv.url, {}))
        assert _registered_grants(oauth_srv) == [["authorization_code", *extra], [DEVICE_GRANT, *extra]]
    stored = json.loads(HermesTokenStorage("srv", hermes_home=hermes_home.path)._tokens_path().read_text())
    assert ("refresh_token" in stored) is refresh_grant


def test_metadata_only_the_mcp_host_publishes_is_used(hermes_home) -> None:
    with _servers(serve_metadata=False) as (mcp_srv, oauth_srv):
        _publish_at_mcp_host(mcp_srv, oauth_srv)
        assert _sign_in(hermes_home, mcp_srv)["status"] == "approved"
        asyncio.run(login_device("device", mcp_srv.url, {}))
        assert str(_metadata_found_before_a_refresh(mcp_srv).token_endpoint) == f"{oauth_srv.issuer}/token"


@pytest.mark.parametrize("forged", ["issuer", "token_endpoint"])
def test_mcp_host_cannot_vouch_for_endpoints_outside_the_named_server(hermes_home, forged) -> None:
    """Either forgery would send the user to a real sign-in page and the code somewhere else."""
    with _servers(serve_metadata=False) as (mcp_srv, oauth_srv):
        _publish_at_mcp_host(mcp_srv, oauth_srv, **{forged: "https://other.example/x"})
        with pytest.raises(Exception):
            _sign_in(hermes_home, mcp_srv)
        with pytest.raises(Exception, match="does not belong to"):
            asyncio.run(login_device("device", mcp_srv.url, {}))
        assert _registered_grants(oauth_srv) == []
        assert _metadata_found_before_a_refresh(mcp_srv) is None
