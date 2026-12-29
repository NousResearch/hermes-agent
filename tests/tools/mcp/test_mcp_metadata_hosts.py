"""No MCP client request reaches a cloud metadata service, whoever named the address.

``localhost`` stands in for the metadata host by name; the resolved-address rows block ``127.0.0.1`` itself."""

from __future__ import annotations

import asyncio
import ipaddress

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, reset_mcp_state
from tools.mcp.auth import HermesTokenStorage, login_device
from tools.mcp.manager import register_mcp_servers
from utils import url_safety

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp(hermes_home):
    with reset_mcp_state():
        yield


def _store_sign_in(home, url: str) -> None:
    storage = HermesTokenStorage("srv", hermes_home=home.path)
    storage.bind_issuer(url.removesuffix("/mcp"))
    asyncio.run(storage.set_client_info(OAuthClientInformationFull(
        client_id="fake-client-1", redirect_uris=["http://127.0.0.1:1/callback"], token_endpoint_auth_method="none")))
    asyncio.run(storage.set_tokens(OAuthToken(access_token="A1", refresh_token="R1", token_type="Bearer", expires_in=3600)))


def _connect(home, url: str) -> None:
    _store_sign_in(home, url)
    register_mcp_servers({"srv": {"url": url, "auth": "oauth", "oauth": {"cimd": False}, "connect_timeout": 5}})


def _device_login(home, url: str) -> None:
    try:
        asyncio.run(login_device("srv", url, {}))
    except (RuntimeError, OAuthFlowError):  # the refused discovery leaves nothing to sign in with
        pass


def _hosts_asked(oauth: RunningFakeOAuthServer) -> set[str]:
    return {r["headers"]["host"].partition(":")[0] for r in oauth.config.requests}


@pytest.mark.parametrize("legacy_sse", [False, True], ids=["streamable-http", "sse"])
@pytest.mark.parametrize("blocked", ["name", "resolved-address", "nothing"])
def test_configured_url_is_not_contacted_when_it_is_a_metadata_service(monkeypatch, legacy_sse, blocked) -> None:
    with RunningFakeHttpMcpServer(legacy_sse=legacy_sse) as srv:
        url = srv.url
        if blocked != "nothing":
            url = url.replace("127.0.0.1", "localhost")
        if blocked == "name":
            monkeypatch.setattr(url_safety, "_BLOCKED_HOSTNAMES", frozenset({"localhost"}))
        elif blocked == "resolved-address":
            monkeypatch.setattr(url_safety, "_ALWAYS_BLOCKED_IPS", frozenset({ipaddress.ip_address("127.0.0.1")}))
        tools = register_mcp_servers({"srv": {"url": url, "connect_timeout": 5, **({"transport": "sse"} if legacy_sse else {})}})
        assert bool(tools) is (blocked == "nothing")
        assert bool(srv.faults.requests_seen) is (blocked == "nothing")


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("sign_in", [_connect, _device_login], ids=["connect", "device-login"])
def test_metadata_url_named_in_a_401_is_not_fetched_from_a_metadata_service(
        hermes_home, monkeypatch, sign_in, blocked) -> None:
    if blocked:
        monkeypatch.setattr(url_safety, "_BLOCKED_HOSTNAMES", frozenset({"localhost"}))
    with RunningFakeHttpMcpServer() as srv, RunningFakeOAuthServer() as oauth:
        oauth.issuer = oauth.issuer.replace("127.0.0.1", "localhost")
        oauth.config.resource_url = srv.url
        srv.faults.require_bearer = "never"
        srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        sign_in(hermes_home, srv.url)
        assert _hosts_asked(oauth) == (set() if blocked else {"localhost"})


@pytest.mark.parametrize("blocked", [False, True])
def test_stored_sign_in_does_not_look_up_its_server_at_a_metadata_service(hermes_home, monkeypatch, blocked) -> None:
    """With tokens but no saved metadata, the lookup before the first request follows the server's document."""
    if blocked:
        monkeypatch.setattr(url_safety, "_BLOCKED_HOSTNAMES", frozenset({"localhost"}))
    with RunningFakeOAuthServer() as oauth:
        url = f"{oauth.issuer}/mcp"
        oauth.issuer = oauth.issuer.replace("127.0.0.1", "localhost")  # what the server's document names
        _connect(hermes_home, url)
        assert _hosts_asked(oauth) == ({"127.0.0.1"} if blocked else {"127.0.0.1", "localhost"})
