"""Offline issuer pinning through the real MCP SDK, with synthetic NetSuite-shaped metadata."""

import asyncio
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from mcp.client.auth.exceptions import OAuthFlowError
from mcp.shared.auth import AuthorizationCodeResult

from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, build_provider_kwargs, prepare_oauth_config

RESOURCE = "https://1234567.suitetalk.api.netsuite.com/services/mcp/v1/all"
ADVERTISED = "https://1234567.suitetalk.api.netsuite.com/"
PIN = "https://1234567.app.netsuite.com"


class FakeDiscovery:
    def __init__(self, issuer=PIN, advertised=ADVERTISED):
        self.issuer = issuer
        self.advertised = advertised
        self.requests = []

    def __call__(self, request):
        self.requests.append((request.method, str(request.url)))
        url = urlsplit(str(request.url))
        if str(request.url) == RESOURCE:
            if request.headers.get("authorization") == "Bearer synthetic-access":
                return httpx2.Response(200, json={"ok": True})
            return httpx2.Response(401)
        if url.path.startswith("/.well-known/oauth-protected-resource"):
            return httpx2.Response(200, json={"resource": RESOURCE, "authorization_servers": [self.advertised]})
        if "/.well-known/" in url.path:
            return httpx2.Response(200, json={"issuer": self.issuer,
                "authorization_endpoint": f"{PIN}/authorize", "token_endpoint": f"{PIN}/token",
                "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"]})
        if url.hostname == "1234567.app.netsuite.com" and url.path == "/token":
            return httpx2.Response(200, json={"access_token": "synthetic-access", "token_type": "Bearer"})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")


def sign_in(hermes_home, oauth, discovery, *, redirect_issuer=None, redirects=None):
    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"client_id": "synthetic-client", **oauth})
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
    seen = {}

    async def redirect(url):
        if redirects is not None:
            redirects.append(url)
        seen["state"] = parse_qs(urlsplit(url).query)["state"][0]

    async def callback():
        return AuthorizationCodeResult(code="synthetic-code", state=seen["state"], iss=redirect_issuer)

    kwargs.update(redirect_handler=redirect, callback_handler=callback)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     hermes_home=str(hermes_home.path), **kwargs)

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(discovery), auth=provider) as client:
            return await client.get(RESOURCE)

    return asyncio.run(run()), provider


@pytest.mark.parametrize("key", ["auth_server_url", "issuer"])
def test_configured_server_uses_self_consistent_metadata(hermes_home, key):
    discovery = FakeDiscovery()
    response, provider = sign_in(hermes_home, {key: PIN}, discovery)
    assert response.status_code == 200
    assert provider.context.auth_server_url == PIN
    assert all("suitetalk.api.netsuite.com/.well-known/oauth-authorization-server" not in url
               for _, url in discovery.requests)


def test_missing_pin_retains_mismatch(hermes_home):
    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        sign_in(hermes_home, {}, FakeDiscovery())


def test_pin_rejects_mismatched_metadata(hermes_home):
    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        sign_in(hermes_home, {"auth_server_url": PIN}, FakeDiscovery("https://different.example"))


def test_pin_rejects_redirect_issuer_that_names_only_authority_origin(hermes_home):
    pinned = "https://auth.monday.com/mcp"
    discovery = FakeDiscovery(pinned)
    with pytest.raises(OAuthFlowError, match="iss mismatch"):
        sign_in(hermes_home, {"auth_server_url": pinned}, discovery,
                redirect_issuer="https://auth.monday.com")
    assert not any(method == "POST" for method, _ in discovery.requests)


def test_unpinned_redirect_keeps_existing_origin_compatibility(hermes_home):
    issuer = "https://auth.monday.com/mcp"
    response, _ = sign_in(hermes_home, {}, FakeDiscovery(issuer, issuer),
                          redirect_issuer="https://auth.monday.com")
    assert response.status_code == 200


def test_pin_rejects_missing_advertised_redirect_issuer(hermes_home):
    pinned = "https://api.figma.com"
    discovery = FakeDiscovery(pinned)

    def issuer_required(request):
        response = discovery(request)
        if "/.well-known/" in str(request.url) and "issuer" in response.json():
            return httpx2.Response(200, json={**response.json(), "authorization_response_iss_parameter_supported": True})
        return response

    with pytest.raises(OAuthFlowError, match="missing iss parameter"):
        sign_in(hermes_home, {"auth_server_url": pinned}, issuer_required)


def test_pin_applies_when_protected_resource_metadata_is_absent(hermes_home):
    discovery = FakeDiscovery()

    def no_prm(request):
        if urlsplit(str(request.url)).path.startswith("/.well-known/oauth-protected-resource"):
            return httpx2.Response(404)
        return discovery(request)

    response, provider = sign_in(hermes_home, {"auth_server_url": PIN}, no_prm)
    assert response.status_code == 200
    assert provider.context.auth_server_url == PIN


def test_path_pin_rejects_origin_only_metadata(hermes_home):
    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        sign_in(hermes_home, {"auth_server_url": f"{PIN}/tenant"}, FakeDiscovery(PIN))


@pytest.mark.parametrize("value", ["", "http://example.com", "https://user@example.com",
                                   "https://example.com?x=1", "https://example.com#fragment",
                                   "https://example.com?", "https://example.com#"])
def test_pin_rejects_insecure_urls(hermes_home, value):
    with pytest.raises(ValueError, match="HTTPS URL"):
        sign_in(hermes_home, {"auth_server_url": value}, FakeDiscovery())


def test_conflicting_pin_aliases_are_rejected(hermes_home):
    with pytest.raises(ValueError, match="auth_server_url.*issuer"):
        prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN, "issuer": "https://different.example"})


def test_device_discovery_selects_pinned_server(hermes_home, monkeypatch):
    from tools.mcp.auth.flows import _discover
    from tools.mcp.connection import sdk_httpx

    discovery = FakeDiscovery()
    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE, **kwargs)
    real = discovery.__call__

    def device_route(request):
        response = real(request)
        if "/.well-known/oauth-authorization-server" in str(request.url):
            data = response.json()
            data["device_authorization_endpoint"] = f"{PIN}/device"
            return httpx2.Response(200, json=data)
        return response

    async def run():
        async with sdk_httpx().AsyncClient(transport=httpx2.MockTransport(device_route)) as client:
            await _discover(client, provider)

    asyncio.run(run())
    assert provider.context.auth_server_url == PIN


def test_device_path_pin_rejects_origin_only_metadata(hermes_home):
    from tools.mcp.auth.flows import _discover

    discovery = FakeDiscovery()
    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": f"{PIN}/tenant"})
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))

    def device_route(request):
        response = discovery(request)
        if "/.well-known/oauth-authorization-server" in str(request.url):
            data = response.json()
            data["device_authorization_endpoint"] = f"{PIN}/device"
            return httpx2.Response(200, json=data)
        return response

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(device_route)) as client:
            await _discover(client, provider)

    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        asyncio.run(run())


def test_prefetch_discovers_pinned_server(hermes_home, monkeypatch):
    discovery = FakeDiscovery()
    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE, **kwargs)
    shim = SimpleNamespace(AsyncClient=lambda **kw: httpx2.AsyncClient(transport=httpx2.MockTransport(discovery), **kw),
                           HTTPError=httpx2.HTTPError)
    monkeypatch.setattr("tools.mcp.connection.sdk_httpx", lambda: shim)
    asyncio.run(provider._prefetch_oauth_metadata())
    assert provider.context.auth_server_url == PIN
    assert str(provider.context.oauth_metadata.issuer) == PIN


def test_prefetch_path_pin_rejects_origin_only_metadata(hermes_home, monkeypatch):
    discovery = FakeDiscovery()
    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": f"{PIN}/tenant"})
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))
    shim = SimpleNamespace(AsyncClient=lambda **kw: httpx2.AsyncClient(transport=httpx2.MockTransport(discovery), **kw),
                           HTTPError=httpx2.HTTPError)
    monkeypatch.setattr("tools.mcp.connection.sdk_httpx", lambda: shim)
    asyncio.run(provider._prefetch_oauth_metadata())
    assert provider.context.oauth_metadata is None


def test_cached_metadata_from_previous_authority_is_not_used_for_pin(hermes_home):
    from mcp.shared.auth import OAuthMetadata

    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    old = OAuthMetadata.model_validate({"issuer": "https://old.example",
        "authorization_endpoint": "https://old.example/authorize",
        "token_endpoint": "https://old.example/token", "response_types_supported": ["code"]})
    storage.save_oauth_metadata(old, server="https://old.example", known=True)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))
    asyncio.run(provider._initialize())
    assert provider.context.oauth_metadata is None


def test_pin_discards_previous_authority_refresh_token(hermes_home, monkeypatch):
    from mcp.shared.auth import OAuthMetadata, OAuthToken

    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    old = OAuthMetadata.model_validate({"issuer": "https://old.example",
        "authorization_endpoint": "https://old.example/authorize",
        "token_endpoint": "https://old.example/token", "response_types_supported": ["code"]})
    storage.save_oauth_metadata(old, server="https://old.example", known=True)
    storage.bind_issuer("https://old.example")
    asyncio.run(storage.set_tokens(OAuthToken(access_token="old-access", token_type="Bearer",
                                              expires_in=0, refresh_token="old-refresh")))
    discovery = FakeDiscovery()
    shim = SimpleNamespace(AsyncClient=lambda **kw: httpx2.AsyncClient(transport=httpx2.MockTransport(discovery), **kw),
                           HTTPError=httpx2.HTTPError)
    monkeypatch.setattr("tools.mcp.connection.sdk_httpx", lambda: shim)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))
    asyncio.run(provider._initialize())
    assert str(provider.context.oauth_metadata.issuer) == PIN
    assert provider.context.current_tokens.refresh_token is None
    stored = asyncio.run(storage.get_tokens())
    assert stored is not None and stored.refresh_token is None


def test_pin_does_not_send_old_configured_client_to_new_authority(hermes_home, monkeypatch):
    from tests.tools.mcp.test_mcp_oauth_configured_client import _MovingAuthServer

    server = _MovingAuthServer(hermes_home, monkeypatch)
    server.refresh_tokens = True
    server.connect()
    server.expire_tokens()
    server.current = "https://as2.example.com"
    server.connect(server.provider(auth_server_url=server.current))

    assert server.secret_posts_outside("https://as1.example.com") == []
    assert server.token_posts[-1] == ("https://as2.example.com", "dcr-as2.example.com", False)
    assert server.grants[-1] == "authorization_code"


def test_pin_does_not_refresh_when_pinned_metadata_is_unavailable(hermes_home, monkeypatch):
    from mcp.shared.auth import OAuthMetadata, OAuthToken

    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    old = OAuthMetadata.model_validate({"issuer": "https://old.example",
        "authorization_endpoint": "https://old.example/authorize",
        "token_endpoint": "https://old.example/token", "response_types_supported": ["code"]})
    storage.save_oauth_metadata(old, server="https://old.example", known=True)
    storage.bind_issuer("https://old.example")
    asyncio.run(storage.set_tokens(OAuthToken(access_token="old-access", token_type="Bearer",
                                              expires_in=0, refresh_token="old-refresh")))
    shim = SimpleNamespace(AsyncClient=lambda **kw: httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda request: httpx2.Response(404)), **kw), HTTPError=httpx2.HTTPError)
    monkeypatch.setattr("tools.mcp.connection.sdk_httpx", lambda: shim)
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))
    asyncio.run(provider._initialize())
    assert provider.context.oauth_metadata is None
    assert provider.context.current_tokens.refresh_token is None


def test_pin_rejects_signin_when_pinned_metadata_is_unavailable(hermes_home):
    hits = []
    redirects = []

    def unavailable(request):
        hits.append((request.method, str(request.url)))
        return httpx2.Response(401 if str(request.url) == RESOURCE else 404)

    with pytest.raises(OAuthFlowError, match="metadata") as raised:
        sign_in(hermes_home, {"auth_server_url": PIN}, unavailable, redirects=redirects)
    assert PIN in str(raised.value) and "oauth.auth_server_url" in str(raised.value)
    assert redirects == []
    assert not any(method == "POST" for method, _ in hits)


def test_pin_rejects_dynamic_registration_when_metadata_is_unavailable(hermes_home):
    hits = []

    def unavailable(request):
        hits.append((request.method, str(request.url)))
        return httpx2.Response(401 if str(request.url) == RESOURCE else 404)

    cfg, storage = prepare_oauth_config("synthetic", RESOURCE, {"auth_server_url": PIN})
    provider = HermesMCPOAuthProvider(server_name="synthetic", server_url=RESOURCE,
                                     **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False))

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(unavailable), auth=provider) as client:
            await client.get(RESOURCE)

    with pytest.raises(OAuthFlowError, match="metadata") as raised:
        asyncio.run(run())
    assert PIN in str(raised.value) and "oauth.auth_server_url" in str(raised.value)
    assert not any(method == "POST" for method, _ in hits)


@pytest.mark.parametrize("has_prm", [True, False])
def test_configured_pin_signin_and_refresh_after_restart_without_discovery(hermes_home, has_prm):
    import json
    from hermes_cli.config import load_config
    from tools.mcp.auth.coordinator import MCPOAuthManager
    from tools.mcp.auth.flows import force_interactive_oauth

    config = {"mcp_servers": {"Netsuite": {"url": RESOURCE, "auth": "oauth", "oauth": {
        "client_id": "synthetic-client", "scope": "mcp",
        "redirect_uri": "https://dashboard.example/api/mcp/oauth/callback/Netsuite", "auth_server_url": PIN}}}}
    (hermes_home.path / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    entry = load_config()["mcp_servers"]["Netsuite"]
    discovery = FakeDiscovery()
    hits = []
    grants = []

    def transport(request):
        url = str(request.url)
        hits.append((request.method, url))
        if not has_prm and urlsplit(url).path.startswith("/.well-known/oauth-protected-resource"):
            return httpx2.Response(404)
        if url == f"{PIN}/token":
            grant = parse_qs(request.content.decode())["grant_type"][0]
            assert grant in {"authorization_code", "refresh_token"}
            grants.append(grant)
            return httpx2.Response(200, json={"access_token": "synthetic-access", "token_type": "Bearer",
                                             "expires_in": 3600, "refresh_token": "synthetic-refresh"})
        return discovery(request)

    def provider():
        return MCPOAuthManager().get_or_build_provider("Netsuite", entry["url"], entry["oauth"])

    async def exercise():
        with force_interactive_oauth():
            first = provider()
        seen = {}

        async def redirect(url):
            query = parse_qs(urlsplit(url).query)
            seen["state"] = query["state"][0]
            assert query["scope"] == ["mcp"]
            assert query["redirect_uri"] == ["https://dashboard.example/api/mcp/oauth/callback/Netsuite"]

        async def callback():
            return AuthorizationCodeResult(code="synthetic-code", state=seen["state"])

        first.context.redirect_handler = redirect
        first.context.callback_handler = callback
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(transport), auth=first) as client:
            assert (await client.get(RESOURCE)).status_code == 200
        storage = first.context.storage
        saved = json.loads(storage._tokens_path().read_text(encoding="utf-8-sig"))
        saved["expires_at"] = 0
        storage._tokens_path().write_text(json.dumps(saved), encoding="utf-8")
        hits.clear()
        second = provider()
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(transport), auth=second) as client:
            assert (await client.get(RESOURCE)).status_code == 200
        assert str(second.context.oauth_metadata.issuer) == PIN
        assert ("POST", f"{PIN}/token") in hits
        assert grants == ["authorization_code", "refresh_token"]
        assert not any("/.well-known/" in url for _, url in hits)

    asyncio.run(exercise())
