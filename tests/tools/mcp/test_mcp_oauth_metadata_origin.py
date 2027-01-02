"""Saved and live authorization-server metadata is used only from the server the MCP server names. Every test
drives the real provider and SDK flow (or the real ``login_device``) against ``_MovingAuthServer``."""

from __future__ import annotations

import asyncio
import json
import time
from urllib.parse import urlsplit

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer, RunningFakeOAuthServer, call_mcp_tool, reset_mcp_state)
from tests.tools.mcp.test_mcp_oauth_configured_client import _MovingAuthServer
from tests.waiting import wait_until
from tools.mcp.auth import HermesTokenStorage, suppress_interactive_oauth
from tools.mcp.manager import register_mcp_servers

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


_ENTRA_COMMON = "https://login.microsoftonline.com/common/v2.0"
_ENTRA_TEMPLATE = "https://login.microsoftonline.com/{tenantid}/v2.0"


class _MetadataElsewhereServer(_MovingAuthServer):
    """``_MovingAuthServer`` that can point its challenge at a metadata document of another origin, and whose
    authorization server can redirect to its metadata over https or serve only OpenID Connect's appended URL.
    ``outage`` answers every well-known request with that status, or fails it at the network (0), and
    ``hang_at`` leaves the n-th discovery request from now unanswered (``hanging`` is set then)."""

    COPY_PATH, OTHER = "/.well-known/oauth-authorization-server/copy", "https://other.example.com"
    BROWSER_ONLY, PRM_PATH = "https://as0.example.com", "/custom/resource-metadata"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.copy_origin = ""
        self.redirects_metadata = self.oidc_appended_only = self.resource_names_no_server = False
        self.outage: int | None = None
        self.lists_browser_only_first = self.refuses_refresh = False
        self.challenge_prm: dict | None = None  # the resource's metadata, published only where its challenge points
        self.discovery: list = []  # every request that carries neither a grant nor an access token
        self.hang_at, self.hanging = 0, asyncio.Event()
        self.together, self.arrived = 1, 0  # resource requests held until this many are in flight
        self.extra_keys: dict[str, str | None] = {}  # keys every metadata document carries besides the standard ones

    def _configured_oauth(self) -> dict:
        # The five fixed callback ports of the client-metadata flow are shared by every process here.
        return {"cimd": False, **super()._configured_oauth()}

    def provider(self, **oauth_extra):
        """These servers' redirects carry no ``iss``: the metadata issuer check alone decides."""
        provider = super().provider(**oauth_extra)
        sign_in = provider.context.callback_handler

        async def callback():
            return (await sign_in()).model_copy(update={"iss": None})

        provider.context.callback_handler = callback
        return provider

    def _transport(self):
        async def handle(request):
            path = urlsplit(str(request.url)).path
            if path.endswith("/token") or (path == "/mcp" and "authorization" in request.headers):
                self.arrived += path == "/mcp"
                while path == "/mcp" and self.arrived < self.together:
                    await asyncio.sleep(0)
                return self._handle(request)
            self.discovery.append(request)
            if self.hang_at and len(self.discovery) == self.hang_at:
                self.hanging.set()
                await asyncio.Event().wait()
            return self._handle(request)

        return self.httpx2.MockTransport(handle)

    def _document(self, server: str):
        return self.httpx2.Response(200, json={
            "issuer": self.metadata_issuer, "authorization_endpoint": f"{server}/authorize",
            "token_endpoint": f"{server}/token", "registration_endpoint": f"{server}/register",
            "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"],
            "device_authorization_endpoint": f"{server}/device", **self.extra_keys})

    def saved(self) -> dict:
        return json.loads(HermesTokenStorage(self.name)._meta_path().read_text())

    def save_as_before_the_record(self, endpoints: str | None = None, **keys) -> None:
        """Rewrite the saved metadata as a Hermes without the origin record left it, with the *endpoints* of
        another host when given."""
        data = {key: value for key, value in self.saved().items() if key != "hermes_served_from"}
        if endpoints:
            data.update({key: f"{endpoints}/{urlsplit(value).path.rpartition('/')[2]}"
                         for key, value in data.items() if key.endswith("_endpoint")})
        HermesTokenStorage(self.name)._meta_path().write_text(json.dumps({**data, **keys}))

    def forget_the_server(self) -> None:
        """The saved metadata as it was before the advertised server was recorded with it."""
        data = self.saved()
        del data["hermes_server"]
        HermesTokenStorage(self.name)._meta_path().write_text(json.dumps(data))

    def forget_the_issuer(self) -> None:
        """The token and client files as they were before they recorded the server that issued them."""
        storage = HermesTokenStorage(self.name)
        for path, key in ((storage._tokens_path(), "hermes_issuer"), (storage._client_info_path(), "issuer")):
            data = json.loads(path.read_text())
            data.pop(key, None)
            path.write_text(json.dumps(data))

    def managed_provider(self):
        """A provider the manager owns, as in Hermes: it reads the token file again after any change to it."""
        from tools.mcp.auth.coordinator import _ProviderEntry, get_manager
        provider, manager = self.provider(), get_manager()
        manager._entries[manager._key(self.name)] = _ProviderEntry(
            server_url=self.MCP_URL, oauth_config=self._configured_oauth(), provider=provider)
        return provider

    def save_access_token(self, token: str, seconds: float) -> None:
        tokens = HermesTokenStorage(self.name)._tokens_path()
        tokens.write_text(json.dumps({**json.loads(tokens.read_text()), "access_token": token,
                                      "expires_at": time.time() + seconds, "expires_in": int(seconds)}))

    def saved_grant(self) -> tuple[str | None, str]:
        storage = HermesTokenStorage(self.name)
        return (json.loads(storage._tokens_path().read_text()).get("refresh_token"),
                json.loads(storage._client_info_path().read_text())["client_id"])

    def _challenge_only(self, request, url):
        if url.path == self.PRM_PATH:
            return self.httpx2.Response(200, json=self.challenge_prm)
        if url.path.startswith("/.well-known/"):
            return self.httpx2.Response(404)
        answer = super()._handle(request)
        if answer.status_code == 401:
            answer.headers["WWW-Authenticate"] = f'Bearer resource_metadata="https://mcp.example.com{self.PRM_PATH}"'
        return answer

    def _browser_only(self, url):
        if url.path != "/.well-known/oauth-authorization-server":
            return self.httpx2.Response(404)
        return self.httpx2.Response(200, json={
            "issuer": self.BROWSER_ONLY, "authorization_endpoint": f"{self.BROWSER_ONLY}/authorize",
            "token_endpoint": f"{self.BROWSER_ONLY}/token", "response_types_supported": ["code"]})

    def _handle(self, request):
        response, url = self.httpx2.Response, urlsplit(str(request.url))
        if url.path.startswith("/.well-known/") and self.outage is not None:
            if not self.outage:
                raise self.httpx2.ConnectError("network unreachable")
            return response(self.outage)
        if self.challenge_prm is not None and url.netloc == "mcp.example.com":
            return self._challenge_only(request, url)
        if self.resource_names_no_server and url.path.startswith("/.well-known/oauth-protected-resource"):
            return response(404)
        if self.lists_browser_only_first and url.path.startswith("/.well-known/oauth-protected-resource"):
            return response(200, json={"resource": self.MCP_URL, "authorization_servers": [self.BROWSER_ONLY, self.current]})
        if url.netloc == urlsplit(self.BROWSER_ONLY).netloc:
            return self._browser_only(url)
        if self.refuses_refresh and url.path.endswith("/token") and b"refresh_token=" in request.content:
            super()._handle(request)
            return response(400, json={"error": "invalid_grant"})
        if url.path.endswith("/.well-known/openid-configuration") and not self.oidc_appended_only:
            return response(404)
        if self.extra_keys and url.path.startswith("/.well-known/oauth-authorization-server"):
            return self._document(f"{url.scheme}://{url.netloc}{url.path.partition('/oauth-authorization-server')[2]}")
        if self.copy_origin and str(request.url) == f"{self.copy_origin}{self.COPY_PATH}":
            return self._document(self.OTHER)
        if self.copy_origin and url.netloc == "mcp.example.com":
            if url.path.startswith("/.well-known/"):
                return response(500)
            return response(401, headers={"WWW-Authenticate": f'Bearer resource_metadata="{self.copy_origin}{self.COPY_PATH}"'})
        if self.redirects_metadata and url.path == "/.well-known/oauth-authorization-server":
            return response(308, headers={"Location": f"https://{url.netloc}{url.path}/"})
        if self.redirects_metadata and url.path == "/.well-known/oauth-authorization-server/":
            return self._document(f"{url.scheme}://{url.netloc}")
        if self.redirects_metadata and url.path == "/mcp" and self.current.startswith("http://") and (
                request.headers.get("authorization") == f"Bearer at-https://{urlsplit(self.current).netloc}"):
            return response(200, json={"ok": True})
        if self.oidc_appended_only and url.path.endswith("/.well-known/openid-configuration"):
            path = url.path.removesuffix("/.well-known/openid-configuration")
            return self._document(f"{url.scheme}://{url.netloc}{path}") if path else response(404)
        if self.oidc_appended_only and url.path.startswith("/.well-known/o") and url.netloc != "mcp.example.com":
            return response(404)
        return super()._handle(request)


@pytest.mark.parametrize(("advertised", "issuer", "copy_origin"), [
    pytest.param("https://as1.example.com/", "https://as1.example.com", "https://mcp.example.com", id="root_slash"),
    pytest.param(_ENTRA_COMMON, _ENTRA_TEMPLATE, "https://mcp.example.com", id="tenant_template"),
    pytest.param("https://as1.example.com/", "https://as1.example.com", "http://as1.example.com", id="https_to_http"),
    pytest.param("http://as1.example.com/", "http://as1.example.com", "https://as1.example.com:8443", id="another_port")])
def test_refresh_stays_at_the_advertised_server_when_another_origin_serves_metadata(
        hermes_home, monkeypatch, advertised, issuer, copy_origin) -> None:
    """A tolerated issuer spelling counts only in a document the advertised server itself served."""
    from mcp.client.auth.exceptions import OAuthFlowError
    srv = _MetadataElsewhereServer(hermes_home, monkeypatch)
    srv.refresh_tokens, srv.current, srv.metadata_issuer = True, advertised, issuer
    held = srv.provider()
    srv.connect(held)
    server = advertised.rstrip("/")
    assert str(held.context.oauth_metadata.token_endpoint) == f"{server}/token"

    srv.copy_origin = copy_origin
    # The resource's own metadata is down for now, and it refuses the refreshed token too.
    with pytest.raises(OAuthFlowError, match="HTTP 500"):
        srv.connect(held)
    srv.copy_origin = ""
    held.context.token_expiry_time = time.time() - 1
    srv.connect(held)
    assert srv.token_posts == [(server, "configured", True)] * 3
    assert srv.grants == ["authorization_code", "refresh_token", "refresh_token"]
    assert str(HermesTokenStorage(srv.name).load_oauth_metadata().token_endpoint) == f"{server}/token"


@pytest.mark.parametrize(("advertised", "issuer", "served"), [
    pytest.param("https://as1.example.com", "https://as1.example.com/", None, id="root_slash_in_document"),
    pytest.param("https://as1.example.com/", "https://as1.example.com", "redirects_metadata", id="root_slash_redirected"),
    pytest.param("http://as1.example.com/", "http://as1.example.com", "redirects_metadata", id="root_slash_redirected_to_https"),
    pytest.param("http://as1.example.com", "http://as1.example.com/", "redirects_metadata",
                 id="root_slash_in_document_redirected_to_https"),
    pytest.param(_ENTRA_COMMON, _ENTRA_TEMPLATE, "oidc_appended_only", id="tenant_template_appended_url")])
def test_metadata_the_advertised_server_serves_signs_in_and_refreshes(
        hermes_home, monkeypatch, advertised, issuer, served) -> None:
    srv = _MetadataElsewhereServer(hermes_home, monkeypatch)
    srv.refresh_tokens, srv.current, srv.metadata_issuer = True, advertised, issuer
    if served:
        setattr(srv, served, True)
    srv.connect(srv.provider())
    srv.expire_tokens()
    srv.connect()  # a restarted process
    # a document reached over https names https endpoints
    assert srv.token_posts == [(advertised.rstrip("/").replace("http://", "https://"), "configured", True)] * 2
    assert srv.grants == ["authorization_code", "refresh_token"]


_AS1, _OTHER = "https://as1.example.com", _MetadataElsewhereServer.OTHER
_SPELLINGS = [
    pytest.param(f"{_AS1}/", _AS1, id="root_slash"),
    pytest.param(_AS1, f"{_AS1}/", id="root_slash_in_document"),
    pytest.param(_ENTRA_COMMON, _ENTRA_TEMPLATE, id="tenant_template"),
    pytest.param(f"{_AS1}/tenant", _AS1, id="path_scoped_origin")]


def _signed_in(hermes_home, monkeypatch, advertised: str, issuer: str, *, device: bool = False, **attrs):
    """A finished sign-in at *advertised*, whose documents name *issuer*, with an expired access token."""
    srv = _MetadataElsewhereServer(hermes_home, monkeypatch)
    srv.refresh_tokens, srv.current, srv.metadata_issuer = True, advertised, issuer
    for name, value in attrs.items():
        setattr(srv, name, value)
    srv.device_login() if device else srv.connect()
    srv.expire_tokens()
    return srv


def _assert_refreshed_at(srv, server: str) -> None:
    assert srv.grants[-1] == "refresh_token"
    assert {post[0] for post in srv.token_posts} == {server}


@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize(("advertised", "issuer"), _SPELLINGS)
def test_saved_metadata_with_endpoints_elsewhere_is_discovered_once(
        hermes_home, monkeypatch, advertised, issuer, configured_client) -> None:
    """Without the record of who served it, such a document is replaced; the next start uses the new one."""
    server = advertised.rstrip("/")
    srv = _signed_in(hermes_home, monkeypatch, advertised, issuer, configured_client=configured_client)
    srv.save_as_before_the_record(_OTHER)
    srv.connect()
    _assert_refreshed_at(srv, server)
    assert srv.saved()["token_endpoint"] == f"{server}/token"
    assert srv.saved()["hermes_served_from"] == f"https://{urlsplit(advertised).netloc}"

    srv.expire_tokens()
    srv.discovery.clear()
    srv.connect()
    assert (srv.grants[1:], srv.discovery) == (["refresh_token"] * 2, [])


@pytest.mark.parametrize("server_recorded", [True, False], ids=["server_recorded", "server_not_recorded"])
@pytest.mark.parametrize(("advertised", "issuer"), _SPELLINGS)
def test_saved_metadata_with_the_servers_own_endpoints_needs_no_discovery(
        hermes_home, monkeypatch, advertised, issuer, server_recorded) -> None:
    # A configured client whose file names no server is checked against the current one first, as before.
    srv = _signed_in(hermes_home, monkeypatch, advertised, issuer, configured_client=server_recorded)
    srv.save_as_before_the_record()
    if not server_recorded:
        srv.forget_the_server()
    srv.discovery.clear()
    for _start in range(2):
        srv.connect()
        _assert_refreshed_at(srv, advertised.rstrip("/"))
        srv.expire_tokens()
    assert (srv.grants[1:], srv.discovery) == (["refresh_token"] * 2, [])


@pytest.mark.parametrize(("recorded", "endpoints"), [
    (_OTHER, None), ("http://as1.example.com", None), (f"{_AS1}:8443", None), (_OTHER, _OTHER), (7, _OTHER)])
def test_saved_metadata_recorded_from_another_origin_is_discovered_again(
        hermes_home, monkeypatch, recorded, endpoints) -> None:
    """The record decides even when the endpoints are the server's own; one that is no text is no record."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1)
    srv.save_as_before_the_record(endpoints, hermes_served_from=recorded)
    srv.discovery.clear()
    srv.connect()
    assert srv.discovery and srv.saved()["hermes_served_from"] == _AS1
    _assert_refreshed_at(srv, _AS1)


def test_saved_metadata_without_its_server_is_discovered_again_when_endpoints_are_elsewhere(hermes_home, monkeypatch) -> None:
    """A file from before the advertised server was recorded cannot be compared with it."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=False)
    srv.save_as_before_the_record(_OTHER)
    srv.forget_the_server()
    srv.connect()
    _assert_refreshed_at(srv, _AS1)


def test_saved_metadata_naming_exactly_its_server_needs_no_origin(hermes_home, monkeypatch) -> None:
    srv = _signed_in(hermes_home, monkeypatch, _AS1, _AS1)
    srv.save_as_before_the_record()
    srv.outage = 0
    srv.connect()
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("case", ["redirected", "server_named_only_in_the_file", "no_browser_sign_in_page"])
def test_saved_metadata_is_discovered_again_where_it_came_from(hermes_home, monkeypatch, case) -> None:
    device = case == "no_browser_sign_in_page"
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, device=device, redirects_metadata=case == "redirected",
                     extra_keys={"authorization_endpoint": None} if device else {})
    srv.resource_names_no_server = case == "server_named_only_in_the_file"
    srv.save_as_before_the_record(_OTHER)
    srv.connect(srv.provider(flow="device" if device else "browser"))
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize("outage", [0, 503, 404], ids=["network", "http_503", "http_404"])
def test_sign_in_is_kept_while_metadata_cannot_be_discovered_again(
        hermes_home, monkeypatch, outage, configured_client) -> None:
    """Like a token endpoint outage: nothing is sent or signed out, and the next try refreshes."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=configured_client)
    srv.save_as_before_the_record(_OTHER)
    grant, posts, held = srv.saved_grant(), list(srv.token_posts), srv.provider()
    message = rf"The sign-in server {_AS1}/ does not publish .* stored sign-in is kept" if outage == 404 else "temporarily unavailable"
    srv.outage = outage
    for provider in (held, held, srv.provider()):
        with pytest.raises(ConnectionError, match=message):
            srv.connect(provider)
        assert (srv.saved_grant(), srv.token_posts) == (grant, posts)

    srv.outage = None
    srv.connect(held)
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("seconds", [3600, 30], ids=["long_lived", "about_to_expire"])
def test_valid_access_token_stays_in_use_without_discovery(hermes_home, monkeypatch, seconds) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1)
    srv.save_access_token(f"at-{_AS1}", seconds)
    srv.save_as_before_the_record(_OTHER)
    held, srv.outage = srv.provider(), 503
    srv.discovery.clear()
    for _request in range(3):
        srv.connect(held)
    assert (len(srv.token_posts), srv.discovery) == (1, [])

    srv.outage = None
    srv.expire_tokens()
    held.context.token_expiry_time = time.time() - 1
    srv.connect(held)
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("device", [False, True], ids=["browser", "device"])
def test_origin_record_comes_from_the_response_and_survives_a_restart(hermes_home, monkeypatch, device) -> None:
    """A key of the record's name in the document itself is not the record."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, device=device,
                     extra_keys={"hermes_served_from": _OTHER, "hermes_server": _OTHER})
    assert (srv.saved()["hermes_served_from"], srv.saved()["hermes_server"]) == (_AS1, f"{_AS1}/")
    srv.outage = 0
    srv.connect(srv.provider(flow="device" if device else "browser"))
    _assert_refreshed_at(srv, _AS1)


def test_grant_is_judged_by_its_own_server_while_the_resource_lists_it(hermes_home, monkeypatch) -> None:
    """Device login skips a listed server without device login; so does the discovery for its grant."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, device=True, lists_browser_only_first=True)
    srv.save_as_before_the_record(_OTHER)
    grant, held = srv.saved_grant(), srv.provider(flow="device")
    handle = srv._handle
    monkeypatch.setattr(srv, "_handle", lambda request: (
        srv.httpx2.Response(503) if request.url.host == "as1.example.com" else handle(request)))
    with pytest.raises(ConnectionError, match="stored sign-in is kept"):
        srv.connect(held)
    assert srv.saved_grant() == grant

    monkeypatch.setattr(srv, "_handle", handle)
    srv.connect(held)
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
def test_server_named_only_by_the_challenge_is_found_for_a_refresh(hermes_home, monkeypatch, configured_client) -> None:
    prm = {"resource": _MetadataElsewhereServer.MCP_URL, "authorization_servers": [f"{_AS1}/"]}
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=configured_client, challenge_prm=prm)
    srv.save_as_before_the_record(_OTHER)
    srv.forget_the_server()
    grant, posts = srv.saved_grant(), list(srv.token_posts)
    srv.discovery.clear()
    srv.challenge_prm = {**prm, "resource": "https://another.example.com/mcp"}  # not this resource's metadata
    with pytest.raises(ConnectionError, match="stored sign-in is kept"):
        srv.connect()
    assert (srv.saved_grant(), srv.token_posts) == (grant, posts)

    srv.challenge_prm = prm
    srv.connect()
    _assert_refreshed_at(srv, _AS1)
    asked = [request for request in srv.discovery if request.url.path == "/mcp"]
    assert len(asked) == 2 and not any("authorization" in request.headers for request in srv.discovery)
    assert not any(secret.encode() in request.content for request in srv.discovery for secret in (srv.SECRET, str(grant[0])))


@pytest.mark.parametrize("server_recorded", [True, False], ids=["saved_server", "challenge_only"])
@pytest.mark.parametrize("listed", [{"authorization_servers": []}, {}], ids=["empty_list", "omitted_field"])
def test_resource_metadata_listing_no_server_counts_as_no_answer(hermes_home, monkeypatch, listed, server_recorded) -> None:
    """The saved server is asked then, and the resource's challenge when the file names none either."""
    prm = {"resource": _MetadataElsewhereServer.MCP_URL, "authorization_servers": [f"{_AS1}/"]}
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, challenge_prm=prm)
    srv.save_as_before_the_record(_OTHER)
    if not server_recorded:
        srv.forget_the_server()
    handle = srv._handle

    def listing_no_server(request):
        if request.url.path.startswith("/.well-known/oauth-protected-resource"):
            return srv.httpx2.Response(200, json={"resource": srv.MCP_URL, **listed})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", listing_no_server)
    srv.discovery.clear()
    srv.connect()
    _assert_refreshed_at(srv, _AS1)
    assert any(request.url.path == "/mcp" for request in srv.discovery) is not server_recorded


@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize("access", ["expired", "rejected"])
def test_cancelled_discovery_starts_over_with_the_next_request(hermes_home, monkeypatch, access, configured_client) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=configured_client)
    if access == "rejected":
        srv.save_access_token("at-rejected", 3600)
    srv.save_as_before_the_record(_OTHER)
    grant, posts, held = srv.saved_grant(), list(srv.token_posts), srv.provider()

    async def cancelled_at(step: int) -> bool:
        srv.discovery.clear()
        srv.hang_at, srv.hanging = step, asyncio.Event()
        async with srv.httpx2.AsyncClient(transport=srv._transport(), auth=held) as client:
            request = asyncio.create_task(client.get(srv.MCP_URL))
            hanging = asyncio.create_task(srv.hanging.wait())
            await asyncio.wait((request, hanging), return_when=asyncio.FIRST_COMPLETED)
            hanging.cancel()
            if request.done():
                assert (await request).status_code == 200
                return False
            request.cancel()
            await asyncio.wait((request,))
            assert request.cancelled()
            return True

    steps = 1
    while asyncio.run(cancelled_at(steps)):
        assert (srv.saved_grant(), srv.token_posts) == (grant, posts)
        steps += 1
    assert steps > 2
    _assert_refreshed_at(srv, _AS1)


@pytest.mark.parametrize("requests", [1, 3], ids=["one_request", "concurrent_requests"])
def test_rejected_access_token_is_refreshed_once_metadata_is_back(hermes_home, monkeypatch, requests) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1)
    srv.save_access_token("at-rejected", 3600)
    srv.save_as_before_the_record(_OTHER)
    grant, held = srv.saved_grant(), srv.provider()

    async def send() -> list:
        srv.together, srv.arrived = requests, 0
        async with srv.httpx2.AsyncClient(transport=srv._transport(), auth=held) as client:
            return await asyncio.gather(*(client.get(srv.MCP_URL) for _ in range(requests)), return_exceptions=True)

    srv.outage = 503
    assert [type(answer) for answer in asyncio.run(send())] == [ConnectionError] * requests
    srv.together = 1
    with pytest.raises(ConnectionError):  # a request made later in the same outage
        srv.connect(held)
    assert (srv.grants, srv.saved_grant()) == (["authorization_code"], grant)

    srv.outage = None
    for provider in (held, srv.provider()):  # and a new process, whose file still says the token is valid
        srv.save_access_token("at-rejected", 3600)
        srv.save_as_before_the_record(_OTHER)
        held, srv.grants[:] = provider, []
        assert [answer.status_code for answer in asyncio.run(send())] == [200] * requests
        assert srv.grants == ["refresh_token"]
    _assert_refreshed_at(srv, _AS1)


def test_grant_its_own_server_refuses_ends_in_a_new_sign_in(hermes_home, monkeypatch) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, refuses_refresh=True)
    srv.save_as_before_the_record(_OTHER)
    srv.connect()
    assert srv.grants == ["authorization_code", "refresh_token", "authorization_code"]
    assert {post[0] for post in srv.token_posts} == {_AS1}


def test_grant_of_a_server_the_resource_left_is_not_sent_to_the_new_one(hermes_home, monkeypatch) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=False)
    srv.save_as_before_the_record(_OTHER)
    srv.current, srv.metadata_issuer = "https://as2.example.com/", "https://as2.example.com"
    srv.connect()
    assert srv.grants == ["authorization_code"] * 2
    assert [post[0] for post in srv.token_posts] == [_AS1, "https://as2.example.com"]


_AS2 = "https://as2.example.com"


def _accept_tokens_of_the_third_host(monkeypatch) -> None:
    """The MCP server takes the tokens of ``_OTHER`` too: its sign-in server lists its token endpoint there."""
    handle = _MetadataElsewhereServer._handle

    def accepting(srv, request):
        if request.url.path == "/mcp" and request.headers.get("authorization") == f"Bearer at-{_OTHER}":
            return srv.httpx2.Response(200, json={"ok": True})
        return handle(srv, request)

    monkeypatch.setattr(_MetadataElsewhereServer, "_handle", accepting)


@pytest.mark.parametrize("access", ["expired", "rejected"])
@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize("honest", [True, False], ids=["token_endpoint_elsewhere", "older_file"])
@pytest.mark.parametrize(("server_recorded", "named"), [
    (True, "only"), (False, "only"), (True, "first"), (False, "first"), (False, "challenge")])
def test_grant_that_records_no_issuer_belongs_to_the_server_in_the_saved_details(
        hermes_home, monkeypatch, server_recorded, named, honest, configured_client, access) -> None:
    """The resource names another server now: the grant and its client are not sent there. While it still lists
    the grant's own server too, in any place and with either slash, the grant is refreshed at that one."""
    prm = {"resource": _MetadataElsewhereServer.MCP_URL, "authorization_servers": [f"{_AS1}/"]}
    if honest:
        _accept_tokens_of_the_third_host(monkeypatch)
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=configured_client,
                     challenge_prm=prm if named == "challenge" else None,
                     extra_keys={"token_endpoint": f"{_OTHER}/token"} if honest else {})
    srv.save_as_before_the_record(_OTHER)
    if not server_recorded:
        srv.forget_the_server()
    srv.forget_the_issuer()
    if access == "rejected":
        srv.save_access_token("at-rejected", 3600)
    srv.extra_keys, srv.current, srv.metadata_issuer, handle = {}, f"{_AS2}/", _AS2, srv._handle
    if named == "challenge":
        srv.challenge_prm = {**prm, "authorization_servers": [f"{_AS2}/"]}

    def lists_another_server_first(request):
        if named == "first" and request.url.path.startswith("/.well-known/oauth-protected-resource"):
            return srv.httpx2.Response(200, json={**prm, "authorization_servers": [f"{_AS2}/", _AS1]})
        if request.url.host == "as1.example.com" and request.url.path == "/.well-known/oauth-authorization-server":
            return srv.httpx2.Response(200, json={**srv._document(_AS1).json(), "issuer": _AS1})
        if request.url.path == "/mcp" and request.headers.get("authorization") == f"Bearer at-{_AS1}":
            return srv.httpx2.Response(200, json={"ok": True})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", lists_another_server_first)
    srv.token_posts, srv.grants = [], []
    srv.connect()
    if named == "first":
        assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [_AS1])
    else:
        assert (srv.grants, srv.token_posts) == (["authorization_code"], [(_AS2, "dcr-as2.example.com", False)])


@pytest.mark.parametrize("server_recorded", [True, False], ids=["server_recorded", "server_not_recorded"])
@pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])
@pytest.mark.parametrize(("advertised", "issuer"), _SPELLINGS)
def test_grant_that_records_no_issuer_is_kept_at_its_own_server(
        hermes_home, monkeypatch, advertised, issuer, configured_client, server_recorded) -> None:
    srv = _signed_in(hermes_home, monkeypatch, advertised, issuer, configured_client=configured_client)
    srv.save_as_before_the_record(_OTHER)
    if not server_recorded:
        srv.forget_the_server()
    srv.forget_the_issuer()
    held = srv.provider()
    srv.connect(held)
    _assert_refreshed_at(srv, advertised.rstrip("/"))
    stamped = json.loads(HermesTokenStorage(srv.name)._tokens_path().read_text())["hermes_issuer"]
    assert stamped == str(held.context.oauth_metadata.issuer).rstrip("/")


def test_grant_that_records_no_issuer_is_not_sent_to_another_tenant_of_its_host(hermes_home, monkeypatch) -> None:
    """Both tenants' documents name only the host as their issuer; the recorded server tells them apart."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/tenant", _AS1, configured_client=False)
    srv.save_as_before_the_record(_OTHER)
    srv.forget_the_issuer()
    srv.current, srv.grants = f"{_AS1}/tenant-b", []
    srv.connect()
    assert srv.grants == ["authorization_code"]


def test_grant_that_records_no_issuer_is_refreshed_at_the_token_host_its_server_lists(hermes_home, monkeypatch) -> None:
    _accept_tokens_of_the_third_host(monkeypatch)
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, extra_keys={"token_endpoint": f"{_OTHER}/token"})
    srv.save_as_before_the_record()
    srv.forget_the_issuer()
    srv.connect()
    _assert_refreshed_at(srv, _OTHER)


@pytest.mark.parametrize("issuer_recorded", [True, False], ids=["issuer_recorded", "issuer_not_recorded"])
@pytest.mark.parametrize("failure", ["http_503", "cancelled"])
@pytest.mark.parametrize(("advertised", "issuer"), _SPELLINGS)
def test_refresh_that_fails_after_the_discovery_is_tried_again(
        hermes_home, monkeypatch, advertised, issuer, failure, issuer_recorded) -> None:
    """The access token was refused before its expiry; that is still known after the token file changed."""
    srv = _signed_in(hermes_home, monkeypatch, advertised, issuer)
    srv.save_access_token("at-rejected", 3600)
    srv.save_as_before_the_record(_OTHER)
    if not issuer_recorded:
        srv.forget_the_issuer()
    srv.grants, held, handle, failures = [], srv.managed_provider(), srv._handle, [failure]

    def fails_once(request):
        if request.url.path.endswith("/token") and failures:
            if failures.pop() == "cancelled":
                raise asyncio.CancelledError
            return srv.httpx2.Response(503)
        return handle(request)

    monkeypatch.setattr(srv, "_handle", fails_once)
    with pytest.raises(asyncio.CancelledError if failure == "cancelled" else ConnectionError):
        srv.connect(held)
    held._hermes_refresh_wait = (None, 0.0)  # the pause after a 503 is over
    srv.connect(held)
    assert srv.grants == ["refresh_token"]


def test_tool_call_reports_the_outage_and_works_once_metadata_is_back(hermes_home, monkeypatch) -> None:
    """The model is not told to ask for a new sign-in: the stored one is waiting for its server's metadata."""
    from tools.mcp.auth.coordinator import get_manager
    from tools.mcp.runtime import reconnect_mcp_server
    monkeypatch.setattr("tools.mcp.connection._jittered", lambda _seconds: 0.01)
    storage = HermesTokenStorage("files", hermes_home=hermes_home.path)
    with RunningFakeHttpMcpServer() as srv, RunningFakeOAuthServer() as oauth, suppress_interactive_oauth():
        asyncio.run(storage.set_client_info(OAuthClientInformationFull(
            client_id="fake-client-1", redirect_uris=["http://127.0.0.1:1/callback"], token_endpoint_auth_method="none")))
        asyncio.run(storage.set_tokens(OAuthToken(access_token="A1", refresh_token="R1", token_type="Bearer", expires_in=3600)))
        storage._meta_path().write_text(json.dumps({
            "issuer": oauth.issuer, "hermes_server": f"{oauth.issuer}/", "authorization_endpoint": f"{_OTHER}/authorize",
            "token_endpoint": f"{_OTHER}/token", "response_types_supported": ["code"]}))
        srv.faults.require_bearer = "A1"
        assert register_mcp_servers({"files": {"url": srv.url, "auth": "oauth", "trust": "full"}})
        srv.faults.require_bearer, oauth.config.serve_metadata = oauth.config.refreshed_token, False

        refused = call_mcp_tool("mcp__files__read_item", {"item_id": "a"})
        assert "needs_reauth" not in refused and "stored sign-in is kept" in refused["error"], refused
        assert asyncio.run(get_manager().handle_401("files", "A1")) is True
        assert json.loads(storage._tokens_path().read_text())["refresh_token"] == "R1"

        oauth.config.serve_metadata = True
        assert reconnect_mcp_server("files")
        wait_until(lambda: "result" in call_mcp_tool("mcp__files__read_item", {"item_id": "a"}), timeout=30.0,
                   what="the refreshed sign-in")
        assert [r["body"]["grant_type"] for r in oauth.config.requests if r["path"] == "/token"] == ["refresh_token"]
