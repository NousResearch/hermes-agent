"""Saved and live authorization-server metadata is used only from the server the MCP server names. Every test
drives the real provider and SDK flow (or the real ``login_device``) against ``_MovingAuthServer``."""

from __future__ import annotations

import json
import time
from urllib.parse import urlsplit

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_configured_client import _MovingAuthServer
from tools.mcp.auth import HermesTokenStorage

pytest.importorskip("mcp.client.auth.oauth2")


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


_ENTRA_COMMON = "https://login.microsoftonline.com/common/v2.0"
_ENTRA_TEMPLATE = "https://login.microsoftonline.com/{tenantid}/v2.0"


class _MetadataElsewhereServer(_MovingAuthServer):
    """``_MovingAuthServer`` that can point its challenge at a metadata document of another origin, and whose
    authorization server can redirect to its metadata over https or serve only OpenID Connect's appended URL.
    ``outage`` answers every well-known request with that status, or fails it at the network (0)."""

    COPY_PATH, OTHER = "/.well-known/oauth-authorization-server/copy", "https://other.example.com"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.copy_origin = ""
        self.redirects_metadata = self.oidc_appended_only = self.resource_names_no_server = False
        self.outage: int | None = None
        self.extra_keys: dict[str, str | None] = {}  # keys every metadata document carries besides the standard ones

    def provider(self, **oauth_extra):
        """These servers' redirects carry no ``iss``: the metadata issuer check alone decides."""
        provider = super().provider(**oauth_extra)
        sign_in = provider.context.callback_handler

        async def callback():
            return (await sign_in()).model_copy(update={"iss": None})

        provider.context.callback_handler = callback
        return provider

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

    def saved_grant(self) -> tuple[str | None, str]:
        storage = HermesTokenStorage(self.name)
        return (json.loads(storage._tokens_path().read_text()).get("refresh_token"),
                json.loads(storage._client_info_path().read_text())["client_id"])

    def _handle(self, request):
        response, url = self.httpx2.Response, urlsplit(str(request.url))
        if url.path.startswith("/.well-known/") and self.outage is not None:
            if not self.outage:
                raise self.httpx2.ConnectError("network unreachable")
            return response(self.outage)
        if self.resource_names_no_server and url.path.startswith("/.well-known/oauth-protected-resource"):
            return response(404)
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
    with pytest.raises(OAuthFlowError, match="HTTP 500"):  # the resource's own metadata is down for now
        srv.connect(held)
    srv.copy_origin = ""
    held.context.token_expiry_time = time.time() - 1
    srv.connect(held)
    assert srv.token_posts == [(server, "configured", True)] * 2
    assert srv.grants == ["authorization_code", "refresh_token"]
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
def test_saved_metadata_without_an_origin_is_discovered_once(
        hermes_home, monkeypatch, advertised, issuer, configured_client) -> None:
    """A saved document in a tolerated spelling is used when the record says its server served it. Without
    the record it is discovered again, wherever its endpoints are; the next start uses the new record."""
    server = advertised.rstrip("/")
    for endpoints in (_OTHER, None):
        srv = _signed_in(hermes_home, monkeypatch, advertised, issuer, configured_client=configured_client)
        srv.save_as_before_the_record(endpoints)
        srv.connect()
        _assert_refreshed_at(srv, server)
        assert srv.saved()["token_endpoint"] == f"{server}/token"
        assert srv.saved()["hermes_served_from"] == f"https://{urlsplit(advertised).netloc}"

        srv.expire_tokens()
        srv.outage = 0  # a second start needs no discovery
        srv.connect()
        assert srv.grants[1:] == ["refresh_token"] * 2
        HermesTokenStorage(srv.name).remove()


@pytest.mark.parametrize("recorded", [_OTHER, "http://as1.example.com", f"{_AS1}:8443", 7])
def test_saved_metadata_recorded_from_another_origin_is_discovered_again(hermes_home, monkeypatch, recorded) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1)
    srv.save_as_before_the_record(_OTHER, hermes_served_from=recorded)
    srv.connect()
    _assert_refreshed_at(srv, _AS1)


def test_saved_metadata_without_its_server_is_discovered_again_when_endpoints_are_elsewhere(hermes_home, monkeypatch) -> None:
    """A file from before the advertised server was recorded cannot be compared with it."""
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1, configured_client=False)
    srv.save_as_before_the_record(_OTHER)
    data = srv.saved()
    del data["hermes_server"]
    HermesTokenStorage(srv.name)._meta_path().write_text(json.dumps(data))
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
    srv.outage = outage
    for provider in (held, held, srv.provider()):
        with pytest.raises(ConnectionError, match="stored sign-in is kept"):
            srv.connect(provider)
        assert (srv.saved_grant(), srv.token_posts) == (grant, posts)

    srv.outage = None
    srv.connect(held)
    _assert_refreshed_at(srv, _AS1)


def test_valid_access_token_stays_in_use_while_metadata_cannot_be_discovered_again(hermes_home, monkeypatch) -> None:
    srv = _signed_in(hermes_home, monkeypatch, f"{_AS1}/", _AS1)
    tokens = HermesTokenStorage(srv.name)._tokens_path()
    tokens.write_text(json.dumps({**json.loads(tokens.read_text()), "expires_at": time.time() + 3600}))
    srv.save_as_before_the_record(_OTHER)
    held, srv.outage = srv.provider(), 503
    srv.connect(held)
    assert len(srv.token_posts) == 1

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
