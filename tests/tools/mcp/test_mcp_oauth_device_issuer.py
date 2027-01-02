"""Which authorization server ``hermes mcp login --flow device`` uses when an MCP server publishes no
protected-resource metadata and its own metadata names an issuer on another host. Every test runs the real
``login_device`` and, after a sign-in, a refresh by the real provider."""

from __future__ import annotations

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.fixtures.moving_auth_server import NamedIssuerServer
from tools.mcp.auth import HermesTokenStorage

pytest.importorskip("mcp.client.auth.oauth2")

ISSUER, ELSEWHERE, BROWSER = NamedIssuerServer.ISSUER, "https://api.third.example", "https://login.third.example"
OAUTH, OIDC = "/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"

# Metadata of the MCP host that names ISSUER while a login endpoint is not on that issuer's origin.
OTHER_ENDPOINTS = {
    "endpoints_on_a_third_host": {"endpoints": ELSEWHERE},
    "endpoints_on_another_port": {"endpoints": f"{ISSUER}:8443"},
    "endpoints_with_userinfo": {"endpoints": "https://auth.other.example@api.third.example"},
    "endpoints_on_plain_http": {"endpoints": "http://auth.other.example"},
    "token_endpoint_on_a_third_host": {"endpoints": ISSUER, "document": {"token_endpoint": f"{ELSEWHERE}/token"}},
    "device_endpoint_on_a_third_host": {
        "endpoints": ISSUER, "document": {"device_authorization_endpoint": f"{ELSEWHERE}/device"}},
    "registration_endpoint_on_a_third_host": {
        "endpoints": ISSUER, "document": {"registration_endpoint": f"{ELSEWHERE}/register"}},
}


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _login_and_refresh(srv: NamedIssuerServer) -> None:
    srv.device_login()
    srv.expire_tokens()
    srv.connect(srv.provider(flow="device"))
    assert srv.grants[-1] == "refresh_token"


def _assert_login_stops(srv: NamedIssuerServer, match: str) -> None:
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match=match):
        srv.device_login()
    assert srv.token_posts == []
    assert srv.hosts_asked() <= {"mcp.example.com", "auth.other.example"}
    assert all(path == "/mcp" or "/.well-known/" in path for _host, path in srv.requests)


@pytest.mark.parametrize("server", OTHER_ENDPOINTS.values(), ids=OTHER_ENDPOINTS)
def test_login_uses_the_endpoints_the_named_issuer_publishes(hermes_home, monkeypatch, server) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, **server)
    _login_and_refresh(srv)
    assert set(srv.token_posts) == {(ISSUER, "configured", True)}
    assert srv.hosts_asked() == {"mcp.example.com", "auth.other.example"}
    assert srv.well_known_asked("auth.other.example") == [OAUTH]
    assert HermesTokenStorage(srv.name).configured_client_issuer("configured") == ISSUER


@pytest.mark.parametrize("server", [
    *(pytest.param({**server, "issuer_publishes": False}, id=name) for name, server in OTHER_ENDPOINTS.items()),
    pytest.param({"endpoints": "http://auth.other.example", "issuer": "http://auth.other.example"}, id="plain_http_issuer"),
    pytest.param({"endpoints": ELSEWHERE, "issuer_answers": {path: {"issuer": ELSEWHERE} for path in (OAUTH, OIDC)}},
                 id="issuer_names_a_third_issuer")])
def test_login_stops_when_the_named_issuer_does_not_confirm_the_endpoints(hermes_home, monkeypatch, server) -> None:
    _assert_login_stops(NamedIssuerServer(hermes_home, monkeypatch, **server), "issuer mismatch")


@pytest.mark.parametrize("endpoints, document", [
    pytest.param("https://AUTH.other.example:443", {}, id="endpoints_on_the_issuer"),
    pytest.param(ISSUER, {"authorization_endpoint": f"{BROWSER}/authorize"}, id="separate_browser_host")])
def test_login_needs_only_its_own_endpoints_on_the_issuer(hermes_home, monkeypatch, endpoints, document) -> None:
    """The issuer's own document is not needed then, so it may publish none."""
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=endpoints, document=document, issuer_publishes=False)
    _login_and_refresh(srv)
    assert set(srv.token_posts) == {(ISSUER, "configured", True)}
    assert srv.hosts_asked() == {"mcp.example.com", "auth.other.example"}
    assert srv.well_known_asked("auth.other.example") == []
    assert HermesTokenStorage(srv.name).configured_client_issuer("configured") == ISSUER


@pytest.mark.parametrize("later", ["more_scope_needed", "new_sign_in_without_metadata"])
def test_browser_sign_in_never_opens_a_browser_host_the_issuer_did_not_name(hermes_home, monkeypatch, later) -> None:
    """Both browser sign-ins start from the metadata the device login saved."""
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ISSUER, document={"authorization_endpoint": f"{BROWSER}/authorize"})
    srv.configured_client = later == "more_scope_needed"
    srv.device_login()
    if later == "more_scope_needed":
        srv.needs_scope = "files:write"
    else:
        srv.login_wipe()
        srv.serve_metadata = False
    provider, opened = srv.provider(), []
    redirect, callback = provider.context.redirect_handler, provider.context.callback_handler

    async def record(url: str) -> None:
        opened.append(url)
        await redirect(url)

    async def without_iss():  # optional in a redirect; the check of a present one is not what this is about
        return (await callback()).model_copy(update={"iss": None})

    provider.context.redirect_handler, provider.context.callback_handler = record, without_iss
    srv.connect(provider)
    assert len(opened) == 1 and not opened[0].startswith(BROWSER)
    assert srv.hosts_asked() == {"mcp.example.com", "auth.other.example"}


@pytest.mark.parametrize("issuer, answers, asked", [
    pytest.param(ISSUER, {OAUTH: {"device_authorization_endpoint": None}}, [OAUTH, OIDC], id="first_lacks_device_endpoint"),
    pytest.param(ISSUER, {OAUTH: b"<html>sign in</html>"}, [OAUTH, OIDC], id="first_is_not_json"),
    pytest.param(ISSUER, {OAUTH: {"token_endpoint": "nowhere"}}, [OAUTH, OIDC], id="first_has_an_invalid_field"),
    pytest.param(ISSUER, {OAUTH: {"issuer": ELSEWHERE}}, [OAUTH, OIDC], id="first_names_another_issuer"),
    pytest.param(ISSUER, {OAUTH: {"grant_types_supported": ["authorization_code"]}}, [OAUTH, OIDC], id="first_lacks_device_grant"),
    pytest.param(f"{ISSUER}/tenant-a", {f"{OAUTH}/tenant-a": 403}, [f"{OAUTH}/tenant-a", f"{OIDC}/tenant-a"], id="path_issuer_403"),
    pytest.param(f"{ISSUER}/tenant-a", {f"{OAUTH}/tenant-a": 403, f"{OIDC}/tenant-a": 500},
                 [f"{OAUTH}/tenant-a", f"{OIDC}/tenant-a", f"/tenant-a{OIDC}"], id="path_issuer_last_url"),
    pytest.param(ISSUER, {OAUTH: 404}, [OAUTH, OIDC], id="first_404")])
def test_login_reads_on_until_the_named_issuer_serves_usable_metadata(hermes_home, monkeypatch, issuer, answers, asked) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer=issuer, issuer_answers=answers)
    _login_and_refresh(srv)
    assert set(srv.token_posts) == {(issuer, "configured", True)}
    assert srv.well_known_asked("auth.other.example") == asked
    assert HermesTokenStorage(srv.name).configured_client_issuer("configured") == issuer


@pytest.mark.parametrize("answers, reason", [
    pytest.param({OAUTH: 403, OIDC: 404}, r"HTTP 403", id="404_last"),
    pytest.param({OAUTH: 403, OIDC: {"device_authorization_endpoint": None}}, "does not advertise device authorization", id="no_device_last"),
    pytest.param({OAUTH: 404, OIDC: {"token_endpoint": "nowhere"}}, "OAuth metadata has invalid fields$", id="invalid_last")])
def test_login_that_stops_gives_the_last_useful_reason(hermes_home, monkeypatch, answers, reason) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer_answers=answers)
    _assert_login_stops(srv, f"issuer mismatch: .*{reason}")


def test_named_issuer_tries_oidc_after_oauth_timeout(hermes_home, monkeypatch) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE)
    answer = srv._issuer_answer

    def respond(origin, path):
        if path == OAUTH:
            raise srv.httpx2.ReadTimeout("metadata timed out")
        return answer(origin, path)

    monkeypatch.setattr(srv, "_issuer_answer", respond)
    _login_and_refresh(srv)
    assert srv.well_known_asked("auth.other.example") == [OAUTH, OIDC]
    assert set(srv.token_posts) == {(ISSUER, "configured", True)}


def test_login_reports_a_network_failure_when_the_named_issuer_is_unreachable(hermes_home, monkeypatch) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE)

    def unreachable(origin, path):
        raise srv.httpx2.ConnectError("network unreachable")

    monkeypatch.setattr(srv, "_issuer_answer", unreachable)
    _assert_login_stops(srv, "network request failed; check the connection and try again$")
    assert srv.well_known_asked("auth.other.example") == [OAUTH, OIDC]


def test_mismatch_error_leaves_out_credentials_of_the_server_url(hermes_home, monkeypatch) -> None:
    from mcp.client.auth.exceptions import OAuthFlowError
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer_publishes=False)
    srv.MCP_URL = "https://user:pa55word@mcp.example.com/mcp"
    handle = srv._handle

    def without_userinfo(request):
        return handle(srv.httpx2.Request(request.method, request.url.copy_with(userinfo=b""),
                                         headers=request.headers, content=request.content))

    monkeypatch.setattr(srv, "_handle", without_userinfo)
    with pytest.raises(OAuthFlowError, match=r"issuer mismatch: https://mcp\.example\.com/\.well-known/") as stopped:
        srv.device_login()
    assert "pa55word" not in str(stopped.value)


def test_advertised_server_is_still_judged_by_its_first_answer(hermes_home, monkeypatch) -> None:
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer_answers={OAUTH: 403})
    srv.current = ISSUER
    with pytest.raises(RuntimeError, match="HTTP 403"):
        srv.device_login()
    assert srv.well_known_asked("auth.other.example") == [OAUTH] and srv.token_posts == []


def test_configured_client_stays_with_the_named_tenant_whose_metadata_names_the_origin(hermes_home, monkeypatch) -> None:
    """Two tenants of one host whose documents name only that host. The client is bound to tenant-a by a login
    with protected-resource metadata; without it the MCP host's own metadata names the tenant."""
    tenant_a, tenant_b = f"{ISSUER}/tenant-a", f"{ISSUER}/tenant-b"
    srv = NamedIssuerServer(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer=tenant_a,
                            issuer_answers={f"{OAUTH}/tenant-a": {"registration_endpoint": None}})
    srv.issued_by_origin, srv.current = True, tenant_a
    srv.device_login()
    srv.current = None
    _login_and_refresh(srv)
    assert set(srv.token_posts) == {(tenant_a, "configured", True)}
    storage = HermesTokenStorage(srv.name)
    assert storage.configured_client_issuer("configured") == tenant_a
    assert storage.load_oauth_metadata() is not None and storage.loaded_metadata_server == (True, tenant_a)

    srv.issuer = tenant_b
    srv.device_login()
    assert srv.token_posts[-1] == (tenant_b, "dcr-auth.other.example", False)
    assert storage.configured_client_issuer("configured") == tenant_a

    srv.issuer, srv.issuer_publishes, srv.issuer_answers = tenant_a, False, {}
    srv.token_posts, srv.requests = [], []
    _assert_login_stops(srv, "issuer mismatch")  # naming the tenant is not enough: its document has to be read
