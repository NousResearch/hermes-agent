"""Older device sign-ins whose issuer is written in another spelling of the same URL, and the order in which the MCP
host's own documents are read. The sign-in is refreshed at its issuer; an issuer that differs in more is another one."""

from __future__ import annotations

import json
import time

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_saved_device_metadata import (
    CLIENTS,
    ELSEWHERE,
    ISSUER,
    NEW,
    OAUTH,
    OIDC,
    _advertise,
    _refreshes_without_discovery,
    _signed_in_before,
    _storage,
)

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.client.auth.exceptions import OAuthFlowError

TENANT = f"{ISSUER}/tenant-a"


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _older_sign_in(hermes_home, monkeypatch, saved: str, *, now: str, access: str = "expired", issuer_recorded: bool = True,
                   configured_client: bool = True):
    """Signed in at *saved*, as the file has it; both the MCP host and the issuer write *now* today."""
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, issuer=saved, configured_client=configured_client)
    path = _storage(srv)._tokens_path()
    tokens = {**json.loads(path.read_text()), "hermes_issuer": saved.rstrip("/")}
    if not issuer_recorded:
        del tokens["hermes_issuer"]
    if access == "rejected":
        tokens.update(access_token="refused", expires_in=3600, expires_at=time.time() + 3600)
    path.write_text(json.dumps(tokens))
    srv.issuer = now
    well_known = (OAUTH, OIDC, f"{OAUTH}/tenant-a", f"{OIDC}/tenant-a", f"/tenant-a{OIDC}")
    srv.issuer_answers = {path: {"issuer": now} for path in well_known}
    handle = srv._handle

    def refusing(request):
        if request.url.path == "/mcp" and request.headers.get("authorization") == "Bearer refused":
            return srv.httpx2.Response(401)
        return handle(request)

    monkeypatch.setattr(srv, "_handle", refusing)
    return srv


def _assert_refreshed_at_its_issuer(srv) -> None:
    assert srv.grants == ["refresh_token"]
    assert [post[0].rstrip("/") for post in srv.token_posts] in ([ISSUER], [TENANT])
    _refreshes_without_discovery(srv, srv.token_posts[0][0])


@CLIENTS
@pytest.mark.parametrize("access", ["expired", "rejected"])
@pytest.mark.parametrize("issuer_recorded", [True, False], ids=["issuer_recorded", "issuer_not_recorded"])
@pytest.mark.parametrize(("saved", "now"), [
    (ISSUER, "https://Auth.Other.Example"), (ISSUER, "HTTPS://auth.other.example"), (ISSUER, f"{ISSUER}:443"),
    (f"{ISSUER}/", f"{ISSUER}:443/"), (ISSUER, f"{ISSUER}/"), (f"{ISSUER}/", ISSUER), (f"{TENANT}/", f"{TENANT}/"),
    (f"{TENANT}/", TENANT), (TENANT, f"{TENANT}/"), (f"{TENANT}/", "https://AUTH.other.example:443/tenant-a/")],
    ids=["capital_host", "capital_scheme", "default_port", "default_port_root_slash", "slash_added", "slash_removed",
         "tenant_slash", "tenant_slash_removed", "tenant_slash_added", "tenant_all"])
def test_other_spelling_of_the_issuer_keeps_the_sign_in(
        hermes_home, monkeypatch, saved, now, issuer_recorded, access, configured_client) -> None:
    srv = _older_sign_in(hermes_home, monkeypatch, saved, now=now, access=access, issuer_recorded=issuer_recorded,
                         configured_client=configured_client)
    srv.connect(srv.provider(flow="device"))
    _assert_refreshed_at_its_issuer(srv)


@CLIENTS
@pytest.mark.parametrize("complete", [True, False], ids=["complete", "unusable"])
@pytest.mark.parametrize("now", [
    "https://auth.other.example.new.example/tenant-a", f"{ISSUER}:8443/tenant-a", "http://auth.other.example/tenant-a",
    f"{ISSUER}/Tenant-A", f"{ISSUER}/tenant-b", ISSUER, f"{TENANT}/sub", f"{TENANT}?x=1", "https://user@auth.other.example/tenant-a",
    "https://", "auth.other.example/tenant-a"],
    ids=["host", "port", "scheme", "path_case", "path", "no_path", "longer_path", "query", "user", "no_host", "no_scheme"])
def test_issuer_that_differs_in_more_is_another_one(hermes_home, monkeypatch, now, complete, configured_client) -> None:
    srv = _older_sign_in(hermes_home, monkeypatch, TENANT, now=now, configured_client=configured_client)
    if not complete:
        srv.document = {"token_endpoint": None}
    kept = _storage(srv)._tokens_path().read_bytes()
    with pytest.raises(ConnectionError, match="stored sign-in is kept"):
        srv.connect(srv.provider(flow="device"))
    assert (srv.token_posts, srv.hosts_asked(), _storage(srv)._tokens_path().read_bytes()) == ([], {"mcp.example.com"}, kept)


@pytest.mark.parametrize("listed", [TENANT, f"{TENANT}/"], ids=["without_slash", "with_slash"])
@pytest.mark.parametrize("saved", [TENANT, f"{TENANT}/"], ids=["saved_without", "saved_with"])
def test_server_listed_in_the_other_spelling_keeps_the_configured_client(hermes_home, monkeypatch, saved, listed) -> None:
    srv = _older_sign_in(hermes_home, monkeypatch, saved, now=listed)
    _advertise(srv, monkeypatch, listed)
    srv.connect(srv.provider(flow="device"))
    _assert_refreshed_at_its_issuer(srv)


@pytest.mark.parametrize("now", [TENANT, f"{TENANT}/"], ids=["without_slash", "with_slash"])
def test_configured_client_without_a_recorded_server_is_kept(hermes_home, monkeypatch, now) -> None:
    """Signed in before that record existed: the issuer in the token file says where the client belongs."""
    srv = _older_sign_in(hermes_home, monkeypatch, f"{TENANT}/", now=now)
    _storage(srv)._client_binding_path().unlink()
    srv.connect(srv.provider(flow="device"))
    _assert_refreshed_at_its_issuer(srv)


@pytest.mark.parametrize(("server", "belongs"), [
    (TENANT, True), (f"{TENANT}/", True), (f"{ISSUER}/tenant-b", False), (f"{ISSUER}/Tenant-A", False), (ISSUER, False),
    (f"{ISSUER}:8443/tenant-a", False), ("http://auth.other.example/tenant-a", False), (f"{NEW}/tenant-a", False)])
@pytest.mark.parametrize("bound", [TENANT, f"{TENANT}/"], ids=["bound_without", "bound_with"])
def test_configured_secret_belongs_to_either_spelling_only(hermes_home, bound, server, belongs) -> None:
    from tools.mcp.auth import HermesTokenStorage
    from tools.mcp.auth.coordinator import configured_secret_belongs_at
    storage = HermesTokenStorage("srv")
    storage.bind_configured_client("configured", bound)
    assert configured_secret_belongs_at(storage, "configured", server, label=(True, server)) is belongs
    assert configured_secret_belongs_at(storage, "configured", server) is belongs


def test_refresh_reads_the_same_documents_of_the_mcp_host_as_the_login(hermes_home, monkeypatch) -> None:
    """Without resource metadata both ask for one document; what the host answers elsewhere counts for neither."""
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    handle, read = srv._handle, []

    def only_openid(request):
        if request.url.host == "mcp.example.com" and "/oauth-protected-resource" not in request.url.path:
            if request.url.path.startswith((OAUTH, OIDC)):
                read[-1].append(request.url.path)
                return srv.httpx2.Response(200, json=srv._named_document(NEW, NEW)) if OIDC in request.url.path else srv.httpx2.Response(404)
        return handle(request)

    monkeypatch.setattr(srv, "_handle", only_openid)
    read.append([])
    with pytest.raises(OAuthFlowError, match="No OAuth authorization server metadata found"):
        srv.device_login()
    read.append([])
    srv.connect(srv.provider(flow="device"))
    assert read[0] == read[1] == [OAUTH]
    _assert_refreshed_at_its_issuer(srv)
