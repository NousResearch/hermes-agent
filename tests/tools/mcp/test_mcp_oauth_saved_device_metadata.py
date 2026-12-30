"""Metadata saved by a device login on a server without protected-resource metadata follows the rule of a new
login. Every test signs in with the real ``login_device`` (or browser flow) and refreshes with the real provider."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tests.tools.mcp.fixtures.moving_auth_server import NamedIssuerServer
from tools.mcp.auth import HermesTokenStorage

pytest.importorskip("mcp.client.auth.oauth2")

HOST, ISSUER, ELSEWHERE = "https://mcp.example.com", NamedIssuerServer.ISSUER, "https://api.third.example"
NOT_PUBLISHED = rf"The sign-in server {ISSUER} does not publish .* The stored sign-in is kept and not refreshed; the server's operator"
OAUTH, OIDC = "/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"
NEW = "https://auth.new.example"
OTHER_PLACES = pytest.mark.parametrize("place", [ELSEWHERE, f"{HOST}/as"], ids=["third_host", "mcp_host"])
CLIENTS = pytest.mark.parametrize("configured_client", [True, False], ids=["configured_client", "registered_client"])


class _Server(NamedIssuerServer):
    def _configured_oauth(self) -> dict:
        # The five fixed callback ports of the client-metadata flow are shared by every process here.
        return {"cimd": False, **super()._configured_oauth()}


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _storage(srv) -> HermesTokenStorage:
    return HermesTokenStorage(srv.name)


def _saved(srv) -> dict:
    return json.loads(_storage(srv)._meta_path().read_text())


def _save_as_an_older_login(srv, **changes) -> None:
    """What a device login saved before it recorded who served the document: whatever the MCP host listed."""
    data = {**_saved(srv), "hermes_server": None, "issuer": srv.issuer, **changes}
    data.pop("hermes_served_from")
    _storage(srv)._meta_path().write_text(json.dumps(data))
    tokens = _storage(srv)._tokens_path()
    tokens.write_text(json.dumps({**json.loads(tokens.read_text()), "hermes_issuer": srv.issuer}))


def _endpoints(place: str) -> dict:
    return {f"{name}_endpoint": f"{place}/{path}" for name, path in (
        ("authorization", "authorize"), ("token", "token"), ("registration", "register"), ("device_authorization", "device"))}


def _signed_in_before(hermes_home, monkeypatch, place: str, *, configured_client: bool = True, issuer: str = ISSUER, **server):
    """An older device login at *issuer* that saved endpoints at *place*, where the MCP host still lists them."""
    srv = _Server(hermes_home, monkeypatch, endpoints=place, issuer=issuer, **server)
    srv.configured_client = configured_client
    srv.device_login()
    _save_as_an_older_login(srv, **_endpoints(place))
    srv.expire_tokens()
    srv.token_posts, srv.grants, srv.requests = [], [], []
    return srv


def _answers(srv, monkeypatch, answers: dict) -> list:
    """Metadata requests to a host in *answers* get that status, body, redirect target or network error (None).
    Returns the list that every metadata request is added to."""
    handle, asked = srv._handle, []

    def answering(request):
        if "/.well-known/" not in request.url.path:
            return handle(request)
        asked.append(request)
        if request.url.host not in answers or "/oauth-protected-resource" in request.url.path:
            return handle(request)
        srv.requests.append((request.url.host, request.url.path))
        answer = answers[request.url.host]
        if answer is None:
            raise srv.httpx2.ConnectError("network unreachable")
        if isinstance(answer, str):
            return srv.httpx2.Response(302, headers={"Location": answer})
        return srv.httpx2.Response(answer) if isinstance(answer, int) else srv.httpx2.Response(200, json=answer)

    monkeypatch.setattr(srv, "_handle", answering)
    return asked


def _advertise(srv, monkeypatch, *servers: str) -> None:
    handle = srv._handle

    def advertising(request):
        if "/oauth-protected-resource" in request.url.path:
            return srv.httpx2.Response(200, json={"resource": srv.MCP_URL, "authorization_servers": list(servers)})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", advertising)


def _failed_login(srv, hermes_home, capsys, *, flow: str | None = "device", action: str = "login") -> str:
    from hermes_cli.mcp_config import mcp_command
    (hermes_home.path / "config.yaml").write_text(json.dumps(
        {"mcp_servers": {"srv": {"url": srv.MCP_URL, "auth": "oauth", "oauth": srv._configured_oauth()}}}))
    kept = _storage(srv)._tokens_path().read_bytes()
    every = action == "reauth"
    assert mcp_command(argparse.Namespace(mcp_action=action, name=None if every else "srv", flow=flow, all=every)) == 1
    assert _storage(srv)._tokens_path().read_bytes() == kept
    printed = capsys.readouterr().out
    assert "Your previous sign-in to srv is still saved." in printed
    return printed


def _discovery(srv) -> list:
    return [(host, path) for host, path in srv.requests if "/.well-known/" in path]


def _refreshes_without_discovery(srv, server: str, *, starts: int = 2, flow: str = "device") -> None:
    for _start in range(starts):
        srv.expire_tokens()
        srv.requests, srv.token_posts, srv.grants = [], [], []
        srv.connect(srv.provider(flow=flow))
        assert (srv.grants, [post[0] for post in srv.token_posts], _discovery(srv)) == (["refresh_token"], [server], [])


@CLIENTS
@OTHER_PLACES
def test_older_file_with_endpoints_elsewhere_recovers_from_the_issuers_own_document(
        hermes_home, monkeypatch, place, configured_client) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, place, configured_client=configured_client)
    srv.connect(srv.provider(flow="device"))
    assert srv.grants == ["refresh_token"]
    assert [post[0] for post in srv.token_posts] == [ISSUER]
    assert "api.third.example" not in srv.hosts_asked() and ("mcp.example.com", "/as/token") not in srv.requests
    assert (_saved(srv)["hermes_server"], _saved(srv)["hermes_served_from"]) == (ISSUER, ISSUER)
    _refreshes_without_discovery(srv, ISSUER)


@CLIENTS
@OTHER_PLACES
def test_sign_in_is_kept_while_the_issuer_publishes_nothing(hermes_home, monkeypatch, place, configured_client) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, place, configured_client=configured_client)
    kept, held = _storage(srv)._tokens_path().read_bytes(), srv.provider()
    srv.issuer_publishes = False
    for provider in (held, held, srv.provider(flow="device")):
        with pytest.raises(ConnectionError, match=NOT_PUBLISHED):
            srv.connect(provider)
    assert (srv.token_posts, _storage(srv)._tokens_path().read_bytes()) == ([], kept)
    assert "api.third.example" not in srv.hosts_asked()

    srv.issuer_publishes = True
    srv.connect(held)
    assert (srv.grants, srv.token_posts[0][0]) == (["refresh_token"], ISSUER)


@CLIENTS
@pytest.mark.parametrize("issuer_publishes", [True, False], ids=["issuer_publishes", "issuer_publishes_nothing"])
def test_file_that_records_no_server_follows_the_same_rule(
        hermes_home, monkeypatch, issuer_publishes, configured_client) -> None:
    """A device login from before the server was recorded: issuer on another host, endpoints on the MCP host."""
    srv = _signed_in_before(hermes_home, monkeypatch, HOST, configured_client=configured_client)
    data = _saved(srv)
    del data["hermes_server"]
    _storage(srv)._meta_path().write_text(json.dumps(data))
    kept, srv.issuer_publishes = _storage(srv)._tokens_path().read_bytes(), issuer_publishes
    if issuer_publishes:
        srv.connect(srv.provider(flow="device"))
        assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [ISSUER])
        _refreshes_without_discovery(srv, ISSUER)
    else:
        with pytest.raises(ConnectionError, match=NOT_PUBLISHED):
            srv.connect(srv.provider(flow="device"))
        assert (srv.token_posts, _storage(srv)._tokens_path().read_bytes()) == ([], kept)


TEMPORARY = pytest.mark.parametrize("answer", [
    None, 503, 429, 403, 408, f"{ISSUER}{OAUTH}", f"{ELSEWHERE}{OAUTH}"],
    ids=["network", "503", "429", "403", "408", "endless_redirect", "redirect_to_another_host"])


@TEMPORARY
@pytest.mark.parametrize("advertised", [False, True], ids=["no_resource_metadata", "issuer_advertised"])
def test_issuer_that_cannot_be_asked_right_now_is_called_temporary(hermes_home, monkeypatch, advertised, answer) -> None:
    """The document behind a redirect to another host names the issuer, and is not the issuer's."""
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    if advertised:
        _advertise(srv, monkeypatch, ISSUER)
    answers = {"auth.other.example": answer, "api.third.example": srv._named_document(ELSEWHERE, ISSUER)}
    _answers(srv, monkeypatch, answers)
    held = srv.provider()
    for answers["auth.other.example"], message in (
            (answer, "temporarily unavailable.* mcp login srv --flow device$"), (404, NOT_PUBLISHED), (410, NOT_PUBLISHED),
            ({"issuer": ISSUER}, NOT_PUBLISHED)):
        with pytest.raises(ConnectionError, match=message):
            srv.connect(held)
    assert srv.token_posts == [] and "api.third.example" not in srv.hosts_asked()


@TEMPORARY
@pytest.mark.parametrize("advertised", [False, True], ids=["no_resource_metadata", "issuer_advertised"])
def test_login_names_the_operator_only_after_a_definite_answer(hermes_home, monkeypatch, capsys, advertised, answer) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    if advertised:
        _advertise(srv, monkeypatch, ISSUER)
    answers = {"auth.other.example": answer}
    _answers(srv, monkeypatch, answers)
    printed = _failed_login(srv, hermes_home, capsys)
    assert "does not publish" not in printed and "hermes mcp login srv --flow device`" in printed
    for answers["auth.other.example"] in (404, 410, {"issuer": ISSUER}):
        printed = _failed_login(srv, hermes_home, capsys)
        assert f"The sign-in server {ISSUER} does not publish its details" in printed and "mcp login srv --flow" not in printed
    assert srv.token_posts == [] and "api.third.example" not in srv.hosts_asked()


@pytest.mark.parametrize("login", [True, False], ids=["login", "refresh"])
@pytest.mark.parametrize("advertised", [False, True], ids=["no_resource_metadata", "issuer_advertised"])
def test_issuer_may_redirect_on_its_own_host_and_sees_hermes(hermes_home, monkeypatch, advertised, login) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    if advertised:
        _advertise(srv, monkeypatch, ISSUER)
    handle, asked = srv._handle, []

    def redirecting(request):
        if request.url.host == "auth.other.example" and "/.well-known/" in request.url.path:
            asked.append(request)
            if "moved" not in request.url.query.decode():
                return srv.httpx2.Response(308, headers={"Location": f"{request.url.path}?moved"})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", redirecting)
    srv.device_login() if login else srv.connect(srv.provider(flow="device"))
    assert {post[0] for post in srv.token_posts} == {ISSUER} and _saved(srv)["hermes_served_from"] == ISSUER
    assert asked and all(request.headers["user-agent"].startswith("Hermes-Agent/") for request in asked)
    assert all(request.extensions["timeout"]["read"] == 10 for request in asked)
    _refreshes_without_discovery(srv, ISSUER)


@CLIENTS
@pytest.mark.parametrize("changes", [
    {"device_authorization_endpoint": None}, {"grant_types_supported": ["authorization_code", "refresh_token"]},
    {"device_authorization_endpoint": None, "authorization_endpoint": None}],
    ids=["no_device_endpoint", "no_device_grant", "token_endpoint_only"])
def test_refresh_needs_no_device_login_from_the_issuer(hermes_home, monkeypatch, changes, configured_client) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, configured_client=configured_client)
    srv.issuer_answers = dict.fromkeys((OAUTH, OIDC), changes)
    srv.connect(srv.provider(flow="device"))
    assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [ISSUER])
    _refreshes_without_discovery(srv, ISSUER)


@CLIENTS
@pytest.mark.parametrize("issuer_recorded", [True, False], ids=["issuer_recorded", "issuer_not_recorded"])
@pytest.mark.parametrize("host_answers", [
    404, 503, None, {"error": "none"}, {"issuer": ISSUER},
    {**NamedIssuerServer._named_document(ELSEWHERE, ISSUER), "device_authorization_endpoint": None}],
    ids=["404", "503", "network", "no_document", "unusable_document", "no_device_endpoint"])
def test_issuer_of_the_sign_in_is_asked_when_the_mcp_host_does_not_help(
        hermes_home, monkeypatch, host_answers, issuer_recorded, configured_client) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, configured_client=configured_client)
    if not issuer_recorded:
        path = _storage(srv)._tokens_path()
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "hermes_issuer"}))
    kept, answers = _storage(srv)._tokens_path().read_bytes(), {"mcp.example.com": host_answers, "auth.other.example": 404}
    asked = _answers(srv, monkeypatch, answers)
    held = srv.provider(flow="device")
    with pytest.raises(ConnectionError, match=NOT_PUBLISHED):
        srv.connect(held)
    assert (srv.token_posts, _storage(srv)._tokens_path().read_bytes()) == ([], kept)
    del answers["auth.other.example"]
    srv.connect(held)
    assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [ISSUER])
    at_issuer = [request for request in asked if request.url.host == "auth.other.example"]
    assert all((request.method, request.content) == ("GET", b"") and not {"authorization", "cookie"} & set(request.headers)
               for request in at_issuer) and at_issuer
    _refreshes_without_discovery(srv, ISSUER)


@pytest.mark.parametrize("document", [{"issuer": NEW}, NamedIssuerServer._named_document(NEW, NEW)], ids=["unusable", "complete"])
def test_issuer_is_not_asked_when_the_mcp_host_names_another(hermes_home, monkeypatch, document) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    asked = _answers(srv, monkeypatch, {"mcp.example.com": document})
    with pytest.raises(ConnectionError, match="stored sign-in is kept"):
        srv.connect(srv.provider(flow="device"))
    assert srv.token_posts == [] and {request.url.host for request in asked} == {"mcp.example.com"}


@pytest.mark.parametrize("changes", [
    {"device_authorization_endpoint": None}, {"grant_types_supported": ["authorization_code", "refresh_token"]}],
    ids=["no_device_endpoint", "no_device_grant"])
def test_login_the_issuer_does_not_offer_leaves_the_sign_in_refreshable(hermes_home, monkeypatch, capsys, changes) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    srv.issuer_answers = dict.fromkeys((OAUTH, OIDC), changes)
    printed = _failed_login(srv, hermes_home, capsys)
    assert "Server does not advertise" in printed and f"the next use tries to refresh it with the details that {ISSUER} publishes" in printed
    assert "does not publish" not in printed and "To replace it" not in printed
    srv.connect(srv.provider(flow="device"))
    assert srv.grants == ["refresh_token"]


@pytest.mark.parametrize("action", ["login", "reauth"])
@pytest.mark.parametrize("advertised", [(NEW,), (NEW, ISSUER)], ids=["another_server", "both_servers"])
def test_advice_is_about_the_server_of_the_saved_sign_in(hermes_home, monkeypatch, capsys, advertised, action) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    _advertise(srv, monkeypatch, *advertised)
    _answers(srv, monkeypatch, {"auth.new.example": 404, "auth.other.example": 404})
    printed = " ".join(_failed_login(srv, hermes_home, capsys, flow="device", action=action).split())
    with pytest.raises(ConnectionError) as refused:
        srv.connect(srv.provider(flow="device"))
    for text in (printed, str(refused.value)):
        assert "mcp login srv --flow" not in text and f"The sign-in server {NEW}" not in text
        if ISSUER in advertised:
            assert f"The sign-in server {ISSUER} does not publish" in text and "A new sign-in" not in text
        else:
            assert f"once the details of {ISSUER} are confirmed. A new sign-in has to wait until {NEW} publishes its details." in text
    assert srv.token_posts == []


@pytest.mark.parametrize("tenant", [False, True], ids=["issuer", "tenant_whose_document_names_its_origin"])
@pytest.mark.parametrize("failure", ["http_503", "cancelled"])
def test_refresh_that_fails_after_the_discovery_is_tried_again(hermes_home, monkeypatch, failure, tenant) -> None:
    """As in Hermes, a provider the manager owns reads the token file again after any change to it."""
    from tools.mcp.auth.coordinator import _ProviderEntry, get_manager
    issuer = f"{ISSUER}/tenant-a" if tenant else ISSUER
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, issuer=issuer)
    srv.issued_by_origin = tenant
    path = _storage(srv)._tokens_path()
    path.write_text(json.dumps({**json.loads(path.read_text()), "access_token": "refused", "expires_in": 3600,
                                "expires_at": time.time() + 3600}))
    held, manager, handle, failures = srv.provider(flow="device"), get_manager(), srv._handle, [failure]
    manager._entries[manager._key(srv.name)] = _ProviderEntry(
        server_url=srv.MCP_URL, oauth_config=srv._configured_oauth(), provider=held)

    def fails_once(request):
        if request.url.path.endswith("/token") and failures:
            if failures.pop() == "cancelled":
                raise asyncio.CancelledError
            return srv.httpx2.Response(503)
        if request.url.path == "/mcp" and request.headers.get("authorization") == "Bearer refused":
            return srv.httpx2.Response(401)
        return handle(request)

    monkeypatch.setattr(srv, "_handle", fails_once)
    before = path.stat()
    with pytest.raises(asyncio.CancelledError if failure == "cancelled" else ConnectionError):
        srv.connect(held)
    after = path.stat()
    assert ((before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)) is not tenant  # written only to rename
    held._hermes_refresh_wait = (None, 0.0)  # the pause after a 503 is over
    srv.connect(held)
    assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [issuer])


@CLIENTS
@pytest.mark.parametrize("server_recorded", [True, False], ids=["server_recorded", "server_not_recorded"])
@pytest.mark.parametrize("new_refresh_token", [True, False], ids=["refresh_token", "no_refresh_token"])
@pytest.mark.parametrize("during", [True, False], ids=["during_discovery", "evicted_provider"])
@pytest.mark.parametrize("published", [True, False], ids=["resource_metadata", "no_resource_metadata"])
def test_device_login_elsewhere_is_used_by_a_provider_with_the_older_one(
        hermes_home, monkeypatch, published, during, new_refresh_token, server_recorded, configured_client) -> None:
    """The provider read the older sign-in; its refresh token stays with the server that issued it."""
    new, left = "https://auth.new.example", []
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, configured_client=configured_client)
    if not server_recorded:
        data = _saved(srv)
        del data["hermes_server"]
        _storage(srv)._meta_path().write_text(json.dumps(data))
    held, handle, refreshes = srv.provider(flow="device"), srv._handle, []
    asyncio.run(held._initialize())

    def login() -> None:
        def sign_in() -> None:
            srv.issuer = srv.endpoints = new
            srv.refresh_tokens = new_refresh_token
            srv.device_login()
            left.append(_storage(srv).snapshot())

        thread = threading.Thread(target=sign_in)
        thread.start()
        thread.join()

    def replaced_meanwhile(request):
        if not left and threading.current_thread() is threading.main_thread():
            login()
        if b"grant_type=refresh_token" in request.content:
            refreshes.append(str(request.url))
        if published and srv.issuer == new and "/oauth-protected-resource" in request.url.path:
            return srv.httpx2.Response(200, json={"resource": srv.MCP_URL, "authorization_servers": [new]})
        if request.url.path == "/mcp" and request.headers.get("authorization") == f"Bearer at-{new}":
            return srv.httpx2.Response(200, json={"ok": True})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", replaced_meanwhile)
    if not during:
        login()
    srv.connect(held)
    assert refreshes == [], f"sent to {' '.join(refreshes)}"
    assert _storage(srv).snapshot() == left[0]


def test_renamed_issuer_applies_only_to_the_sign_in_it_was_read_for(hermes_home) -> None:
    from mcp.shared.auth import OAuthToken
    tenant, storage, other = f"{ISSUER}/tenant-a", HermesTokenStorage("srv"), HermesTokenStorage("srv")
    storage.bind_issuer(tenant)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at-old", refresh_token="rt-old")))
    held = asyncio.run(storage.get_tokens())
    other.bind_issuer(ISSUER)
    asyncio.run(other.set_tokens(OAuthToken(access_token="at-new")))
    before = storage.snapshot()
    storage.stamp_issuer(ISSUER, held, renamed_from=tenant)
    assert (storage.loaded_issuer, storage.snapshot()) == (tenant, before)


def test_grant_that_records_no_issuer_belongs_to_the_one_in_the_file(hermes_home, monkeypatch) -> None:
    """The MCP server publishes resource metadata by now, and it names another sign-in server."""
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE, configured_client=False)
    for path, key in ((_storage(srv)._tokens_path(), "hermes_issuer"), (_storage(srv)._client_info_path(), "issuer")):
        path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != key}))
    handle = srv._handle

    def names_another_server(request):
        if "/oauth-protected-resource" in request.url.path:
            return srv.httpx2.Response(200, json={"resource": srv.MCP_URL, "authorization_servers": ["https://auth.new.example"]})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", names_another_server)
    srv.connect(srv.provider())
    assert (srv.grants, [post[1] for post in srv.token_posts]) == (["authorization_code"], ["dcr-auth.new.example"])


def test_failed_device_login_says_the_issuer_publishes_nothing(hermes_home, monkeypatch, capsys) -> None:
    from hermes_cli.mcp_config import mcp_command
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    (hermes_home.path / "config.yaml").write_text(json.dumps(
        {"mcp_servers": {"srv": {"url": srv.MCP_URL, "auth": "oauth", "oauth": srv._configured_oauth()}}}))
    printed = []
    for srv.issuer_answers in ({}, {OAUTH: 503}):
        srv.issuer_publishes = False
        assert mcp_command(argparse.Namespace(mcp_action="login", name="srv", flow="device", all=False)) == 1
        printed.append(capsys.readouterr().out)
    assert all("Your previous sign-in to srv is still saved." in text for text in printed)
    assert f"The sign-in server {ISSUER} does not publish its details" in printed[0] and "--flow device" not in printed[0]
    assert "does not publish" not in printed[1] and "hermes mcp login srv --flow device`" in printed[1]


def test_grant_stays_with_its_issuer_when_the_mcp_host_names_another(hermes_home, monkeypatch) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    kept = _storage(srv)._tokens_path().read_bytes()
    srv.issuer = srv.endpoints = "https://auth.new.example"
    with pytest.raises(ConnectionError, match="stored sign-in is kept"):
        srv.connect(srv.provider(flow="device"))
    assert (srv.token_posts, _storage(srv)._tokens_path().read_bytes()) == ([], kept)


@pytest.mark.parametrize("listed", [[ISSUER], ["https://auth.new.example", ISSUER]], ids=["only_one", "second_of_two"])
def test_server_that_now_publishes_resource_metadata_is_asked_for_the_grants_issuer(hermes_home, monkeypatch, listed) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, ELSEWHERE)
    handle = srv._handle

    def with_resource_metadata(request):
        if "/oauth-protected-resource" in request.url.path:
            return srv.httpx2.Response(200, json={"resource": srv.MCP_URL, "authorization_servers": listed})
        return handle(request)

    monkeypatch.setattr(srv, "_handle", with_resource_metadata)
    srv.connect(srv.provider(flow="device"))
    assert (srv.grants, [post[0] for post in srv.token_posts]) == (["refresh_token"], [ISSUER])


@pytest.mark.parametrize("issuer, issued_by_origin", [(ISSUER, False), (f"{ISSUER}/tenant-a", True)],
                         ids=["issuer", "tenant_whose_document_names_its_origin"])
def test_issuer_with_its_token_endpoint_on_a_third_host_is_discovered_once(
        hermes_home, monkeypatch, issuer, issued_by_origin) -> None:
    """As Google's: the token host differs from the issuer, whose own document lists it."""
    path = issuer.removeprefix(ISSUER)
    srv = _Server(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer=issuer,
                            issuer_answers={f"{OAUTH}{path}": {"token_endpoint": f"{ELSEWHERE}/token"}})
    srv.issued_by_origin = issued_by_origin
    srv.device_login()
    _save_as_an_older_login(srv, **_endpoints(ELSEWHERE))
    srv.expire_tokens()
    srv.requests, srv.grants = [], []
    refuse, answer = [True], srv._handle

    def token_endpoint_down_once(request):
        if request.url.path == "/token" and refuse:
            refuse.clear()
            return srv.httpx2.Response(503)
        return answer(request)

    monkeypatch.setattr(srv, "_handle", token_endpoint_down_once)
    with pytest.raises(ConnectionError, match="refresh temporarily unavailable"):
        srv.connect(srv.provider(flow="device"))
    assert srv.well_known_asked("auth.other.example") == [f"{OAUTH}{path}"]
    _refreshes_without_discovery(srv, ELSEWHERE)


@pytest.mark.parametrize("server", [
    pytest.param({"endpoints": HOST, "issuer": HOST}, id="mcp_host"),
    pytest.param({"endpoints": ELSEWHERE, "issuer": HOST}, id="mcp_host_with_endpoints_on_a_third_host"),
    pytest.param({"endpoints": ISSUER}, id="issuer_elsewhere_with_its_own_endpoints"),
    pytest.param({"endpoints": ISSUER, "document": {"authorization_endpoint": f"{ELSEWHERE}/authorize"}}, id="separate_browser_host"),
    pytest.param({"endpoints": ELSEWHERE, "issuer_answers": {OAUTH: {"token_endpoint": f"{ELSEWHERE}/token"}}},
                 id="issuers_document_with_a_third_host")])
def test_every_shape_a_device_login_saves_needs_no_discovery(hermes_home, monkeypatch, server) -> None:
    srv = _Server(hermes_home, monkeypatch, **server)
    srv.device_login()
    _refreshes_without_discovery(srv, _saved(srv)["token_endpoint"].removesuffix("/token"))


@pytest.mark.parametrize("place", [HOST, ISSUER], ids=["mcp_host", "issuer_elsewhere"])
def test_older_file_with_the_issuers_own_endpoints_needs_no_discovery(hermes_home, monkeypatch, place) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, place, issuer=place)
    _refreshes_without_discovery(srv, place)


def test_browser_login_records_the_host_for_a_configured_client(hermes_home, monkeypatch) -> None:
    """The MCP host is its own issuer and lists endpoints elsewhere; the next start needs no discovery."""
    srv = _Server(hermes_home, monkeypatch, endpoints=ELSEWHERE, issuer=HOST)
    provider = srv.provider()
    sign_in = provider.context.callback_handler

    async def without_iss():  # optional in a redirect, and not what this is about
        return (await sign_in()).model_copy(update={"iss": None})

    provider.context.callback_handler = without_iss
    srv.connect(provider)
    assert _saved(srv)["hermes_served_from"] == HOST
    _refreshes_without_discovery(srv, ELSEWHERE, flow="browser")


@OTHER_PLACES
def test_new_device_login_replaces_the_older_file(hermes_home, monkeypatch, place) -> None:
    srv = _signed_in_before(hermes_home, monkeypatch, place)
    srv.device_login()
    assert {post[0] for post in srv.token_posts} == {ISSUER}
    _refreshes_without_discovery(srv, ISSUER)
