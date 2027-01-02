"""Real loopback OAuth 2.1 + PKCE + Device Flow + token storage + refresh + issuer-binding + fence journeys."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.tools.mcp.fixtures import (
    OAuthServerConfig,
    RunningFakeHttpMcpServer,
    RunningFakeOAuthServer,
    reset_mcp_state,
)
from tests.waiting import wait_until
from tools.mcp.auth import (
    HermesTokenStorage,
    RefreshFenceTimeout,
    _start_callback_server,
    acquire_refresh_fence,
    bind_issuer_from_context,
    enforce_refresh_token_issuer,
    entra_issuer_template_matches,
    google_offline_access_params,
    login_device,
    metadata_issued_by_origin,
    release_refresh_fence,
    remove_oauth_tokens,
)
from tools.mcp.auth import flows
from tools.mcp.auth.flows import (
    _is_valid_cimd_url,
    _make_callback_handler,
    _paste_callback_reader,
    _parse_redirect_query,
    force_interactive_oauth,
)
from tools.mcp.auth.coordinator import build_provider_kwargs, get_manager
from tools.mcp.connection import sdk_httpx
from tools.mcp.manager import register_mcp_servers
from tools.mcp.runtime import shutdown_mcp_servers
from tools.registry import registry
from tui_gateway.mcp_oauth_sessions import poll_flow, start_flow

pytest.importorskip("mcp.client.auth.oauth2")
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _drive_browser_authorize(auth_url: str) -> None:
    with httpx.Client(follow_redirects=True, timeout=10.0) as client:
        resp = client.get(auth_url)
        assert resp.status_code == 200


def test_oauth_token_storage_roundtrip_corrupt_recovery_issuer_binding_and_fence(hermes_home) -> None:
    storage = HermesTokenStorage("billing", hermes_home=hermes_home.path)
    ctx = SimpleNamespace(storage=storage, oauth_metadata=SimpleNamespace(issuer="https://as.example"))
    bind_issuer_from_context(ctx)

    tok = OAuthToken(access_token="at-1", token_type="Bearer", expires_in=3600, refresh_token="rt-1")
    asyncio.run(storage.set_tokens(tok))
    asyncio.run(storage.set_client_info(
        OAuthClientInformationFull(
            client_id="cid-1",
            redirect_uris=["http://127.0.0.1:8000/callback"],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
        )
    ))

    fresh = HermesTokenStorage("billing", hermes_home=hermes_home.path)
    loaded = asyncio.run(fresh.get_tokens())
    assert loaded is not None and loaded.access_token == "at-1"
    assert fresh.loaded_issuer == "https://as.example"
    loaded_ci = asyncio.run(fresh.get_client_info())
    assert loaded_ci is not None and loaded_ci.client_id == "cid-1"

    ctx_mismatch = SimpleNamespace(
        storage=fresh,
        oauth_metadata=SimpleNamespace(issuer="https://evil.example"),
        current_tokens=loaded,
    )
    enforce_refresh_token_issuer(ctx_mismatch)
    assert ctx_mismatch.current_tokens.refresh_token is None

    tok_path = storage._tokens_path()

    async def _test_fence() -> None:
        fd = await acquire_refresh_fence(tok_path, timeout=2.0)
        try:
            with pytest.raises(RefreshFenceTimeout):
                await acquire_refresh_fence(tok_path, timeout=0.0)
        finally:
            release_refresh_fence(fd)

    asyncio.run(_test_fence())

    tok_path.write_text("{corrupt-json", encoding="utf-8")
    assert asyncio.run(HermesTokenStorage("billing", hermes_home=hermes_home.path).get_tokens()) is None

    remove_oauth_tokens("billing", hermes_home=hermes_home.path)
    assert asyncio.run(HermesTokenStorage("billing", hermes_home=hermes_home.path).get_tokens()) is None


def test_unreadable_oauth_state_raises_instead_of_reading_as_signed_out(hermes_home) -> None:
    # Reading an existing-but-unreadable file as "absent" made the SDK register a new client over
    # the stored one and ask for a fresh sign-in although the saved grant was fine.
    storage = HermesTokenStorage("billing", hermes_home=hermes_home.path)
    for path, load in ((storage._client_info_path(), storage.get_client_info),
                       (storage._tokens_path(), storage.get_tokens)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()  # exists, but any read fails with an OSError on every OS
        with pytest.raises(OSError):
            asyncio.run(load())
        path.rmdir()
        assert asyncio.run(load()) is None  # a genuinely absent file still reads as absent


def test_unreadable_discovery_cache_falls_back_to_discovery_for_a_valid_grant(hermes_home, monkeypatch) -> None:
    # Only the token and client files fail closed when unreadable. The .meta.json discovery cache is
    # replaceable: a provider loading a valid stored grant re-discovers instead of raising.
    import tools.mcp.auth.storage as storage_mod
    from mcp.shared.auth import OAuthMetadata
    from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, get_manager

    storage = HermesTokenStorage("billing", hermes_home=hermes_home.path)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="at-1", token_type="Bearer", expires_in=3600)))
    storage.save_oauth_metadata(OAuthMetadata.model_validate({
        "issuer": "https://as.example", "authorization_endpoint": "https://as.example/authorize",
        "token_endpoint": "https://as.example/token", "response_types_supported": ["code"]}), server=None)
    meta_path, real_read = storage._meta_path(), storage_mod.read_store_text

    def _read(path):
        if path == meta_path:
            raise PermissionError(13, "Permission denied", str(path))
        return real_read(path)

    monkeypatch.setattr(storage_mod, "read_store_text", _read)
    rediscovered: list[bool] = []

    async def _prefetch(self) -> None:
        rediscovered.append(True)

    monkeypatch.setattr(HermesMCPOAuthProvider, "_prefetch_oauth_metadata", _prefetch)
    provider = get_manager().get_or_build_provider("billing", "https://mcp.example/mcp", {})
    asyncio.run(provider._initialize())
    assert provider.context.current_tokens.access_token == "at-1"
    assert rediscovered == [True]


def test_oauth_callback_server_and_query_parsing() -> None:
    parsed = _parse_redirect_query("code=c1&state=s1&iss=https%3A%2F%2Fas.example")
    assert parsed["code"] == "c1"
    assert parsed["state"] == "s1"
    assert parsed["iss"] == "https://as.example"

    handler_cls, state = _make_callback_handler()
    server = _start_callback_server(0, handler_cls)
    try:
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}/callback"
        t_srv = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_srv.start()

        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{redirect_uri}?code=xyz-99&state=st-1&iss=https://as.example")
            assert r.status_code == 200
        wait_until(lambda: state.get("auth_code") == "xyz-99", timeout=5.0, what="callback auth_code")
        assert state["state"] == "st-1"
        assert state["iss"] == "https://as.example"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("parked", [True, False])
def test_redirect_that_arrives_while_the_browser_opens_signs_in(monkeypatch, parked) -> None:
    """A provider that needs no click redirects before ``webbrowser.open`` has even returned. *parked*: the port
    was reserved for this sign-in; otherwise it is the one saved from an earlier sign-in, used twice in a row."""
    port = flows._reserve_callback_port()
    if not parked:
        flows._reserved_sockets.pop(port).close()
    redirects: list[socket.socket] = []

    def browser(url: str) -> bool:
        conn = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        conn.sendall(b"GET /callback?code=early&state=st-1 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        redirects.append(conn)
        return True

    monkeypatch.setattr(flows, "_can_open_browser", lambda: True)
    monkeypatch.setattr(flows.webbrowser, "open", browser)
    sink: dict = {}

    async def sign_in():
        await flows._make_redirect_handler(port, state_sink=sink)("https://as.example/authorize?state=st-1")
        return await flows._make_callback_waiter(port, timeout=5.0, expected_state=sink)()

    for _ in range(1 if parked else 2):
        with force_interactive_oauth():
            answer = asyncio.run(sign_in())
        assert redirects, "the redirect was refused"
        conn = redirects.pop()
        while conn.recv(4096):  # the server closes first, which leaves its port in TIME_WAIT
            pass
        conn.close()
        assert (answer.code if hasattr(answer, "code") else answer[0]) == "early"


def _callback_status(port: int, query: str) -> int:
    """Send *query* to the login's callback listener, waiting for the listener to come up."""
    answers: list[int] = []

    def answered() -> bool:
        try:
            answers.append(httpx.get(f"http://127.0.0.1:{port}/callback?{query}", timeout=5.0).status_code)
        except httpx.ConnectError:
            return False
        return True

    wait_until(answered, timeout=10.0, what="the callback listener")
    return answers[-1]


@pytest.mark.parametrize("forged", ["error=access_denied&state=forged", "code=evil&state=forged",
                                    "error=access_denied", "code=evil&state=caf%C3%A9"])
def test_cli_login_listener_ignores_foreign_state_until_real_redirect(hermes_home, monkeypatch, forged) -> None:
    """Through the handlers a real login wires up: a redirect carrying another state (stray page, another
    login, missing or non-ASCII value) gets 400 and does not end the flow; its own redirect completes it."""
    monkeypatch.setattr("webbrowser.open", lambda *a, **k: False)
    cfg: dict = {"cimd": False}
    kwargs = build_provider_kwargs(cfg, HermesTokenStorage("probe", hermes_home=hermes_home.path), ssh_proxy_hint=False)

    async def _login():
        with force_interactive_oauth():
            await kwargs["redirect_handler"]("http://as.example/authorize?response_type=code&state=st-real")
            waiter = asyncio.ensure_future(kwargs["callback_handler"]())
            assert await asyncio.to_thread(_callback_status, cfg["_resolved_port"], forged) == 400
            assert not waiter.done()
            assert await asyncio.to_thread(_callback_status, cfg["_resolved_port"], "code=good&state=st-real") == 200
            return await asyncio.wait_for(waiter, timeout=10.0)

    outcome = asyncio.run(_login())
    assert (outcome.code, outcome.state) == ("good", "st-real")


def test_card_sign_in_on_a_pinned_port_ignores_a_foreign_callback(hermes_home) -> None:
    """A Desktop, TUI or chat-card sign-in with ``client_id`` and ``redirect_port`` uses the same listener."""
    port = _pick_free_port()
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        started = start_flow(str(hermes_home.path), "pinned", {
            "url": mcp_srv.url, "auth": "oauth",
            "oauth": {"client_id": oauth_srv.config.client_id, "redirect_port": port}},
            reconnect_live=False, persist_config=False, url_timeout=15.0)
        assert _callback_status(port, "error=access_denied&state=forged") == 400
        _drive_browser_authorize(started["auth_url"])
        status = lambda: poll_flow(started["session_id"], "pinned")["status"]
        wait_until(lambda: status() in ("approved", "error"), timeout=15.0, what="the sign-in's outcome")
        assert status() == "approved"


def _pick_free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_paste_reader_skips_foreign_state_and_takes_matching_line(monkeypatch) -> None:
    lines = "?error=access_denied&state=other\n?code=c-other&state=other\n?code=c-mine&state=mine\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(lines))
    result = {"auth_code": None, "state": None, "error": None, "iss": None}
    _paste_callback_reader(result, threading.Lock(), expected_state="mine")
    assert (result["auth_code"], result["state"], result["error"]) == ("c-mine", "mine", None)


def test_oauth_pkce_full_handshake_and_live_refresh_on_expiry(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url

        started = start_flow(
            str(hermes_home.path),
            "oauth_srv",
            {"url": mcp_srv.url, "auth": "oauth"},
            reconnect_live=False,
            persist_config=False,
            url_timeout=15.0,
        )
        auth_url = started.get("auth_url")
        session_id = started.get("session_id")
        assert auth_url and auth_url.startswith(f"{oauth_srv.issuer}/authorize"), started
        qs = parse_qs(urlsplit(auth_url).query)
        assert qs.get("code_challenge_method") == ["S256"]

        _drive_browser_authorize(auth_url)
        wait_until(
            lambda: poll_flow(session_id, "oauth_srv").get("status") in ("approved", "error"),
            timeout=15.0,
            what="dashboard oauth flow completion",
        )
        final = poll_flow(session_id, "oauth_srv")
        assert final["status"] == "approved", final

        stored = asyncio.run(HermesTokenStorage("oauth_srv", hermes_home=hermes_home.path).get_tokens())
        assert stored is not None and stored.access_token == oauth_srv.config.access_token

        assert register_mcp_servers({"oauth_srv": {"url": mcp_srv.url, "trust": "full", "auth": "oauth"}})
        entry = registry.get_entry("mcp__oauth_srv__read_item")
        assert entry is not None
        out = json.loads(entry.handler({"item_id": "authed"}))
        assert json.loads(out["result"])["item_id"] == "authed"
        assert f"Bearer {oauth_srv.config.access_token}" in mcp_srv.faults.auth_headers_seen

        shutdown_mcp_servers()
        token_file = HermesTokenStorage("oauth_srv", hermes_home=hermes_home.path)._tokens_path()
        payload = json.loads(token_file.read_text(encoding="utf-8"))
        payload["expires_at"] = 1.0
        payload["expires_in"] = 1
        token_file.write_text(json.dumps(payload), encoding="utf-8")

        mcp_srv.faults.require_bearer = oauth_srv.config.refreshed_token
        assert register_mcp_servers({"oauth_srv": {"url": mcp_srv.url, "trust": "full", "auth": "oauth"}})
        entry2 = registry.get_entry("mcp__oauth_srv__read_item")
        assert entry2 is not None
        refreshed_out = json.loads(entry2.handler({"item_id": "after-refresh"}))
        assert json.loads(refreshed_out["result"])["item_id"] == "after-refresh"
        token_posts = [r for r in oauth_srv.config.requests if r["path"] == "/token"]
        assert any(r["body"].get("grant_type") == "refresh_token" for r in token_posts)
        updated = asyncio.run(HermesTokenStorage("oauth_srv", hermes_home=hermes_home.path).get_tokens())
        assert updated is not None and updated.access_token == oauth_srv.config.refreshed_token


def test_sign_in_and_refresh_ask_a_form_encoding_token_endpoint_for_json(hermes_home) -> None:
    """GitHub's endpoints answer form-encoded unless asked for JSON, and only JSON is parsed (#44592)."""
    cfg = OAuthServerConfig(form_encoded_by_default=True)
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(cfg) as oauth_srv:
        cfg.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = cfg.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url

        started = start_flow(str(hermes_home.path), "gh", {"url": mcp_srv.url, "auth": "oauth"},
                             reconnect_live=False, persist_config=False, url_timeout=15.0)
        _drive_browser_authorize(started["auth_url"])
        status = lambda: poll_flow(started["session_id"], "gh")["status"]
        wait_until(lambda: status() in ("approved", "error"), timeout=15.0, what="the sign-in's outcome")
        assert status() == "approved"

        token_file = HermesTokenStorage("gh", hermes_home=hermes_home.path)._tokens_path()
        token_file.write_text(json.dumps({**json.loads(token_file.read_text(encoding="utf-8")),
                                          "expires_at": 1.0, "expires_in": 1}), encoding="utf-8")
        mcp_srv.faults.require_bearer = cfg.refreshed_token
        assert register_mcp_servers({"gh": {"url": mcp_srv.url, "trust": "full", "auth": "oauth"}})
        assert json.loads(token_file.read_text(encoding="utf-8"))["access_token"] == cfg.refreshed_token

        asyncio.run(login_device("gh_device", mcp_srv.url, {}))
        stored = asyncio.run(HermesTokenStorage("gh_device", hermes_home=hermes_home.path).get_tokens())
        assert stored is not None and stored.access_token == cfg.access_token


def test_oauth_device_flow_success_and_error_outcomes(hermes_home) -> None:
    cfg = OAuthServerConfig(device_pending_polls=2)
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(cfg) as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url

        asyncio.run(login_device("dev_srv", mcp_srv.url, {}))
        stored = asyncio.run(HermesTokenStorage("dev_srv", hermes_home=hermes_home.path).get_tokens())
        assert stored is not None and stored.access_token == oauth_srv.config.access_token

    denied_cfg = OAuthServerConfig(device_pending_polls=0, device_final_error="access_denied")
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(denied_cfg) as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = "never"
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        with pytest.raises(Exception):
            asyncio.run(login_device("denied_srv", mcp_srv.url, {}))


def _device_login_scopes(hermes_home, cfg: OAuthServerConfig, configured=None, challenge=None) -> list:
    """Scopes of one device sign-in: each /register and /device/code request in order, then the saved token's."""
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(cfg) as oauth_srv:
        cfg.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = cfg.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        mcp_srv.faults.challenge_scope = challenge
        asyncio.run(login_device("offline_srv", mcp_srv.url, {"scope": configured} if configured else {}))
    # The token response names no scope, so what is saved must be what was sent.
    saved = asyncio.run(HermesTokenStorage("offline_srv", hermes_home=hermes_home.path).get_tokens())
    return [r["body"].get("scope") for r in cfg.requests if r["path"] in ("/register", "/device/code")] + [saved.scope]


@pytest.mark.parametrize(("configured", "challenge", "refresh_grant", "expected"), [
    ("files:read", "tools:call", True, "files:read"),  # the user's own list is never widened
    (None, "tools:call", True, "tools:call offline_access"),  # the challenge beats the resource's own list
    (None, None, True, "mcp:read mcp:write offline_access"),
    (None, None, False, None),
])
def test_device_login_asks_for_offline_access_when_the_server_can_refresh(
        hermes_home, configured, challenge, refresh_grant, expected) -> None:
    cfg = OAuthServerConfig(scopes_supported=["offline_access"], refresh_grant=refresh_grant)
    assert _device_login_scopes(hermes_home, cfg, configured, challenge) == [expected] * 3


@pytest.mark.parametrize(("path", "refused"), [("/register", "offline_access"), ("/device/code", "mcp:write")])
def test_device_login_drops_a_scope_it_added_when_the_server_refuses_it(hermes_home, path, refused) -> None:
    cfg = OAuthServerConfig(scopes_supported=["offline_access"], refused_scopes=((path, refused),))
    scopes = _device_login_scopes(hermes_home, cfg)
    assert scopes[-2:] == [None] * 2 and len(scopes) == 4  # one retry, then the scope really sent is saved

    asked = OAuthServerConfig(scopes_supported=["offline_access"], refused_scopes=((path, "offline_access"),))
    with pytest.raises(RuntimeError, match="HTTP 400"):  # the user's own request: refused once, not rewritten
        _device_login_scopes(hermes_home, asked, "files:read offline_access")
    assert sum(r["path"] == path for r in asked.requests) == 1


def test_oauth_forged_redirect_iss_rejected(hermes_home) -> None:
    bad_iss_cfg = OAuthServerConfig(override_redirect_iss="https://evil.example")
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(bad_iss_cfg) as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = "tok"
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url

        started = start_flow(
            str(hermes_home.path),
            "bad_iss",
            {"url": mcp_srv.url, "auth": "oauth"},
            reconnect_live=False,
            persist_config=False,
            url_timeout=10.0,
        )
        _drive_browser_authorize(started["auth_url"])
        wait_until(
            lambda: poll_flow(started["session_id"], "bad_iss").get("status") in ("approved", "error"),
            timeout=10.0,
            what="forged iss flow rejected",
        )
        assert poll_flow(started["session_id"], "bad_iss")["status"] == "error"


def test_oauth_vendor_helpers_and_cimd_url_validation() -> None:
    assert entra_issuer_template_matches(
        SimpleNamespace(issuer="https://login.microsoftonline.com/{tenantid}/v2.0"),
        "https://login.microsoftonline.com/common/v2.0",
    )
    assert not entra_issuer_template_matches(
        SimpleNamespace(issuer="https://evil.example/{tenantid}/v2.0"),
        "https://login.microsoftonline.com/common/v2.0",
    )
    assert google_offline_access_params(
        SimpleNamespace(oauth_metadata=SimpleNamespace(issuer="https://accounts.google.com"))
    ).get("access_type") == "offline"
    assert google_offline_access_params(
        SimpleNamespace(oauth_metadata=SimpleNamespace(issuer="https://other.example"))
    ) == {}
    assert _is_valid_cimd_url("https://hermes-agent.nousresearch.com/oauth/client.json") is True
    assert _is_valid_cimd_url("http://insecure.example/client.json") is False
    assert metadata_issued_by_origin(
        SimpleNamespace(issuer="https://as.example"),
        "https://as.example/mcp-issuer",
        SimpleNamespace(status_code=200, url="https://as.example/.well-known/oauth-authorization-server/mcp-issuer"),
    )


def test_oauth_resend_without_response_counts_toward_spend_limit(hermes_home, monkeypatch) -> None:
    storage = HermesTokenStorage("metered", hermes_home=hermes_home.path)
    asyncio.run(storage.set_tokens(OAuthToken(access_token="old", token_type="Bearer", expires_in=3600)))
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"metered": {
            "url": srv.url, "auth": "oauth", "trust": "full",
            "tool_costs": {"write_item": 30}, "spend_limit": 50,
        }})
        entry = registry.get_entry("mcp__metered__write_item")
        assert entry is not None
        provider = get_manager().get_or_build_provider("metered", srv.url, {})
        http = sdk_httpx()
        assert provider is not None and http is not None
        send = http.AsyncHTTPTransport.handle_async_request
        attempts = []

        async def lose_resend_response(transport, request):
            response = await send(transport, request)
            if request.method == "POST" and json.loads(request.content).get("method") == "tools/call":
                attempts.append(response.status_code)
                if attempts == [401]:
                    # Another call refreshed the token while this one was in flight.
                    provider.context.current_tokens = OAuthToken(access_token="new", token_type="Bearer", expires_in=3600)
                elif attempts == [401, 200]:
                    await response.aclose()
                    raise http.ReadError("response lost", request=request)
            return response

        monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", lose_resend_response)
        srv.faults.require_bearer = "new"
        assert "error" in json.loads(entry.handler({"item_id": "first"}))
        assert attempts == [401, 200]
        assert srv.faults.call_counts["write_item"] == 1
        second = json.loads(entry.handler({"item_id": "second"}))
        assert "spend limit" in second.get("error", ""), second
        assert srv.faults.call_counts["write_item"] == 1


def test_oauth_concurrent_401_refresh_storm_and_rejected_refresh(hermes_home) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth_srv.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url

        started = start_flow(
            str(hermes_home.path),
            "storm_srv",
            {"url": mcp_srv.url, "auth": "oauth"},
            reconnect_live=False,
            persist_config=False,
            url_timeout=15.0,
        )
        _drive_browser_authorize(started["auth_url"])
        wait_until(
            lambda: poll_flow(started["session_id"], "storm_srv").get("status") in ("approved", "error"),
            timeout=15.0,
            what="storm oauth flow completion",
        )
        assert poll_flow(started["session_id"], "storm_srv")["status"] == "approved"

        assert register_mcp_servers({
            "storm_srv": {
                "url": mcp_srv.url,
                "trust": "full",
                "auth": "oauth",
                "supports_parallel_tool_calls": True,
                "sampling": {"enabled": False},
                "elicitation": {"enabled": False},
            }
        })
        entry = registry.get_entry("mcp__storm_srv__read_item")
        assert entry is not None
        assert json.loads(json.loads(entry.handler({"item_id": "pre"}))["result"])["item_id"] == "pre"

        from tools.mcp.auth.coordinator import get_manager

        provider = get_manager().get_or_build_provider("storm_srv", mcp_srv.url, {})
        assert provider is not None

        all_stale_arrived = threading.Event()
        release_stale_401 = threading.Event()
        mcp_srv.faults.stale_401_rejected = 0
        mcp_srv.faults.hold_stale_401_count = 3
        mcp_srv.faults._stale_401_all_arrived = all_stale_arrived
        mcp_srv.faults._stale_401_release = release_stale_401
        mcp_srv.faults.require_bearer = oauth_srv.config.refreshed_token
        as_meta_before = sum(1 for req in oauth_srv.config.requests if req["path"] == "/.well-known/oauth-authorization-server")

        with ThreadPoolExecutor(max_workers=4) as pool:
            stale_futs = [pool.submit(lambda i=i: json.loads(entry.handler({"item_id": f"s-{i}"}))) for i in range(3)]
            assert all_stale_arrived.wait(timeout=10.0), "3 stale-token requests did not arrive concurrently"
            assert mcp_srv.faults.stale_401_rejected == 3

            provider.context.token_expiry_time = 1.0
            refresher = json.loads(entry.handler({"item_id": "refresher"}))
            assert "result" in refresher, refresher
            assert oauth_srv.config._refresh_count == 1

            release_stale_401.set()
            results = [f.result(timeout=20.0) for f in stale_futs]
        assert all("result" in r for r in results), results
        assert mcp_srv.faults.stale_401_rejected == 3
        assert oauth_srv.config._refresh_count == 1
        assert sum(1 for req in oauth_srv.config.requests if req["path"] == "/.well-known/oauth-authorization-server") == as_meta_before

        mcp_srv.faults.hold_stale_401_count = 0
        mcp_srv.faults._stale_401_all_arrived = None
        mcp_srv.faults._stale_401_release = None
        provider.context.token_expiry_time = 1.0
        oauth_srv.config.reject_refresh = True
        mcp_srv.faults.require_bearer = "never-matches"
        err_res = json.loads(entry.handler({"item_id": "dead-refresh"}))
        assert "error" in err_res

    no_dev_cfg = OAuthServerConfig(advertise_device_endpoint=False)
    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer(no_dev_cfg) as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = "never"
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        with pytest.raises(Exception):
            asyncio.run(login_device("no_dev_srv", mcp_srv.url, {}))


def test_corrupt_token_files_fail_closed_without_crashing_reads(hermes_home) -> None:
    """Corrupt expiry bookkeeping or a non-object token file must never escape
    ``get_tokens`` or the state-mutation helpers.

    A corrupt ``expires_at`` clamps to ``expires_in=0`` (the past-due marker)
    so the stored refresh token drives a refresh instead of the grant being
    discarded; a corrupt ``expires_in`` still fails validation as corrupt.
    """
    storage = HermesTokenStorage("srv", hermes_home=hermes_home.path)
    path = storage._tokens_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    for expires_at in ("soon", {"x": 1}, [1], float("nan"), float("inf"), 1e400):
        path.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "expires_at": expires_at}))
        reloaded = asyncio.run(HermesTokenStorage("srv", hermes_home=hermes_home.path).get_tokens())
        assert reloaded is not None, expires_at
        assert reloaded.expires_in == 0, expires_at
        assert reloaded.refresh_token == "r", expires_at

    for expires_in in ("x", 1e400, float("inf")):
        path.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "expires_in": expires_in}))
        assert asyncio.run(HermesTokenStorage("srv", hermes_home=hermes_home.path).get_tokens()) is None, expires_in

    path.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "expires_at": time.time() + 3600}))
    reloaded = asyncio.run(HermesTokenStorage("srv", hermes_home=hermes_home.path).get_tokens())
    assert reloaded is not None and 3500 < reloaded.expires_in <= 3600

    from tools.mcp.auth.storage import _read_json

    for raw in (b"[1]", b'"x"', b"5", b"\xff\xfe{}"):
        path.write_bytes(raw)
        fresh = HermesTokenStorage("srv", hermes_home=hermes_home.path)
        assert asyncio.run(fresh.get_tokens()) is None, raw
        assert _read_json(path) is None, raw
        tokens = SimpleNamespace(access_token="a", refresh_token=None)
        fresh.stamp_issuer("https://issuer.example", tokens)
        fresh.strip_refresh_token(tokens)

    path.unlink(missing_ok=True)
    asyncio.run(HermesTokenStorage("srv", hermes_home=hermes_home.path).set_tokens(
        OAuthToken(access_token="a", token_type="Bearer", expires_in=10**400, refresh_token="r")))
    assert json.loads(path.read_text())["access_token"] == "a"


def test_device_flow_positive_seconds_rejects_corrupt_values_with_runtime_error() -> None:
    """Server-supplied interval/expiry fields: a non-numeric value must raise the
    intended RuntimeError, not a raw TypeError/ValueError from ``float()``."""
    from tools.mcp.auth.flows import _positive_seconds

    for bad in ("x", {"a": 1}, [1], None, 10**400):
        with pytest.raises(RuntimeError, match="invalid interval"):
            _positive_seconds(bad, "interval")
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="invalid expires_in"):
            _positive_seconds(bad, "expires_in")
    assert _positive_seconds("5", "interval") == 5.0
