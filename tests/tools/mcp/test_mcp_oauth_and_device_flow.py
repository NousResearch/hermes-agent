"""Real loopback OAuth 2.1 + PKCE + Device Flow + token storage + refresh + issuer-binding + fence journeys."""

from __future__ import annotations

import asyncio
import json
import threading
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
    MCPOAuthManager,
    RefreshFenceTimeout,
    _start_callback_server,
    acquire_refresh_fence,
    apply_oauth_provider_defaults,
    bind_issuer_from_context,
    cimd_provider_kwargs,
    enforce_refresh_token_issuer,
    entra_issuer_template_matches,
    google_offline_access_params,
    humanize_oauth_registration_error,
    login_device,
    metadata_issued_by_origin,
    prepare_oauth_config,
    release_refresh_fence,
    remove_oauth_tokens,
)
from tools.mcp.auth.flows import (
    OAuthNonInteractiveError,
    _is_valid_cimd_url,
    _make_callback_handler,
    _parse_redirect_query,
    _pick_cimd_port,
)
from tools.mcp.manager import register_mcp_servers
from tools.mcp.runtime import shutdown_mcp_servers
from tools.registry import registry
from tui_gateway.mcp_oauth_sessions import cancel_flow, poll_flow, start_flow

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
        "token_endpoint": "https://as.example/token", "response_types_supported": ["code"]}))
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


class _MovingAuthServer:
    """One MCP resource whose protected-resource metadata names ``current`` (None: no PRM, the resource
    origin is its own authorization server), every authorization server reachable, and every ``/token``
    POST logged as ``(origin, client_id, carried the configured secret)``. Drives the real provider and
    the real SDK flow over a mock transport; discovery prefetch goes through the same transport."""

    MCP_URL, SECRET = "https://mcp.example.com/mcp", "s3cret-configured"

    def __init__(self, hermes_home, monkeypatch, name: str = "srv") -> None:
        import httpx2

        self.httpx2, self.home, self.name = httpx2, hermes_home, name
        self.current: str | None = "https://as1.example.com"
        self.serve_metadata = True
        self.issuer_path = ""  # appended to the metadata issuer: a path-scoped issuer
        self.issued_by_origin = False  # a path-scoped server whose metadata names its origin as the issuer
        self.registered_client_id: str | None = None  # what dynamic registration hands out, if not dcr-<host>
        self.configured_secret: str | None = self.SECRET  # None: a public configured client
        self.refresh_tokens = False  # token responses carry a refresh token
        self.metadata_issuer: str | None = None  # the issuer every metadata document claims, if not its own
        self.discovery_down = False  # every well-known fetch fails at the network
        self.configured_client = True  # False: no oauth.client_id, the client registers dynamically
        self.discovery_fetches = 0  # well-known fetches attempted, failed ones included
        self.token_posts: list[tuple[str, str, bool]] = []
        self.grants: list[str] = []  # grant_type of each /token POST, in order
        mock = SimpleNamespace(AsyncClient=lambda **kw: httpx2.AsyncClient(transport=self._transport(), **kw),
                               HTTPError=httpx2.HTTPError, Request=httpx2.Request,
                               TimeoutException=httpx2.TimeoutException)
        monkeypatch.setattr("tools.mcp.connection.sdk_httpx", lambda: mock)

    def _transport(self):
        return self.httpx2.MockTransport(self._handle)

    def _handle(self, request):
        response, url = self.httpx2.Response, urlsplit(str(request.url))
        origin = f"{url.scheme}://{url.netloc}"
        if origin == "https://mcp.example.com" and url.path.startswith("/.well-known/oauth-protected-resource"):
            if self.current is None:
                return response(404)
            return response(200, json={"resource": self.MCP_URL, "authorization_servers": [self.current]})
        if url.path == "/mcp":
            if request.headers.get("authorization") == f"Bearer at-{(self.current or origin).rstrip('/')}":
                return response(200, json={"ok": True})
            prm = "https://mcp.example.com/.well-known/oauth-protected-resource/mcp"
            return response(401, headers={"WWW-Authenticate": f'Bearer resource_metadata="{prm}"'})
        if url.path.startswith("/.well-known/"):
            self.discovery_fetches += 1
            if self.discovery_down:
                raise self.httpx2.ConnectError("network unreachable")
        if url.path.startswith("/.well-known/"):
            if not self.serve_metadata and origin == "https://mcp.example.com":
                return response(404)
            tail = url.path.partition("/.well-known/oauth-authorization-server")[2]  # a path-scoped server
            server = f"{origin}{tail}"
            return response(200, json={
                "issuer": self.metadata_issuer or (origin if self.issued_by_origin else f"{server}{self.issuer_path}"),
                "authorization_endpoint": f"{server}/authorize",
                "token_endpoint": f"{server}/token", "device_authorization_endpoint": f"{server}/device",
                "registration_endpoint": f"{server}/register", "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"]})
        server, _, endpoint = f"{origin}{url.path}".rpartition("/")
        if endpoint == "register":
            return response(201, json={**json.loads(request.content), "client_id": self.registered_client_id or f"dcr-{url.netloc}",
                                       "token_endpoint_auth_method": "none"})
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.grants.append(form.get("grant_type", ""))
        self.token_posts.append((server, form.get("client_id", ""), self.SECRET in (
            form.get("client_secret"), *self._basic_secret(request.headers.get("authorization", "")))))
        if endpoint == "device":
            return response(200, json={"device_code": "dc", "user_code": "UC", "interval": 0.01, "expires_in": 60,
                                       "verification_uri": f"{server}/verify"})
        return response(200, json={"access_token": f"at-{server}", "token_type": "Bearer", "expires_in": 3600,
                                   **({"refresh_token": f"rt-{server}"} if self.refresh_tokens else {})})

    @staticmethod
    def _basic_secret(header: str) -> tuple[str, ...]:
        if not header.startswith("Basic "):
            return ()
        from base64 import b64decode
        from urllib.parse import unquote
        return (unquote(b64decode(header[6:]).decode().partition(":")[2]),)

    def provider(self, **oauth_extra):
        from mcp.shared.auth import AuthorizationCodeResult
        from tools.mcp.auth.coordinator import HermesMCPOAuthProvider, build_provider_kwargs

        oauth = {**self._configured_oauth(), **oauth_extra}
        cfg, storage = prepare_oauth_config(self.name, self.MCP_URL, oauth)
        kwargs = build_provider_kwargs(cfg, storage, ssh_proxy_hint=False)
        seen: dict[str, str] = {}

        async def redirect(auth_url: str) -> None:
            parts = urlsplit(auth_url)
            seen.update(state=parse_qs(parts.query)["state"][0], iss=f"{parts.scheme}://{parts.netloc}")

        async def callback():
            return AuthorizationCodeResult(code="code", state=seen["state"],
                                           iss=seen["iss"] if self.serve_metadata else None)

        kwargs.update(redirect_handler=redirect, callback_handler=callback)
        return HermesMCPOAuthProvider(server_name=self.name, server_url=self.MCP_URL,
                                      hermes_home=str(self.home.path), **kwargs)

    def connect(self, provider=None) -> None:
        async def _get() -> None:
            async with self.httpx2.AsyncClient(transport=self._transport(), auth=provider or self.provider()) as client:
                assert (await client.get(self.MCP_URL)).status_code == 200

        asyncio.run(_get())

    def login_wipe(self) -> None:  # what `hermes mcp login` clears before its flow
        HermesTokenStorage(self.name).remove(keep_metadata=True)

    def device_login(self) -> None:  # `hermes mcp login --flow device`: unlike the browser flow, no wipe first
        asyncio.run(login_device(self.name, self.MCP_URL, self._configured_oauth()))

    def _configured_oauth(self) -> dict:
        return {"client_id": "configured", "client_secret": self.configured_secret} if self.configured_client else {}

    def forget_binding_as_before_the_fix(self, *, connected_since: bool = True) -> None:
        """Reduce the stored state to what a Hermes from before configured-client bindings wrote. Its
        device login stamps an ``issuer`` on the client record, which its next connect rewrites away."""
        storage = HermesTokenStorage(self.name)
        storage._client_binding_path().unlink()
        stripped = ((storage._client_info_path(), "issuer"),) if connected_since else ()
        for path, key in (*stripped, (storage._tokens_path(), "hermes_issuer")):
            data = json.loads(path.read_text())
            data.pop(key, None)
            path.write_text(json.dumps(data))

    def forget_metadata(self) -> None:  # e.g. a sign-in whose retried request failed before it was saved
        HermesTokenStorage(self.name)._meta_path().unlink()

    def expire_tokens(self) -> None:
        tokens = HermesTokenStorage(self.name)._tokens_path()
        tokens.write_text(json.dumps({**json.loads(tokens.read_text()), "expires_at": 0, "expires_in": 0}))

    def secret_posts_outside(self, allowed: str) -> list[tuple[str, str, bool]]:
        return [post for post in self.token_posts if post[2] and post[0] != allowed]


def test_configured_client_secret_is_never_sent_to_another_authorization_server(hermes_home, monkeypatch) -> None:
    """A configured ``oauth.client_id``/``client_secret`` signs in once with AS1. When the MCP server
    later names AS2, no ``/token`` POST to AS2 carries the secret (a new client is registered there):
    not on a live reconnect, not after ``hermes mcp login`` wipes stored state, not after a restart.
    Back at AS1 the configured client signs in again."""
    srv = _MovingAuthServer(hermes_home, monkeypatch)
    live = srv.provider()
    srv.connect(live)
    assert srv.token_posts == [("https://as1.example.com", "configured", True)]

    srv.current = "https://as2.example.com"
    srv.connect(live)  # same process: the client it just signed in with is bound already
    srv.login_wipe()
    srv.connect()
    token_count = len(srv.token_posts)
    srv.connect()  # restart: the AS2 registration is kept, no new sign-in
    assert len(srv.token_posts) == token_count
    assert [p for p in srv.token_posts if p[0] != "https://as1.example.com"] == [
        ("https://as2.example.com", "dcr-as2.example.com", False)] * 2

    srv.current = "https://as1.example.com"
    srv.login_wipe()
    srv.connect()
    assert srv.token_posts[-1] == ("https://as1.example.com", "configured", True)


def test_configured_client_binding_covers_servers_without_prm_and_pre_binding_sign_ins(hermes_home, monkeypatch) -> None:
    """The secret stays home on the two paths a binding made only from PRM at sign-in would miss: a
    server with no protected-resource metadata (its own origin is the authorization server), and a
    client signed in before bindings existed (refreshes never bind; its tokens' recorded issuer does)."""
    for name, serve_metadata in (("legacy", True), ("legacy_no_metadata", False)):
        legacy = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        legacy.current, legacy.serve_metadata = None, serve_metadata
        live = legacy.provider()
        legacy.connect(live)
        assert legacy.token_posts == [("https://mcp.example.com", "configured", True)], name
        legacy.current = "https://as2.example.com"  # the server starts naming an external one
        legacy.connect(live)
        legacy.login_wipe()
        legacy.connect()
        assert legacy.secret_posts_outside("https://mcp.example.com") == [], name

    as1, as2 = "https://as1.example.com", "https://as2.example.com"
    for name, moved_to, login_first in (("upgraded", as1, False), ("upgraded_moved", as2, False),
                                        ("upgraded_login", as2, True), ("upgraded_to_no_prm", None, False)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.connect()
        storage = HermesTokenStorage(name)
        storage._client_binding_path().unlink()  # the state a pre-binding Hermes left behind
        client = json.loads(storage._client_info_path().read_text())
        client.pop("issuer")
        storage._client_info_path().write_text(json.dumps(client))
        srv.current = moved_to
        if login_first:
            srv.login_wipe()
        srv.connect()
        srv.current = as2
        srv.login_wipe()
        srv.connect()
        assert srv.secret_posts_outside(as1) == [], name
        srv.current = as1
        srv.login_wipe()
        srv.connect()
        assert srv.token_posts[-1] == (as1, "configured", True), name


def test_configured_client_binding_covers_device_sign_ins_and_resets_on_remove(hermes_home, monkeypatch) -> None:
    import argparse
    from hermes_cli.mcp_config import _remove_mcp_server, _save_mcp_server, cmd_mcp_remove

    as1, as2, origin = "https://as1.example.com", "https://as2.example.com", "https://mcp.example.com"
    tenant_a, tenant_b = f"{as1}/tenant-a", f"{as1}/tenant-b"  # two authorization servers on one host
    for name, first_at, issuer_path, before_the_fix, moved_to in (
            ("device", as1, "", None, as2), ("device_no_prm_path_issuer", None, "/oauth", None, as2),
            ("device_before_the_fix", as1, "", "connected", as2),
            ("device_before_the_fix_not_yet_connected", as1, "", "fresh", as2),
            ("device_before_the_fix_path_issuer", None, "/oauth", "connected", as2),
            ("device_before_the_fix_path_issuer_not_yet_connected", None, "/oauth", "fresh", as2),
            ("device_before_the_fix_other_tenant", tenant_a, "", "connected", tenant_b),
            ("device_before_the_fix_other_tenant_not_yet_connected", tenant_a, "", "fresh", tenant_b)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.current, srv.issuer_path = first_at, issuer_path
        srv.device_login()
        assert srv.token_posts[-1] == (first_at or origin, "configured", True), name
        if before_the_fix:
            srv.forget_binding_as_before_the_fix(connected_since=before_the_fix == "connected")
        srv.current, srv.issuer_path = moved_to, ""
        srv.device_login()
        assert srv.secret_posts_outside(first_at or origin) == [], name
        signed_in = len(srv.token_posts)
        srv.connect()  # the probe after `hermes mcp login`: the device sign-in it just made is kept
        assert len(srv.token_posts) == signed_in, name
        srv.current, srv.issuer_path = first_at, issuer_path
        srv.device_login()
        assert srv.token_posts[-1] == (first_at or origin, "configured", True), name

    # The resource origin as its own server, advertised by PRM as a root issuer with a trailing slash or
    # implied without PRM (no slash), is one server: the device flow keeps the configured client there.
    for name, first_at, then in (("origin_prm_then_none", f"{origin}/", None),):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.current = first_at
        srv.device_login()
        srv.current = then
        srv.device_login()
        assert srv.token_posts[-1] == (origin, "configured", True), name

    # Evidence that names another server stays evidence after a browser sign-in there registers a new
    # client: back on its own host without PRM, the configured client signs in again.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="device_before_the_fix_browser_elsewhere")
    srv.current, srv.issuer_path = None, "/oauth"
    srv.device_login()
    srv.forget_binding_as_before_the_fix()
    srv.current, srv.issuer_path = as2, ""
    srv.login_wipe()
    srv.connect()
    assert srv.token_posts[-1] == (as2, "dcr-as2.example.com", False)
    srv.current, srv.issuer_path = None, "/oauth"
    srv.device_login()
    assert srv.token_posts[-1] == (origin, "configured", True)

    # Evidence on the tokens needs no discovery cache: an unreadable one must not block the sign-in.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="unreadable_cache")
    srv.device_login()
    srv.forget_binding_as_before_the_fix()
    storage = HermesTokenStorage("unreadable_cache")
    storage._tokens_path().write_text(json.dumps({**json.loads(storage._tokens_path().read_text()),
                                                  "hermes_issuer": as1}))
    storage._meta_path().chmod(0)
    try:
        srv.current = as2
        srv.device_login()
    finally:
        storage._meta_path().chmod(0o600)
    assert srv.secret_posts_outside(as1) == []

    # Dashboard/TUI removal keeps the stored sign-in, so it must keep the tie too.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="removed_in_dashboard")
    assert _save_mcp_server("removed_in_dashboard", {"url": srv.MCP_URL})
    srv.connect()
    assert _remove_mcp_server("removed_in_dashboard")
    assert _save_mcp_server("removed_in_dashboard", {"url": srv.MCP_URL})
    srv.current = as2
    srv.connect()
    assert srv.secret_posts_outside(as1) == []

    # `hermes mcp remove` is the documented reset: a re-added entry signs in fresh wherever it points.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="removed")
    assert _save_mcp_server("removed", {"url": srv.MCP_URL})
    srv.connect()
    srv.forget_binding_as_before_the_fix()
    tokens = HermesTokenStorage("removed")._tokens_path()
    tokens.write_text(json.dumps({**json.loads(tokens.read_text()), "hermes_issuer": as1}))
    monkeypatch.setattr("hermes_cli.mcp_config._confirm", lambda *a, **k: True)
    cmd_mcp_remove(argparse.Namespace(name="removed", as_json=True, yes=True))
    srv.current = as2
    srv.connect()
    assert srv.token_posts[-1] == (as2, "configured", True)

    # A device grant records its issuer as a browser one does: with the metadata cache gone, its refresh
    # token is not sent, with the configured secret, to the server the resource names now.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="device_refresh_after_metadata_loss")
    srv.refresh_tokens = True
    srv.device_login()
    storage = HermesTokenStorage("device_refresh_after_metadata_loss")
    storage._tokens_path().write_text(json.dumps({**json.loads(storage._tokens_path().read_text()),
                                                  "expires_at": 0}))
    storage._meta_path().unlink()
    srv.current = as2
    srv.connect()
    assert srv.secret_posts_outside(as1) == []

    # The same for a client the device login registered itself: AS1's refresh token never goes to AS2.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="dcr_device_refresh_after_metadata_loss")
    srv.refresh_tokens, srv.configured_client = True, False
    srv.device_login()
    srv.forget_metadata()
    srv.expire_tokens()
    srv.current = as2
    with pytest.raises(OAuthNonInteractiveError):  # its grant is dropped; a device sign-in needs `hermes mcp login`
        srv.connect(srv.provider(flow="device"))
    assert as2 not in [server for (server, _, _), grant in zip(srv.token_posts, srv.grants) if grant == "refresh_token"]


def test_configured_client_device_login_after_a_move_survives_the_login_probe(hermes_home, monkeypatch) -> None:
    """`hermes mcp login --flow device` probes the server right after login_device. A client the device
    login registered at the new server must survive that probe's provider build, and a root issuer that
    PRM lists with its trailing slash is the server bound without it (the SDK's ``issuers_match``)."""
    as1, as2, origin = "https://as1.example.com", "https://as2.example.com", "https://mcp.example.com"
    for name, sign_in in (("probe_device_before_the_fix", "device_login"), ("probe_browser_before_the_fix", "connect")):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        getattr(srv, sign_in)()
        srv.forget_binding_as_before_the_fix()
        srv.current = as2
        srv.device_login()
        srv.connect(srv.provider(flow="device"))  # no sign-in left to do: a device provider can't start one
        assert srv.secret_posts_outside(as1) == [], name

    srv = _MovingAuthServer(hermes_home, monkeypatch, name="device_prm_root_slash")
    srv.current = None
    srv.device_login()
    srv.current = f"{origin}/"  # the server starts publishing PRM that names itself, slash kept as listed
    srv.device_login()
    assert srv.token_posts[-1] == (origin, "configured", True)

    # Recorded evidence in another shape than the SDK compares (a path-scoped issuer on a server without
    # PRM, or a path-scoped server whose metadata its origin issues) refuses the client while the server
    # points elsewhere, and still settles once it points back.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="device_before_the_fix_reconnected_while_moved")
    srv.current, srv.issuer_path = None, "/oauth"
    srv.device_login()
    srv.forget_binding_as_before_the_fix()
    srv.current, srv.issuer_path = as2, ""
    srv.connect()
    srv.current, srv.issuer_path = None, "/oauth"
    srv.device_login()
    assert srv.secret_posts_outside(origin) == []
    assert srv.token_posts[-1] == (origin, "configured", True)

    tenant = f"{as1}/tenant"
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="origin_issued_tenant_reconnected_while_moved")
    srv.current, srv.issued_by_origin = tenant, True
    srv.connect()
    srv.forget_binding_as_before_the_fix()
    srv.current, srv.issued_by_origin = as2, False
    srv.connect()
    srv.current, srv.issued_by_origin = tenant, True
    srv.login_wipe()
    srv.connect()
    assert srv.secret_posts_outside(tenant) == []
    assert srv.token_posts[-1] == (tenant, "configured", True)

    # A registration at the new server that is handed the configured client_id string is not the configured client.
    for name, sign_in in (("echoed_client_id_device", "device_login"), ("echoed_client_id_browser", "connect")):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.device_login()
        srv.forget_binding_as_before_the_fix()
        srv.current, srv.registered_client_id = as2, "configured"
        getattr(srv, sign_in)()
        srv.login_wipe()
        srv.connect()
        assert srv.secret_posts_outside(as1) == [], name

    # A public configured client has no secret to tell the two apart: the echoed registration still does
    # not bind it, so a secret added to its config later never goes to the server it moved to.
    for name, sign_in in (("echoed_public_client_id_device", "device_login"), ("echoed_public_client_id_browser", "connect")):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.configured_secret = None
        srv.device_login()
        srv.forget_binding_as_before_the_fix()
        srv.current, srv.registered_client_id = as2, "configured"
        getattr(srv, sign_in)()
        srv.configured_secret, srv.registered_client_id = srv.SECRET, None
        srv.login_wipe()
        srv.connect()
        assert srv.secret_posts_outside(as1) == [], name

    # The same holds for a provider that loads such a registration from disk: a long-running one whose
    # stored state another process's `hermes mcp login` changed (the disk watch re-reads it), or one
    # built before another provider in this process registered.
    for name, reload in (("echoed_public_client_id_reloaded", True), ("echoed_public_client_id_built_before", False)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.configured_secret = None
        srv.device_login()
        srv.forget_binding_as_before_the_fix()
        held = srv.provider()
        if reload:
            srv.connect(held)
        srv.current, srv.registered_client_id = as2, "configured"
        srv.login_wipe()
        srv.connect()
        srv.expire_tokens()
        held._initialized = False  # what the disk watch does when the token file changes
        srv.connect(held)
        srv.configured_secret, srv.registered_client_id = srv.SECRET, None
        srv.login_wipe()
        srv.connect()
        assert srv.secret_posts_outside(as1) == [], name

    # A provider that registered at the new server and then re-reads the configured record another
    # process's `hermes mcp login` just wrote still presents it only to the server its evidence names.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="registered_then_reloads_configured")
    srv.device_login()
    srv.forget_binding_as_before_the_fix()
    srv.current = as2
    held = srv.provider()
    srv.connect(held)
    srv.login_wipe()
    srv.provider()  # another process's login: its provider build writes the configured record back
    held._initialized = False
    srv.connect(held)
    assert srv.secret_posts_outside(as1) == []


def test_configured_client_refresh_presents_the_secret_only_to_its_own_server(hermes_home, monkeypatch) -> None:
    """A refresh authenticates with whatever client record is on disk and whatever server its tokens
    name. `hermes mcp login` at an AS2 that hands its registration the configured client_id writes that
    registration first and AS2's tokens only after the browser sign-in; a provider built in between
    rewrites the record as the configured client. AS2's refresh token must not then carry the configured
    secret to AS2. Refreshes at the configured client's own server, in every issuer shape, still do."""
    as1, as2, origin = "https://as1.example.com", "https://as2.example.com", "https://mcp.example.com"
    for name, before_the_fix in (("race_bound", False), ("race_before_the_fix", True)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.refresh_tokens = True
        srv.connect()
        if before_the_fix:
            srv.forget_binding_as_before_the_fix()
        srv.current, srv.registered_client_id = as2, "configured"
        srv.login_wipe()
        srv.connect()  # `hermes mcp login`: the echoed registration at AS2, then AS2's tokens
        tokens = HermesTokenStorage(name)._tokens_path()
        as2_tokens = tokens.read_text()
        held = srv.provider()  # built between the registration write and the token write
        tokens.write_text(as2_tokens)
        srv.expire_tokens()
        srv.connect(held)
        srv.expire_tokens()
        srv.connect()  # a later build: the login's own probe, a restart
        assert srv.secret_posts_outside(as1) == [], name

    # (name, PRM-advertised server or None, metadata issuer suffix, metadata issued by the origin, flow).
    # A path-scoped issuer on a server without PRM is a device-flow shape: the browser flow refuses it.
    # Each signs in bound, or as before bindings existed: evidence from the tokens' recorded issuer
    # (stored without a trailing slash), or from the saved metadata when the tokens recorded none.
    for name, current, issuer_path, by_origin, flow in (
            ("refresh_plain", as1, "", False, "browser"), ("refresh_root_slash", f"{origin}/", "", False, "browser"),
            ("refresh_no_prm", None, "", False, "browser"), ("refresh_device_no_prm_root_slash_issuer", None, "/", False, "device"),
            ("refresh_origin_issued_tenant", f"{as1}/tenant", "", True, "browser"),
            ("refresh_device", as1, "", False, "device"), ("refresh_device_no_prm_path_issuer", None, "/oauth", False, "device")):
        for state in ("bound", "evidence_from_tokens", "evidence_from_metadata"):
            srv = _MovingAuthServer(hermes_home, monkeypatch, name=f"{name}_{state}")
            srv.refresh_tokens, srv.current, srv.issuer_path, srv.issued_by_origin = True, current, issuer_path, by_origin
            srv.device_login() if flow == "device" else srv.connect()
            if state == "evidence_from_tokens":
                HermesTokenStorage(srv.name)._client_binding_path().unlink()
            elif state == "evidence_from_metadata":
                srv.forget_binding_as_before_the_fix()
            if state != "bound":
                srv.provider(flow=flow)  # a build records the evidence a later check reads
            server = srv.token_posts[-1][0]
            srv.expire_tokens()
            srv.connect(srv.provider(flow=flow))
            assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (server, "configured", True)), (name, state)

    # A server without PRM whose own metadata names an issuer on another host is a device-flow shape too
    # (that path checks no issuer): the configured client signs in there, again after an upgrade, and
    # refreshes (@BearHuddleston).
    for state in ("bound", "before_the_fix_then_login"):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=f"refresh_device_no_prm_issuer_elsewhere_{state}")
        srv.refresh_tokens, srv.current, srv.metadata_issuer = True, None, "https://auth.other.example"
        srv.device_login()
        if state != "bound":
            srv.forget_binding_as_before_the_fix()
            srv.device_login()
        srv.expire_tokens()
        srv.connect(srv.provider(flow="device"))
        assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (origin, "configured", True)), state
        assert HermesTokenStorage(srv.name).configured_client_issuer("configured") == "https://auth.other.example", state

    # That issuer is what the client is bound to: when the origin's metadata later names yet another host,
    # a device login there registers a client of its own and the configured secret stays home.
    srv.metadata_issuer = "https://auth.third.example"
    srv.device_login()
    assert srv.token_posts[-1] == (origin, "dcr-mcp.example.com", False)  # the mock serves every token endpoint on the origin


def _without_redirect_iss(provider):
    """Entra's (and the origin-issued shape's) redirect carries no ``iss``: the sign-in then relies on the
    metadata issuer check alone."""
    sign_in = provider.context.callback_handler

    async def callback():
        return (await sign_in()).model_copy(update={"iss": None})

    provider.context.callback_handler = callback
    return provider


def test_configured_client_refresh_without_saved_metadata(hermes_home, monkeypatch) -> None:
    """With no saved authorization-server metadata, a provider fetches it before refreshing. A document
    that claims the configured client's own server while it is served for another (its token endpoint is
    that other server's) never gets the secret."""
    from mcp.client.auth.exceptions import OAuthFlowError
    as1, as2 = "https://as1.example.com", "https://as2.example.com"
    for name, moved_to, before_the_fix in (("forged_prm", as2, False), ("forged_prm_before_the_fix", as2, True),
                                           ("forged_no_prm", None, False), ("forged_no_prm_before_the_fix", None, True)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.refresh_tokens = True
        srv.connect()
        if before_the_fix:  # a browser sign-in from before bindings existed: its tokens name the server
            HermesTokenStorage(name)._client_binding_path().unlink()
        srv.forget_metadata()
        srv.current, srv.metadata_issuer = moved_to, as1
        srv.expire_tokens()
        with pytest.raises(OAuthFlowError, match="issuer mismatch"):  # the sign-in's own check, once the refresh is set aside
            srv.connect()
        assert srv.secret_posts_outside(as1) == [], name

    # Documents in every shape the sign-in accepts are fetched and used as before.
    origin, tenant = "https://mcp.example.com", "https://login.microsoftonline.com/common/v2.0"
    for name, current, issuer_path, by_origin, issuer, flow in (
            ("refetched_root_slash", f"{origin}/", "", False, None, "browser"),
            ("refetched_origin_issued", f"{as1}/tenant", "", True, None, "browser"),
            ("refetched_entra_template", tenant, "", False, "https://login.microsoftonline.com/{tenantid}/v2.0", "browser"),
            ("refetched_no_prm_path_issuer", None, "/oauth", False, None, "device")):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.refresh_tokens, srv.current, srv.issuer_path, srv.issued_by_origin = True, current, issuer_path, by_origin
        srv.metadata_issuer = issuer
        srv.device_login() if flow == "device" else srv.connect(_without_redirect_iss(srv.provider()))
        server = srv.token_posts[-1][0]
        srv.forget_metadata()
        srv.expire_tokens()
        srv.connect(srv.provider(flow=flow))
        assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (server, "configured", True)), name



def test_configured_client_keeps_its_grant_when_discovery_fails_at_start(hermes_home, monkeypatch) -> None:
    """Without saved metadata and with discovery down for now, the refresh target is only the SDK's guess:
    the stored grant survives, and refreshes at its own server once discovery is back."""
    as1 = "https://as1.example.com"
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="discovery_down_at_start")
    srv.refresh_tokens = True
    srv.connect()
    srv.forget_metadata()
    srv.expire_tokens()
    srv.discovery_down = True
    held = srv.provider()
    asyncio.run(held._initialize())  # a gateway starting before the network is up
    assert json.loads(HermesTokenStorage(srv.name)._tokens_path().read_text()).get("refresh_token")
    srv.discovery_down = False
    srv.connect(held)  # the same provider, once the network is back
    assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (as1, "configured", True))

    # While the access token is still good, a provider whose discovery failed does not retry it on every
    # request: only once a token request is actually due.
    srv.forget_metadata()
    srv.discovery_down = True
    held = srv.provider()
    srv.connect(held)
    fetches = srv.discovery_fetches
    srv.connect(held)
    srv.connect(held)
    assert srv.discovery_fetches == fetches


def test_configured_client_refreshes_at_an_entra_multi_tenant_endpoint(hermes_home, monkeypatch) -> None:
    """Entra's /common and /organizations documents name the {tenantid} template as their issuer: the
    configured client refreshes there, bound or signed in before bindings existed."""
    for endpoint in ("common", "organizations"):
        for state in ("bound", "evidence_from_tokens", "evidence_from_metadata"):
            advertised = f"https://login.microsoftonline.com/{endpoint}/v2.0"
            srv = _MovingAuthServer(hermes_home, monkeypatch, name=f"entra_{endpoint}_{state}")
            srv.refresh_tokens, srv.current = True, advertised
            srv.metadata_issuer = "https://login.microsoftonline.com/{tenantid}/v2.0"
            srv.connect(_without_redirect_iss(srv.provider()))
            if state == "evidence_from_tokens":
                HermesTokenStorage(srv.name)._client_binding_path().unlink()
            elif state == "evidence_from_metadata":
                srv.forget_binding_as_before_the_fix()
            if state != "bound":
                srv.provider()
            srv.expire_tokens()
            srv.connect()
            assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (advertised, "configured", True)), (endpoint, state)


def test_configured_client_record_keeps_its_mark_through_the_auth_method_rewrite(hermes_home, monkeypatch) -> None:
    """A configured secret with ``token_endpoint_auth_method: none`` makes every provider build write the
    record with that method and its first read rewrite it (a secret needs ``client_secret_post``). A
    provider that reads the record only after another one rewrote it must still take it for the
    configured client, and bind it when it signs in."""
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="coerced")
    srv.connect(srv.provider(token_endpoint_auth_method="none"))
    srv.forget_binding_as_before_the_fix()  # signed in before bindings existed
    held = srv.provider(token_endpoint_auth_method="none")  # built, not yet used
    srv.connect(srv.provider(token_endpoint_auth_method="none"))  # reads (and rewrites) the record; tokens still valid
    srv.expire_tokens()
    srv.connect(held)  # its first read is the rewritten record; it signs in again
    assert srv.token_posts == [("https://as1.example.com", "configured", True)] * 2
    assert HermesTokenStorage("coerced").configured_client_issuer("configured") == "https://as1.example.com"


def test_oauth_forged_redirect_iss_rejected_and_live_flow_cancel(hermes_home) -> None:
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

    with RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth_srv:
        oauth_srv.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = "tok"
        mcp_srv.faults.resource_metadata_url = oauth_srv.protected_resource_metadata_url
        started = start_flow(
            str(hermes_home.path),
            "cancel_me",
            {"url": mcp_srv.url, "auth": "oauth"},
            reconnect_live=False,
            persist_config=False,
            url_timeout=10.0,
        )
        cancelled = cancel_flow(started["session_id"], "cancel_me", str(hermes_home.path))
        assert isinstance(cancelled, dict)


def test_oauth_vendor_helpers_cimd_and_provider_defaults(hermes_home) -> None:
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
    msg = humanize_oauth_registration_error(
        "gcal", RuntimeError("Dynamic client registration failed: 404"), server_url="https://gcal.googleapis.com/mcp"
    )
    assert msg is None or isinstance(msg, str)
    assert _is_valid_cimd_url("https://hermes-agent.nousresearch.com/oauth/client.json") is True
    assert _is_valid_cimd_url("http://insecure.example/client.json") is False
    assert _pick_cimd_port() is not None
    assert isinstance(cimd_provider_kwargs({}), dict)
    assert isinstance(apply_oauth_provider_defaults({"url": "https://mcp.figma.com/mcp"}), dict)
    prep_cfg, prep_storage = prepare_oauth_config("demo", "https://example.com/mcp", {})
    assert isinstance(prep_cfg, dict) and isinstance(prep_storage, HermesTokenStorage)

    mgr = MCPOAuthManager()
    assert mgr.evict("nonexistent") is None
    assert metadata_issued_by_origin(
        SimpleNamespace(issuer="https://as.example"),
        "https://as.example/mcp-issuer",
        SimpleNamespace(status_code=200, url="https://as.example/.well-known/oauth-authorization-server/mcp-issuer"),
    )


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
