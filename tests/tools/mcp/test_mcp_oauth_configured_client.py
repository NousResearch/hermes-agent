"""Configured OAuth clients (``oauth.client_id``/``client_secret``) are tied to the authorization server
they sign in with: the secret is never presented to another one, across moves, device sign-ins, races
between processes and refreshes. Every test drives the real provider and SDK flow (or the real
``login_device``) against ``_MovingAuthServer`` over a mock transport."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp.auth import HermesTokenStorage, login_device, prepare_oauth_config
from tools.mcp.auth.flows import OAuthNonInteractiveError

pytest.importorskip("mcp.client.auth.oauth2")


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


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

    def login_wipe(self) -> None:  # what a new sign-in starts from: no grant or client, the metadata kept
        storage = HermesTokenStorage(self.name)
        metadata = storage._meta_path().read_bytes() if storage._meta_path().exists() else None
        storage.remove()
        if metadata is not None:
            storage._meta_path().write_bytes(metadata)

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


class _FlakyDiscoveryServer(_MovingAuthServer):
    """``_MovingAuthServer`` whose PRM answers follow ``prm_plan`` (then ``current``) and whose authorization
    servers listed in ``metadata_5xx`` answer their metadata fetch with 503."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prm_plan: list[str] = []
        self.metadata_5xx: set[str] = set()
        self.drop_retried = False  # the next authorized resource request fails at the network

    def _handle(self, request):
        url = urlsplit(str(request.url))
        if url.path == "/mcp" and self.drop_retried and request.headers.get("authorization"):
            self.drop_retried = False
            raise self.httpx2.ConnectError("connection reset on the retried request")
        if url.netloc == "mcp.example.com" and url.path.startswith("/.well-known/oauth-protected-resource"):
            current = self.prm_plan.pop(0) if self.prm_plan else self.current
            return self.httpx2.Response(200, json={"resource": self.MCP_URL, "authorization_servers": [current]})
        tail = url.path.partition("/.well-known/oauth-authorization-server")[2]
        if url.path.startswith("/.well-known/") and f"{url.scheme}://{url.netloc}{tail}" in self.metadata_5xx:
            return self.httpx2.Response(503)
        return super()._handle(request)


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

    # The same race between path-scoped sibling servers on one host whose metadata both name that host as
    # issuer: the issuer cannot tell them apart, the server the metadata was fetched for can (Greptile).
    # Its metadata either arrives with the tokens (saved after the sign-in) or is fetched again before
    # the refresh.
    tenant_a, tenant_b = f"{as1}/tenant-a", f"{as1}/tenant-b"
    for with_metadata in (False, True):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=f"race_origin_issued_siblings_{with_metadata}")
        srv.refresh_tokens, srv.current, srv.issued_by_origin = True, tenant_a, True
        srv.connect()
        srv.current, srv.registered_client_id = tenant_b, "configured"
        srv.login_wipe()
        srv.connect()
        storage = HermesTokenStorage(srv.name)
        late = [storage._tokens_path(), *([storage._meta_path()] if with_metadata else [])]
        written = {path: path.read_text() for path in late}
        held = srv.provider()
        for path, text in written.items():
            path.write_text(text)
        srv.expire_tokens()
        srv.connect(held)
        srv.expire_tokens()
        srv.connect()
        assert srv.secret_posts_outside(tenant_a) == [], with_metadata
    # Back at its own server, the configured client still refreshes there.
    srv.current, srv.registered_client_id = tenant_a, None
    srv.login_wipe()
    srv.connect()
    srv.expire_tokens()
    srv.connect()
    assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (tenant_a, "configured", True))
    assert srv.secret_posts_outside(tenant_a) == []

    # The same race through `hermes mcp login --flow device` at /tenant-b: its saved metadata says so.
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="race_origin_issued_siblings_device")
    srv.refresh_tokens, srv.current, srv.issued_by_origin = True, tenant_a, True
    srv.connect()
    srv.current, srv.registered_client_id = tenant_b, "configured"
    srv.device_login()
    storage = HermesTokenStorage(srv.name)
    written = {path: path.read_text() for path in (storage._tokens_path(), storage._meta_path())}
    held = srv.provider(flow="device")
    for path, text in written.items():
        path.write_text(text)
    srv.expire_tokens()
    with pytest.raises(OAuthNonInteractiveError):  # the grant is dropped; a device sign-in needs `hermes mcp login`
        srv.connect(held)
    assert srv.secret_posts_outside(tenant_a) == []

    # A discovery that moves to a sibling but cannot fetch its metadata (503) leaves the old document in
    # place: it is still /tenant-a's, whatever server the provider was last told about. Bound to
    # /tenant-b, the secret goes to /tenant-a neither in a sign-in nor, once another process signed in at
    # /tenant-b again, in a background refresh.
    for name, interactive in (("stale_document_sign_in", True), ("stale_document_gateway", False)):
        srv = _FlakyDiscoveryServer(hermes_home, monkeypatch, name=name)
        srv.refresh_tokens, srv.issued_by_origin, srv.current = True, True, tenant_b
        srv.connect()
        srv.forget_metadata()
        srv.expire_tokens()
        held = srv.provider()
        if not interactive:
            async def no_browser(_url):
                raise RuntimeError("non-interactive")

            held.context.redirect_handler = no_browser
        srv.prm_plan, srv.metadata_5xx = [tenant_a], {tenant_b}  # the prefetch sees /tenant-a, the sign-in /tenant-b
        with pytest.raises(Exception):  # /tenant-b's metadata is unavailable: no sign-in completes
            srv.connect(held)
        srv.metadata_5xx = set()
        srv.connect()  # another process signs in at /tenant-b again
        held._initialized = False  # what the disk watch does on that token write
        srv.connect(held)
        srv.expire_tokens()
        held._initialized = False
        srv.connect(held)
        assert srv.secret_posts_outside(tenant_b) == [], name
        assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (tenant_b, "configured", True)), name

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


def test_configured_client_binding_is_never_replaced_by_evidence_from_a_concurrent_build(hermes_home, monkeypatch) -> None:
    """A provider build records a pre-binding sign-in's evidence while another process finishes a sign-in
    and binds the client. Whatever the interleaving, the binding survives: evidence from metadata that
    names only the shared host would otherwise let a later sign-in at a sibling server take the secret.

    The evidence write is held back until the peer has either bound or is waiting on the binding lock,
    so the peer's write always lands between the evidence capture's read and its write when nothing
    serializes them."""
    import threading

    import hermes_cli.auth as auth_mod
    from tests.waiting import wait_until

    tenant_a, tenant_b = "https://as1.example.com/tenant-a", "https://as1.example.com/tenant-b"
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="evidence_race")
    srv.current, srv.issued_by_origin = tenant_a, True
    srv.connect()
    srv.forget_binding_as_before_the_fix()  # signed in before bindings existed: evidence comes from .meta.json
    load, kernel_lock = HermesTokenStorage.load_oauth_metadata, auth_mod._kernel_lock
    peer: list[threading.Thread] = []
    peer_settled = threading.Event()  # the peer has bound, or is blocked on the lock the capture holds

    def peer_binds() -> None:
        HermesTokenStorage(srv.name).bind_configured_client("configured", tenant_a)
        peer_settled.set()

    def kernel_lock_noting_contention(lock_file, acquire):
        try:
            return kernel_lock(lock_file, acquire)
        except OSError:
            if peer and threading.current_thread() is peer[0]:
                peer_settled.set()
            raise

    def load_while_a_peer_binds(storage):  # the evidence capture's read of the saved metadata
        if not peer:  # another process completes its sign-in at tenant-a now
            peer.append(threading.Thread(target=peer_binds))
            peer[0].start()
            wait_until(peer_settled.is_set, what="the peer to bind or block on the binding lock")
        return load(storage)

    monkeypatch.setattr(auth_mod, "_kernel_lock", kernel_lock_noting_contention)
    monkeypatch.setattr(HermesTokenStorage, "load_oauth_metadata", load_while_a_peer_binds)
    srv.provider()
    peer[0].join(timeout=10)
    assert not peer[0].is_alive()
    monkeypatch.setattr(HermesTokenStorage, "load_oauth_metadata", load)
    assert HermesTokenStorage(srv.name).configured_client_issuer("configured") == tenant_a
    srv.current = tenant_b
    srv.login_wipe()
    srv.connect()
    assert srv.secret_posts_outside(tenant_a) == []


def test_configured_client_metadata_cached_before_its_server_was_recorded(hermes_home, monkeypatch) -> None:
    """A ``.meta.json`` an older Hermes saved records no server. Its document is fetched again where the
    issuer alone cannot name the bound server (origin-issued sibling servers), and gains the server at the
    next sign-in otherwise; either way the configured client keeps refreshing at its own server."""
    as1 = "https://as1.example.com"
    for name, current, by_origin in (("legacy_cache_plain", as1, False), ("legacy_cache_origin_issued", f"{as1}/tenant-a", True)):
        srv = _MovingAuthServer(hermes_home, monkeypatch, name=name)
        srv.refresh_tokens, srv.current, srv.issued_by_origin = True, current, by_origin
        srv.connect()
        storage = HermesTokenStorage(name)
        meta = json.loads(storage._meta_path().read_text())
        meta.pop("hermes_server")
        storage._meta_path().write_text(json.dumps(meta))
        srv.expire_tokens()
        srv.connect()
        assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (current, "configured", True)), name
        srv.login_wipe()  # `hermes mcp login` keeps the metadata; its discovery finds the same document
        srv.connect()
        storage.load_oauth_metadata()
        assert storage.loaded_metadata_server == (True, current), name


def test_configured_client_evidence_survives_a_url_change(hermes_home, monkeypatch) -> None:
    """A device sign-in from before bindings existed left only ``.meta.json`` to say where the configured
    client belongs. After the entry's ``url`` changes, that document is not used to sign in, but it still
    keeps the secret from the new URL's authorization server."""
    as1, as2 = "https://as1.example.com", "https://as2.example.com"
    srv = _MovingAuthServer(hermes_home, monkeypatch, name="moved_url")
    srv.connect()
    srv.forget_binding_as_before_the_fix()
    srv.MCP_URL, srv.current = "https://mcp.example.com/mcp?team=2", as2
    srv.connect()
    assert srv.token_posts[-1] == (as2, "dcr-as2.example.com", False)
    assert srv.secret_posts_outside(as1) == []


def test_removing_a_server_that_never_signed_in_writes_nothing(hermes_home) -> None:
    """`hermes mcp remove` forgets the configured-client binding of every server, stdio ones included:
    one that never signed in leaves no token directory or lock behind."""
    storage = HermesTokenStorage("never_signed_in")
    storage.forget_configured_client()
    storage.remove()
    assert not storage._client_binding_path().parent.exists()


def _stale_sibling_cache_then_sign_in(srv, tenant_a: str, tenant_b: str):
    """Bound to /tenant-b, a provider that cannot sign in meets a PRM flap to /tenant-a, which leaves
    /tenant-a's document saved. `hermes mcp login` then signs in at /tenant-b again, but its retried
    request fails before the metadata is saved: fresh /tenant-b tokens on disk, /tenant-a's cache kept.
    Returns that non-interactive provider, which still holds /tenant-a's document."""
    srv.refresh_tokens, srv.issued_by_origin, srv.current = True, True, tenant_b
    srv.connect()
    srv.forget_metadata()
    srv.expire_tokens()
    gateway = srv.provider()

    async def no_browser(_url):
        raise RuntimeError("non-interactive")

    gateway.context.redirect_handler = no_browser
    srv.current = tenant_a
    with pytest.raises(Exception):  # the flap: no sign-in completes without a browser
        srv.connect(gateway)
    srv.current = tenant_b
    srv.login_wipe()
    srv.drop_retried = True
    with pytest.raises(Exception):  # the sign-in completes; the retried resource request fails
        srv.connect()
    return gateway


def test_configured_client_grant_after_a_sign_in_over_a_stale_sibling_cache(hermes_home, monkeypatch) -> None:
    """A sign-in at the bound /tenant-b whose retried request failed leaves its fresh grant with an older
    /tenant-a document on disk (labelled, or saved by a Hermes from before the label). The next start, or
    the running provider re-reading the grant, keeps that grant and refreshes it at /tenant-b; the
    configured secret never goes to /tenant-a."""
    as1 = "https://as1.example.com"
    tenant_a, tenant_b = f"{as1}/tenant-a", f"{as1}/tenant-b"
    for name, label, reader in (("stale_cache_restart", True, "restart"), ("stale_cache_gateway", True, "gateway"),
                                ("stale_unlabelled_cache_restart", False, "restart")):
        srv = _FlakyDiscoveryServer(hermes_home, monkeypatch, name=name)
        gateway = _stale_sibling_cache_then_sign_in(srv, tenant_a, tenant_b)
        storage = HermesTokenStorage(name)
        if not label:
            meta = json.loads(storage._meta_path().read_text())
            meta.pop("hermes_server")
            storage._meta_path().write_text(json.dumps(meta))
        fresh = json.loads(storage._tokens_path().read_text())["refresh_token"]
        provider = gateway if reader == "gateway" else srv.provider()
        provider._initialized = False  # the disk watch, for the running provider
        srv.connect(provider)  # access token still valid
        assert json.loads(storage._tokens_path().read_text()).get("refresh_token") == fresh, name
        srv.expire_tokens()
        provider._initialized = False
        srv.connect(provider)
        assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (tenant_b, "configured", True)), name
        assert srv.secret_posts_outside(tenant_b) == [], name


def test_configured_client_upgrade_with_an_unlabelled_sibling_cache(hermes_home, monkeypatch) -> None:
    """A Hermes from before the label saved /tenant-a's origin-issued document. After the upgrade, a sign-in
    at /tenant-b whose retried request failed leaves that cache under the fresh grant: the refresh goes to
    /tenant-b, never to /tenant-a with the configured secret."""
    as1 = "https://as1.example.com"
    tenant_a, tenant_b = f"{as1}/tenant-a", f"{as1}/tenant-b"
    srv = _FlakyDiscoveryServer(hermes_home, monkeypatch, name="unlabelled_upgrade")
    srv.refresh_tokens, srv.issued_by_origin, srv.current, srv.configured_client = True, True, tenant_a, False
    srv.connect()
    storage = HermesTokenStorage(srv.name)
    meta = json.loads(storage._meta_path().read_text())
    meta.pop("hermes_server")
    storage.remove()
    storage._meta_path().write_text(json.dumps(meta))
    srv.configured_client, srv.current, srv.drop_retried = True, tenant_b, True
    with pytest.raises(Exception):  # the sign-in completes; the retried resource request fails
        srv.connect()
    srv.expire_tokens()
    srv.connect()
    assert (srv.grants[-1], srv.token_posts[-1]) == ("refresh_token", (tenant_b, "configured", True))
    assert srv.secret_posts_outside(tenant_b) == []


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

    # Shortly before the access token expires, the next request re-checks the grant (retrying discovery)
    # already: a request that waited for the provider's lock past the expiry still finds it.
    srv.discovery_down = False
    held.context.token_expiry_time = time.time() + 10
    srv.connect(held)
    assert srv.discovery_fetches > fetches
    assert held.context.current_tokens.refresh_token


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


_ENTRA_COMMON = "https://login.microsoftonline.com/common/v2.0"
_ENTRA_TEMPLATE = "https://login.microsoftonline.com/{tenantid}/v2.0"


class _MetadataElsewhereServer(_MovingAuthServer):
    """``_MovingAuthServer`` that can point its challenge at a metadata document of another origin, and whose
    authorization server can redirect to its metadata over https or serve only OpenID Connect's appended URL."""

    COPY_PATH, OTHER = "/.well-known/oauth-authorization-server/copy", "https://other.example.com"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.copy_origin = ""
        self.redirects_metadata = self.oidc_appended_only = False

    def _document(self, server: str):
        return self.httpx2.Response(200, json={
            "issuer": self.metadata_issuer, "authorization_endpoint": f"{server}/authorize",
            "token_endpoint": f"{server}/token", "registration_endpoint": f"{server}/register",
            "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"]})

    def _handle(self, request):
        response, url = self.httpx2.Response, urlsplit(str(request.url))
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
    held = _without_redirect_iss(srv.provider())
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
    srv.connect(_without_redirect_iss(srv.provider()))
    srv.expire_tokens()
    srv.connect()  # a restarted process
    # a document reached over https names https endpoints
    assert srv.token_posts == [(advertised.rstrip("/").replace("http://", "https://"), "configured", True)] * 2
    assert srv.grants == ["authorization_code", "refresh_token"]
