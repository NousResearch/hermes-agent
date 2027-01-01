"""An MCP resource whose authorization server can move, driven through the real provider and login code."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from tools.mcp.auth import HermesTokenStorage, login_device, prepare_oauth_config


class MovingAuthServer:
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
        self.auth_methods: list[str] | None = None  # token_endpoint_auth_methods_supported, if listed
        self.sent_methods: list[str] = []  # how each /token POST carried its secret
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
                "code_challenge_methods_supported": ["S256"],
                **({"token_endpoint_auth_methods_supported": self.auth_methods} if self.auth_methods else {})})
        server, _, endpoint = f"{origin}{url.path}".rpartition("/")
        if endpoint == "register":
            return response(201, json={**json.loads(request.content), "client_id": self.registered_client_id or f"dcr-{url.netloc}",
                                       "token_endpoint_auth_method": "none"})
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.grants.append(form.get("grant_type", ""))
        self.sent_methods.append("post" if "client_secret" in form else
                                 "basic" if request.headers.get("authorization", "").startswith("Basic ") else "none")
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

    def device_login(self, **oauth_extra) -> None:  # `hermes mcp login --flow device`: unlike the browser flow, no wipe first
        asyncio.run(login_device(self.name, self.MCP_URL, {**self._configured_oauth(), **oauth_extra}))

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


class NamedIssuerServer(MovingAuthServer):
    """``MovingAuthServer`` without PRM whose MCP host serves metadata naming ``issuer`` with every endpoint on
    ``endpoints``, changed by ``document``. The issuer publishes its own document at every well-known URL while
    ``issuer_publishes``. ``issuer_answers`` replaces one by path: a status, a body, or changed fields (None drops one)."""

    ISSUER = "https://auth.other.example"

    def __init__(self, *args, endpoints: str, issuer: str = ISSUER, issuer_publishes: bool = True,
                 document: dict | None = None, issuer_answers: dict[str, int | bytes | dict] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.current, self.refresh_tokens = None, True
        self.endpoints, self.issuer, self.issuer_publishes = endpoints, issuer, issuer_publishes
        self.document, self.issuer_answers = document or {}, issuer_answers or {}
        self.needs_scope: str | None = None  # the next authorized resource request is refused for this scope
        self.requests: list[tuple[str, str]] = []  # (host, path) of each request

    def _handle(self, request):
        url = urlsplit(str(request.url))
        self.requests.append((url.netloc, url.path))
        if url.path == "/mcp" and request.headers.get("authorization", "").startswith("Bearer at-"):
            if self.needs_scope:
                challenge = f'Bearer error="insufficient_scope", scope="{self.needs_scope}"'
                self.needs_scope = None
                return self.httpx2.Response(403, headers={"WWW-Authenticate": challenge})
            return self.httpx2.Response(200, json={"ok": True})
        if "/.well-known/" in url.path and url.netloc != "mcp.example.com":
            return self._issuer_answer(f"{url.scheme}://{url.netloc}", url.path)
        response = super()._handle(request)
        if url.path == "/.well-known/oauth-authorization-server" and response.status_code == 200:
            return self._changed(self._named_document(self.endpoints, self.issuer), self.document)
        return response

    def _issuer_answer(self, origin: str, path: str):
        answer = self.issuer_answers.get(path, {} if self.issuer_publishes else 404)
        if isinstance(answer, int):
            return self.httpx2.Response(answer, json={"error": "refused"})
        if isinstance(answer, bytes):
            return self.httpx2.Response(200, content=answer)
        server = origin + path.replace("/.well-known/oauth-authorization-server", "").replace("/.well-known/openid-configuration", "")
        return self._changed(self._named_document(server, origin if self.issued_by_origin else server), answer)

    @staticmethod
    def _named_document(server: str, issuer: str) -> dict:
        return {"issuer": issuer, "authorization_endpoint": f"{server}/authorize", "token_endpoint": f"{server}/token",
                "device_authorization_endpoint": f"{server}/device", "registration_endpoint": f"{server}/register",
                "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"]}

    def _changed(self, document: dict, changes: dict):
        return self.httpx2.Response(200, json={k: v for k, v in {**document, **changes}.items() if v is not None})

    def hosts_asked(self) -> set[str]:
        return {host for host, _path in self.requests}

    def well_known_asked(self, host: str) -> list[str]:
        return [path for asked, path in self.requests if asked == host and "/.well-known/" in path]
