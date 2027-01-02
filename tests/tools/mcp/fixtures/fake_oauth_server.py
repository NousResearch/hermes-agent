from __future__ import annotations

import base64
import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlsplit


@dataclass
class OAuthServerConfig:
    resource_url: str = ""
    client_id: str = "fake-client-1"
    access_token: str = "tok-initial-1"
    refreshed_token: str = "tok-refreshed-2"
    refresh_token: str = "rt-initial-1"
    granted_scope: str | None = None  # the scope an approval grants; None: not stated, so all that was requested
    expires_in: int = 3600
    dcr_status: int = 201
    dcr_error_page: str = ""
    reject_refresh: bool = False
    refresh_failure: tuple[int, str | None] | None = None  # (status, Retry-After) while the token endpoint is down
    require_bearer: bool = False  # answer an unauthenticated GET of the resource path with 401
    refuses_refresh_grant: bool = False  # not advertised, refused at registration, never issued
    device_pending_polls: int = 1
    device_final_error: str | None = None
    include_iss_in_redirect: bool = True
    override_redirect_iss: str | None = None
    advertise_device_endpoint: bool = True
    scopes_supported: list[str] | None = None  # the authorization server's own list, not the resource's
    refused_scopes: tuple[tuple[str, str], ...] = ()  # (path, scope) answered with invalid_scope
    refresh_grant: bool = True  # list the refresh_token grant in the server metadata
    form_encoded_by_default: bool = False  # as GitHub: JSON only for a request that accepts application/json
    serve_metadata: bool = True  # answer the authorization-server metadata URLs, else 404
    secret_methods: list[str] | None = None  # listed in the metadata; the first is the only one accepted
    own_client: tuple[str, str] = ("own", "s3")  # the id and secret it then requires
    refuses_loopback_ip: bool = False  # registers localhost callbacks only
    drops_code_exchange: bool = False  # closes the connection instead of answering it
    requests: list[dict[str, Any]] = field(default_factory=list)
    _device_poll_count: int = 0
    _refresh_count: int = 0


class RunningFakeOAuthServer:
    def __init__(self, config: OAuthServerConfig | None = None) -> None:
        self.config = config or OAuthServerConfig()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0
        self.issuer = ""

    @property
    def protected_resource_metadata_url(self) -> str:
        return f"{self.issuer}/.well-known/oauth-protected-resource"

    def start(self) -> RunningFakeOAuthServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, status: int, body: dict[str, Any] | str, headers: dict[str, str] | None = None) -> None:
                if (parent.config.form_encoded_by_default and isinstance(body, dict) and self.path in ("/token", "/device/code")
                        and "application/json" not in self.headers.get("Accept", "")):
                    body = urlencode(body)
                raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json" if isinstance(body, dict) else "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _record(self, method: str, path: str, body: dict[str, Any] | None = None) -> None:
                parent.config.requests.append({
                    "method": method,
                    "path": path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body or {},
                })

            def _credentials(self, form: dict[str, Any]) -> tuple[str, ...]:
                """How the request authenticates the client, and the id and secret it presents."""
                scheme, _, value = self.headers.get("Authorization", "").partition(" ")
                if scheme == "Basic":
                    return ("client_secret_basic", *map(unquote, base64.b64decode(value).decode().split(":", 1)))
                return ("client_secret_post", form.get("client_id", ""), form.get("client_secret", ""))

            def do_GET(self) -> None:
                parts = urlsplit(self.path)
                path = parts.path
                query = {k: v[0] for k, v in parse_qs(parts.query).items()}
                self._record("GET", path, query)

                if path == "/.well-known/oauth-protected-resource":
                    self._send(200, {
                        "resource": parent.config.resource_url or f"{parent.issuer}/mcp",
                        "authorization_servers": [parent.issuer],
                        "scopes_supported": ["mcp:read", "mcp:write"],
                    })
                    return

                if parent.config.serve_metadata and path in (
                        "/.well-known/oauth-authorization-server", "/.well-known/openid-configuration"):
                    doc: dict[str, Any] = {
                        "issuer": parent.issuer,
                        "authorization_endpoint": f"{parent.issuer}/authorize",
                        "token_endpoint": f"{parent.issuer}/token",
                        "registration_endpoint": f"{parent.issuer}/register",
                        "response_types_supported": ["code"],
                        "grant_types_supported": [
                            "authorization_code",
                            *([] if parent.config.refuses_refresh_grant else ["refresh_token"]),
                            "urn:ietf:params:oauth:grant-type:device_code",
                        ],
                        "code_challenge_methods_supported": ["S256"],
                        "authorization_response_iss_parameter_supported": True,
                    }
                    if not parent.config.refresh_grant:
                        doc["grant_types_supported"].remove("refresh_token")
                    if parent.config.secret_methods:
                        doc["token_endpoint_auth_methods_supported"] = parent.config.secret_methods
                    if parent.config.scopes_supported is not None:
                        doc["scopes_supported"] = parent.config.scopes_supported
                    if parent.config.advertise_device_endpoint:
                        doc["device_authorization_endpoint"] = f"{parent.issuer}/device/code"
                    self._send(200, doc)
                    return

                if path == "/authorize":
                    redirect_uri = query.get("redirect_uri", "")
                    params: dict[str, str] = {"code": "auth-code-123"}
                    if "state" in query:
                        params["state"] = query["state"]
                    if parent.config.include_iss_in_redirect:
                        params["iss"] = parent.config.override_redirect_iss or parent.issuer
                    target = f"{redirect_uri}?{urlencode(params)}"
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if path == "/mcp" and parent.config.require_bearer and "Authorization" not in self.headers:
                    self._send(401, {"error": "unauthorized"})
                    return

                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                parts = urlsplit(self.path)
                path = parts.path
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length).decode("utf-8") if length else ""
                ctype = (self.headers.get("Content-Type") or "").lower()
                if "json" in ctype and raw:
                    parsed: dict[str, Any] = json.loads(raw)
                elif raw:
                    parsed = {k: v[0] for k, v in parse_qs(raw).items()}
                else:
                    parsed = {}
                self._record("POST", path, parsed)
                if any(p == path and scope in (parsed.get("scope") or "").split()
                       for p, scope in parent.config.refused_scopes):
                    self._send(400, {"error": "invalid_scope"})
                    return

                if path == "/register":
                    if parent.config.dcr_error_page:
                        self._send(parent.config.dcr_status, parent.config.dcr_error_page)
                        return
                    if parent.config.dcr_status != 201:
                        self._send(parent.config.dcr_status, {"error": "registration_disabled"})
                        return
                    if parent.config.refuses_loopback_ip and "//127.0.0.1" in parsed["redirect_uris"][0]:
                        self._send(400, {"error": "invalid_redirect_uri"})
                        return
                    if parent.config.refuses_refresh_grant and "refresh_token" in parsed.get("grant_types", []):
                        self._send(400, {"error": "invalid_client_metadata"})
                        return
                    self._send(201, {
                        "client_id": parent.config.client_id,
                        "client_name": parsed.get("client_name", "Hermes"),
                        "redirect_uris": parsed.get("redirect_uris", []),
                        "grant_types": parsed.get("grant_types", ["authorization_code", "refresh_token"]),
                        "response_types": parsed.get("response_types", ["code"]),
                        "token_endpoint_auth_method": "none",
                    })
                    return

                if path == "/device/code":
                    self._send(200, {
                        "device_code": "dev-code-1",
                        "user_code": "HERM-1234",
                        "verification_uri": f"{parent.issuer}/activate",
                        "verification_uri_complete": f"{parent.issuer}/activate?user_code=HERM-1234",
                        "expires_in": 120,
                        "interval": 0.05,
                    })
                    return

                if path == "/token":
                    grant = parsed.get("grant_type", "")
                    if parent.config.secret_methods and self._credentials(parsed) != (
                            parent.config.secret_methods[0], *parent.config.own_client):
                        self._send(401, {"error": "invalid_client"})
                        return
                    if parent.config.drops_code_exchange and grant == "authorization_code":
                        self.close_connection = True
                        return
                    if grant == "authorization_code":
                        granted = parent.config.granted_scope
                        self._send(200, {
                            **({} if granted is None else {"scope": granted}),
                            "access_token": parent.config.access_token,
                            "token_type": "Bearer",
                            "expires_in": parent.config.expires_in,
                            **({} if parent.config.refuses_refresh_grant else {"refresh_token": parent.config.refresh_token}),
                        })
                        return
                    if grant == "refresh_token":
                        if parent.config.refresh_failure:
                            status, retry_after = parent.config.refresh_failure
                            self._send(status, "unavailable", {"Retry-After": retry_after} if retry_after else None)
                            return
                        if parent.config.reject_refresh:
                            self._send(400, {"error": "invalid_grant"})
                            return
                        parent.config._refresh_count += 1
                        self._send(200, {
                            "access_token": parent.config.refreshed_token,
                            "token_type": "Bearer",
                            "expires_in": parent.config.expires_in,
                            "refresh_token": f"{parent.config.refresh_token}-{parent.config._refresh_count}",
                        })
                        return
                    if grant == "urn:ietf:params:oauth:grant-type:device_code":
                        parent.config._device_poll_count += 1
                        if parent.config._device_poll_count <= parent.config.device_pending_polls:
                            self._send(400, {"error": "authorization_pending"})
                            return
                        if parent.config.device_final_error:
                            self._send(400, {"error": parent.config.device_final_error})
                            return
                        self._send(200, {
                            "access_token": parent.config.access_token,
                            "token_type": "Bearer",
                            "expires_in": parent.config.expires_in,
                            **({} if parent.config.refuses_refresh_grant else {"refresh_token": parent.config.refresh_token}),
                        })
                        return
                    self._send(400, {"error": "unsupported_grant_type"})
                    return

                self._send(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self.issuer = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> RunningFakeOAuthServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()
