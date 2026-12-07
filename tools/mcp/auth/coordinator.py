"""MCP OAuth provider customizations and per-server OAuth coordinator."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import anyio

from tools.mcp.auth import flows as _auth_flows
from tools.mcp.auth import storage as _auth_storage
from tools.mcp.auth.flows import OAuthNonInteractiveError, _is_interactive, force_interactive_oauth
from tools.mcp.auth.storage import (
    HermesTokenStorage, OAuthAuthorityUnavailableError, OAuthStorageDetachedError, PoolAuthority,
    _get_token_dir, _load_mcp_server_config, _safe_filename, _storage_fingerprint,
    oauth_identity, remove_oauth_tokens, staged_token_directory,
)
from tools.mcp.models import _sanitize_error

logger = logging.getLogger(__name__)


# Authorization servers that advertise ``authorization_response_iss_parameter_supported`` and then
# omit ``iss`` from the redirect (#111135). Exact issuer match, nothing else is relaxed.
_ISS_OMITTING_ISSUERS = frozenset({"https://api.figma.com"})

# Path-scoped issuers whose redirect ``iss`` is their bare origin (monday.com, #96107). Exact issuer
# match; every other path issuer keeps the SDK's strict RFC 9207 comparison.
_ORIGIN_ISS_ISSUERS = frozenset({"https://auth.monday.com/mcp"})

# Authorization-server metadata documents the SDK tries in its 401 branch (RFC 8414 / OIDC discovery).
_ASM_DISCOVERY_PATHS = ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration")
_DISCOVERY_CONTEXT_LEAD = "Could not read authorization-server metadata"

# A concrete Entra tenant endpoint as it appears in an RFC 9207 ``iss``: same front door and ``/v2.0``
# path shape as the ``{tenantid}`` template, with the tenant spelled out (a GUID on the tenant-specific
# endpoint, or the encoded placeholder itself).
_ENTRA_TENANT_ENDPOINT_RE = re.compile(r"^https://login\.microsoftonline\.com/[^/]+/v2\.0/?$")

_authorization_requested = contextvars.ContextVar("_mcp_oauth_authorization_requested", default=False)


@contextmanager
def request_authorization() -> Generator[None, None, None]:
    """Authorize even when the server never challenges: Google's hosted Gmail/Calendar/Drive MCP servers
    answer ``initialize`` and ``tools/list`` anonymously and only want a token for ``tools/call``, so the
    login probe never saw the 401 that starts the SDK flow and ended with no token (#89412, #137289).

    Inside this block the first anonymous 2xx resource response is handed to the SDK as a bare 401, so
    the full SDK flow (PRM/ASM discovery, issuer checks, registration, consent, token exchange) runs
    unchanged. A ContextVar, like ``force_interactive_oauth``, so it reaches the MCP event-loop thread;
    background connects never set it."""
    token = _authorization_requested.set(True)
    try:
        yield
    finally:
        _authorization_requested.reset(token)


@contextmanager
def interactive_login() -> Generator[None, None, None]:
    """The login mode of every interactive MCP sign-in: ``hermes mcp login``, the dashboard's
    ``/api/mcp/{name}/oauth/start`` worker and the Desktop/TUI gateway's ``mcp.oauth.*`` sessions.
    The user is present (no TTY needed) and the sign-in starts even on a server that never
    challenges; one seam, so no surface can drift back to waiting for a 401 (#89412)."""
    with force_interactive_oauth(), request_authorization():
        yield


def _default_auth_request_user_agent() -> str:
    """``Hermes-Agent/<version>`` for SDK-built OAuth requests that would otherwise carry no User-Agent at
    all; versioned so an operator debugging a WAF block can tell which client they are looking at."""
    from hermes_cli.version_info import get_version_info
    return f"Hermes-Agent/{get_version_info().base_version}"


DEFAULT_AUTH_REQUEST_USER_AGENT = _default_auth_request_user_agent()


def stamp_default_user_agent(request):
    """Give an SDK-built OAuth request (discovery, registration, token) a User-Agent if it has none.

    The SDK builds those as bare ``httpx.Request`` objects and sends them through ``client.send()``,
    which never merges the client's default headers, so they leave with NO ``User-Agent`` at all.
    WAF-fronted authorization servers (www.tradingview.com, coda.io) answer 403 to header-less
    requests while curl and a plain ``client.get()`` get 200 — the metadata document is then "not
    found", the SDK falls back to guessing ``/register`` and ``/authorize`` on the MCP host, and the
    user sees ``Registration failed: 404`` (#113771). Only an absent header is filled, so a
    configured ``oauth.user_agent`` (token requests) still wins."""
    if "user-agent" not in request.headers:
        request.headers["User-Agent"] = DEFAULT_AUTH_REQUEST_USER_AGENT
    return request


def _asm_discovery_failure(response) -> str | None:
    """``"<status> from <url>"`` when *response* is a failed authorization-server metadata fetch."""
    req = getattr(response, "request", None)
    status = getattr(response, "status_code", None)
    if req is None or status is None or 200 <= status < 300:
        return None
    url = str(req.url)
    return f"{status} from {url}" if any(p in url for p in _ASM_DISCOVERY_PATHS) else None


def _with_discovery_context(exc: Exception, failures: list[str]):
    """Re-shape a registration error raised after every metadata fetch failed: lead with the discovery
    failure, since the 404 on the guessed ``/register`` URL is only its consequence (#113771)."""
    return type(exc)(f"{_DISCOVERY_CONTEXT_LEAD} ({'; '.join(failures)}); dynamic client registration "
                     f"then fell back to a guessed endpoint on the MCP host and failed: {exc}")


class _RefreshCompletedByPeer(Exception):
    """Restart the SDK auth flow: a peer rotated the grant we were about to present."""

def _metadata_issuer(context: Any) -> str | None:
    """Discovered authorization-server issuer from the SDK auth context, without trailing slash."""
    meta = getattr(context, "oauth_metadata", None)
    issuer = getattr(meta, "issuer", None) if meta is not None else None
    return (str(issuer).rstrip("/") or None) if issuer else None


def metadata_issued_by_origin(metadata: Any, auth_server_url: str | None, response: Any) -> bool:
    """Whether *metadata* may stand in for the exact-issuer match of RFC 8414 §3.3 because it is the
    document of the path-scoped authorization server *auth_server_url* and names that server's origin.

    The issuer check stops a party controlling a path or a sibling host from making the client accept
    endpoints of a different authorization server (RFC 8414 §3.3, RFC 9728 §3.3). This narrow shape keeps
    that boundary: *response* must be the document fetched directly (no redirect) from the RFC 8414 §3.1
    well-known URL DERIVED from the advertised identifier, ``<origin>/.well-known/oauth-authorization-server
    <path>`` — a location only the origin's operator controls — and its ``issuer`` must be exactly that
    origin, i.e. the advertised server is ``issuer + path``. ``response.url`` is the URL the body was
    actually read from (the final request after any followed redirect), so a redirected document never
    matches. Whoever can publish that document already
    controls the origin's well-known tree, so accepting it grants a path-controlling attacker nothing.
    Strava's MCP connector publishes exactly this pair (#116233). Anything else (another origin, a
    different path, the root or OIDC fallback documents, a redirect target) still goes through the
    exact-string check."""
    from urllib.parse import urlsplit
    if not auth_server_url:
        return False
    parts = urlsplit(auth_server_url)
    path = parts.path.rstrip("/")
    if (not path or ".." in path.split("/") or parts.username is not None or parts.query or parts.fragment
            or response.status_code != 200):
        return False
    origin = f"{parts.scheme}://{parts.netloc}"
    derived = f"{origin}/.well-known/oauth-authorization-server{path}"
    return str(response.url) == derived and str(metadata.issuer).rstrip("/") == origin


_ENTRA_MULTI_TENANT_SERVERS = frozenset({
    "https://login.microsoftonline.com/common/v2.0",
    "https://login.microsoftonline.com/organizations/v2.0",
})
_ENTRA_TENANT_TEMPLATE_ISSUER = "https://login.microsoftonline.com/{tenantid}/v2.0"


def entra_issuer_template_matches(metadata: Any, auth_server_url: str | None) -> bool:
    """Whether *metadata* is the document of a known Entra multi-tenant endpoint whose ``issuer``
    is the documented ``{tenantid}`` template instead of a concrete identifier.

    Entra's ``/common`` and ``/organizations`` endpoints return
    ``https://login.microsoftonline.com/{tenantid}/v2.0`` as the issuer of their OIDC metadata — the
    placeholder is only substituted on the tenant-specific endpoint — so the exact-string comparison
    of RFC 8414 §3.3 rejects Microsoft-hosted MCP servers (Sentinel, #132730) that advertise one of
    these authorization servers. The boundary stays as narrow as the document's own claim: the
    advertised server must be exactly one of the two Entra multi-tenant endpoints, and the issuer
    must be exactly the template on that same host — ``str(AnyHttpUrl)`` percent-encodes the braces
    (``%7Btenantid%7D``), so the comparison decodes one level and accepts both spellings. A
    different host, port, path or placeholder still fails the exact-string check, and whoever can
    publish the document on ``login.microsoftonline.com`` already controls that origin."""
    if not auth_server_url or str(auth_server_url).rstrip("/") not in _ENTRA_MULTI_TENANT_SERVERS:
        return False
    issued = unquote(str(getattr(metadata, "issuer", "") or ""))
    return issued.rstrip("/") == _ENTRA_TENANT_TEMPLATE_ISSUER


def _join_authorization_endpoint_query(
    authorization_endpoint: str,
    authorization_url: str,
) -> str:
    """Join SDK-generated OAuth parameters onto a discovered endpoint.

    MCP SDK 2.0 appends ``?`` unconditionally. Preserve the endpoint's raw
    query and fragment while moving generated parameters into the query. An
    identical RFC 8707 ``resource`` already supplied by the endpoint wins;
    distinct resource values remain repeated as the RFC permits.
    """
    generated_prefix = f"{authorization_endpoint}?"
    if not authorization_url.startswith(generated_prefix):
        return authorization_url

    generated_query = authorization_url[len(generated_prefix):]
    endpoint = urlsplit(authorization_endpoint)
    existing_resources = {
        value
        for key, value in parse_qsl(endpoint.query, keep_blank_values=True)
        if key == "resource"
    }
    generated_params = [
        (key, value)
        for key, value in parse_qsl(generated_query, keep_blank_values=True)
        if key != "resource" or value not in existing_resources
    ]
    encoded_generated = urlencode(generated_params)
    replaced = {key for key, _ in generated_params if key != "resource"}
    merged_query = "&".join(segment for segment in endpoint.query.split("&")
                            if segment and unquote(segment.split("=", 1)[0].replace("+", " ")) not in replaced)
    if merged_query and encoded_generated:
        merged_query += "&"
    merged_query += encoded_generated
    return urlunsplit(
        (endpoint.scheme, endpoint.netloc, endpoint.path, merged_query, endpoint.fragment)
    )


async def _perform_authorization_code_grant_with_compatible_query(
    provider: Any,
    parent_method: Any,
):
    """Run the SDK grant while repairing its authorization URL."""
    original_redirect_handler = provider.context.redirect_handler
    metadata = provider.context.oauth_metadata
    authorization_endpoint = (
        str(metadata.authorization_endpoint)
        if metadata is not None and metadata.authorization_endpoint
        else None
    )
    if original_redirect_handler is None or authorization_endpoint is None:
        return await parent_method()

    async def redirect_handler(authorization_url: str) -> None:
        await original_redirect_handler(
            _join_authorization_endpoint_query(
                authorization_endpoint,
                authorization_url,
            )
        )

    provider.context.redirect_handler = redirect_handler
    try:
        return await parent_method()
    finally:
        if provider.context.redirect_handler is redirect_handler:
            provider.context.redirect_handler = original_redirect_handler


def redirect_iss_for_issuer(context: Any, iss: str | None) -> str | None:
    """The discovered issuer when redirect *iss* names it in a tolerated other shape, else None (the
    SDK's strict check then decides): the origin of a documented path-scoped issuer (monday.com, #96107), or a
    concrete Entra tenant endpoint for the ``{tenantid}`` template (#132730)."""
    meta = getattr(context, "oauth_metadata", None)
    issuer = str(getattr(meta, "issuer", "") or "")
    if not iss or not issuer or iss == issuer:
        return None
    if entra_issuer_template_matches(meta, str(getattr(context, "auth_server_url", "") or "")):
        return issuer if _ENTRA_TENANT_ENDPOINT_RE.match(str(iss)) else None
    parts = urlsplit(issuer)
    if issuer.rstrip("/") in _ORIGIN_ISS_ISSUERS and iss.rstrip("/") == f"{parts.scheme}://{parts.netloc}":
        return issuer
    return None


def google_offline_access_params(context: Any) -> dict[str, str]:
    """Parameters that ask the authorization server for a refresh token Google-style: Google issues
    one only when the authorization request carries ``access_type=offline`` — its idiom where OIDC
    servers use the ``offline_access`` scope that MCP discovery would advertise — so without the
    parameter the grant ends with the short-lived access token and every later reconnect (a gateway
    process, cron) fails back to an interactive login it cannot perform (#117510). Empty for every
    other issuer, whose requests keep the SDK-built parameters untouched."""
    from urllib.parse import urlsplit
    issuer = _metadata_issuer(context)
    if issuer is None or urlsplit(issuer).netloc != "accounts.google.com":
        return {}
    return {"access_type": "offline"}


def bind_issuer_from_context(context: Any) -> None:
    """Record the discovered issuer so the next ``storage.set_tokens`` (exchange or refresh) carries
    it. No-op when metadata is not discovered yet or storage is not Hermes'."""
    storage = getattr(context, "storage", None)
    issuer = _metadata_issuer(context)
    if isinstance(storage, HermesTokenStorage) and issuer:
        storage.bind_issuer(issuer)


def enforce_refresh_token_issuer(context: Any) -> None:
    """Refuse to reuse a refresh token minted by a different issuer.

    The authorization server discovered for an MCP server can change (DNS takeover, protected-resource
    metadata edit, server migration); sending the stored refresh token to the new issuer hands it a
    long-lived credential. On mismatch the refresh token is stripped (memory + disk) while an unexpired
    access token stays usable; full re-authorization happens at expiry. Token files predating the field
    adopt the current issuer once rather than forcing a re-login. Runs after ``_initialize`` restored
    tokens + metadata, before the SDK's ``can_refresh_token()`` decision."""
    storage = getattr(context, "storage", None)
    tokens = getattr(context, "current_tokens", None)
    if not isinstance(storage, HermesTokenStorage) or tokens is None or not getattr(tokens, "refresh_token", None):
        return
    current = _metadata_issuer(context)
    if current is None:
        return
    stored = (storage.loaded_issuer or "").rstrip("/") or None
    if stored is None:
        storage.stamp_issuer(current)
        return
    if stored != current:
        logger.warning("MCP OAuth: authorization server issuer changed (%s -> %s); dropping the stored "
                       "refresh token rather than sending it to a different issuer", stored, current)
        storage.strip_refresh_token()
        tokens.refresh_token = None


def prepare_oauth_config(server_name: str, server_url: str, oauth_config: dict | None, *,
                         token_dir: str | Path | None = None,
                         requested: dict | None = None) -> tuple[dict, HermesTokenStorage]:
    """Copy the ``oauth:`` block, apply provider defaults, open its token storage. The copy
    matters: later steps record ``_resolved_port`` / ``_cimd_url`` in the dict, which must
    never leak back into the caller's config. ``token_dir`` pins an already-resolved pool (the
    manager's cached entry) instead of resolving it from the current config again."""
    cfg = dict(oauth_config or {})
    identity = _auth_storage.grant_identity(server_url, cfg)  # before defaults: the identity is the config's
    _auth_flows.apply_oauth_provider_defaults(cfg, server_name=server_name, server_url=server_url)
    storage = HermesTokenStorage(server_name, token_dir=token_dir, requested=requested)
    storage.bind_identity(identity)
    return cfg, storage


def build_provider_kwargs(cfg: dict, storage: HermesTokenStorage, *, ssh_proxy_hint: bool) -> dict[str, Any]:
    port = _auth_flows._configure_callback_port(cfg, storage)
    client_metadata = _auth_flows._build_client_metadata(cfg)
    _auth_flows._maybe_preregister_client(storage, cfg, client_metadata)
    redirect_uri = (cfg.get("redirect_uri") or None) if ssh_proxy_hint else None
    return {
        "client_metadata": client_metadata,
        "storage": storage,
        "redirect_handler": _auth_flows._make_redirect_handler(port, redirect_uri=redirect_uri, redirect_host=cfg.get("redirect_host")),
        "callback_handler": _auth_flows._make_callback_waiter(port, cfg.get("_cimd_url"), timeout=float(cfg.get("timeout", 300))),
        "token_user_agent": _auth_flows.token_request_user_agent(cfg),
        "oauth_flow": cfg.get("flow", "browser"),
        **_auth_flows.cimd_provider_kwargs(cfg),
    }


if TYPE_CHECKING:
    from mcp.client.auth.oauth2 import OAuthClientProvider as _SDKOAuthClientProvider
    _SDK_AVAILABLE = True
else:
    try:
        from mcp.client.auth.oauth2 import OAuthClientProvider as _SDKOAuthClientProvider
        _SDK_AVAILABLE = True
    except ImportError:
        _SDKOAuthClientProvider = object
        _SDK_AVAILABLE = False


def _config_fingerprint(oauth_config: Optional[dict]) -> str:
    if not oauth_config:
        return ""
    try:
        raw = json.dumps(oauth_config, sort_keys=True, default=str).encode("utf-8")
    except TypeError:
        raw = repr(oauth_config).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class _ProviderEntry:
    server_url: str
    oauth_config: Optional[dict]
    config_fingerprint: str = ""
    provider: Optional[Any] = None
    last_mtime_ns: int = 0
    pool_path: str = ""
    transport: str | None = None
    last_version: tuple = ()
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_401: dict[str, asyncio.Future[bool]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_fingerprint:
            self.config_fingerprint = _config_fingerprint(self.oauth_config)


class HermesMCPOAuthProvider(_SDKOAuthClientProvider):
    _hermes_logger = logger
    _hermes_detached = False
    _hermes_authority: _auth_storage.PoolAuthority | None = None

    def __init__(
        self,
        *args: Any,
        token_user_agent: str | None = None,
        oauth_flow: str = "browser",
        server_name: str = "",
        preregistered: bool = False,
        hermes_home: str = "",
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        # mcp 2.x uses a task-owned anyio.Lock held across the yielded request; HTTPX may close from another task.
        self.context.lock = anyio.Semaphore(1, max_value=1)  # ty: ignore[invalid-assignment]  # intentional Semaphore drop-in for task-owned anyio.Lock across cross-task HTTPX close
        self._hermes_oauth_flow = oauth_flow
        self._hermes_token_user_agent = token_user_agent
        self._hermes_configured_scope = getattr(self.context.client_metadata, "scope", None) or None
        self._hermes_challenge_scope: str | None = None
        self._hermes_server_name = server_name
        self._hermes_home = hermes_home
        self._hermes_preregistered = preregistered

    def _hermes_storage(self):
        return self.context.storage if isinstance(self.context.storage, HermesTokenStorage) else None

    def _log_nonfatal(self, what: str, exc: BaseException) -> None:
        logger.debug("MCP OAuth '%s': %s failed (non-fatal): %s", self._hermes_server_name, what, exc)

    async def _initialize(self) -> None:
        await super()._initialize()
        storage = self._hermes_storage()
        if storage is not None and self.context.oauth_metadata is None:
            meta = storage.load_oauth_metadata()
            if meta is not None:
                self.context.oauth_metadata = meta
        enforce_refresh_token_issuer(self.context)
        tokens = self.context.current_tokens
        if tokens is not None and tokens.expires_in is not None:
            if tokens.expires_in <= 0:
                self.context.token_expiry_time = time.time() - 1
            else:
                self.context.update_token_expiry(tokens)
        if tokens is not None and self.context.oauth_metadata is None:
            try:
                await self._prefetch_oauth_metadata()
            except Exception as exc:
                self._log_nonfatal("pre-flight metadata discovery", exc)
            else:
                enforce_refresh_token_issuer(self.context)

    def _hermes_pin_configured_scope(self) -> None:
        """Request exactly ``oauth.scope`` when it is set. Scopes the SDK would add from ``scopes_supported``
        are dropped (logged); scopes the server's 401/403 challenge *demands* beyond it fail closed, so a
        step-up never opens a broader consent screen than the operator configured."""
        pinned, challenge = self._hermes_configured_scope, self._hermes_challenge_scope
        self._hermes_challenge_scope = None
        if not pinned:
            return
        demanded = sorted(set((challenge or "").split()) - set(pinned.split()))
        if demanded:
            from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
            raise OAuthFlowError(f"MCP server demands scopes outside the configured oauth.scope ({' '.join(demanded)}); "
                                 "not requesting them. Add them to oauth.scope if you mean to grant them.")
        dropped = sorted(set((self.context.client_metadata.scope or "").split()) - set(pinned.split()))
        if dropped:
            self._hermes_logger.info("MCP OAuth: requesting the configured oauth.scope only; not requesting %s",
                                     " ".join(dropped))
        self.context.client_metadata.scope = pinned

    async def _perform_authorization(self):
        info = self.context.client_info
        grants = getattr(info, "grant_types", None) or []
        if (getattr(self, "_hermes_oauth_flow", "browser") == "device"
                or ("urn:ietf:params:oauth:grant-type:device_code" in grants and "authorization_code" not in grants)):
            from tools.mcp.auth.flows import OAuthNonInteractiveError
            raise OAuthNonInteractiveError(
                "MCP device authorization requires `hermes mcp login <server> --flow device`; "
                "background reconnects cannot start a device login")
        self._hermes_pin_configured_scope()
        self._tolerate_missing_iss_for_known_server()
        self._normalize_redirect_iss()
        self._request_google_offline_access()
        return await super()._perform_authorization()

    def _normalize_redirect_iss(self) -> None:
        """Rewrite a redirect ``iss`` that names the discovered issuer in a shape the SDK's RFC 9207
        string check refuses, before that check runs. One wrapper, installed once per provider; the
        rules (``redirect_iss_for_issuer``) read the discovered metadata at call time:

        - monday.com's metadata names the path-scoped issuer ``https://auth.monday.com/mcp`` and its
          redirect carries ``iss=https://auth.monday.com``, so the code the user just consented to was
          rejected (#96107). For the documented issuers in ``_ORIGIN_ISS_ISSUERS`` only, an ``iss``
          that is exactly the issuer's origin is accepted.
        - Entra's multi-tenant documents name the ``{tenantid}`` template (``entra_issuer_template_matches``)
          while a redirect ``iss`` would carry the concrete tenant endpoint (#132730).

        The mix-up defense RFC 9207 exists for is between authorization servers on different origins;
        any other issuer, an ``iss`` on another origin or path, and a missing ``iss`` keep the strict rule."""
        inner = self.context.callback_handler
        if inner is None or getattr(inner, "_hermes_redirect_iss", False):
            return

        async def _with_normalized_iss():
            result = await inner()
            iss = getattr(result, "iss", None)
            issuer = redirect_iss_for_issuer(self.context, iss)
            if issuer is not None:
                self._hermes_logger.warning("MCP OAuth: redirect iss %s names the discovered issuer %s in another "
                                            "shape; accepting it for that issuer", iss, issuer)
                result = result.model_copy(update={"iss": issuer})
            return result

        _with_normalized_iss._hermes_redirect_iss = True  # ty: ignore[missing-attribute]  # idempotency marker read via getattr on wrapped handler
        self.context.callback_handler = _with_normalized_iss

    async def _perform_authorization_code_grant(self):
        return await _perform_authorization_code_grant_with_compatible_query(
            self,
            super()._perform_authorization_code_grant,
        )

    def _tolerate_missing_iss_for_known_server(self) -> None:
        """Figma advertises ``authorization_response_iss_parameter_supported`` and then omits ``iss``
        from the redirect, so the SDK's RFC 9207 check rejects every valid code (#111135). For that
        one issuer only, fill a missing ``iss`` with the discovered issuer and warn; a present-but-
        different ``iss`` still fails the SDK check, and every other server keeps the strict rule."""
        issuer = _metadata_issuer(self.context)
        if issuer not in _ISS_OMITTING_ISSUERS:
            return
        inner = self.context.callback_handler
        if inner is None:
            return

        async def _fill_iss():
            result = await inner()
            if getattr(result, "iss", None) is None and getattr(result, "code", None) and self.context.oauth_metadata is not None:
                self._hermes_logger.warning(
                    "MCP OAuth: %s omitted the iss parameter it advertises; accepting the redirect for that issuer only", issuer)
                result = result.model_copy(update={"iss": str(self.context.oauth_metadata.issuer)})
            return result

        self.context.callback_handler = _fill_iss

    def _request_google_offline_access(self) -> None:
        """Wrap the redirect handler so Google's authorization URL asks for a refresh token (#117510).

        ``access_type=offline`` is what makes Google issue one at all, and ``prompt=consent`` is what
        makes it re-issue one on repeat logins (the first consent already spent the grant); MCP
        discovery advertises neither. The SDK builds the URL itself, so the two parameters are
        appended here — never overwriting values already present in the query. Wraps once: every
        authorization runs through here, and the wrapper reads the issuer at call time."""
        inner = self.context.redirect_handler
        if inner is None or getattr(inner, "_hermes_offline_access", False):
            return
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        async def _with_offline_access(authorization_url: str) -> None:
            params = google_offline_access_params(self.context)
            if not params:
                await inner(authorization_url)
                return
            parts = urlsplit(authorization_url)
            query = dict(parse_qsl(parts.query, keep_blank_values=True))
            query.update(params)
            query.setdefault("prompt", "consent")
            await inner(urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)))

        _with_offline_access._hermes_offline_access = True  # ty: ignore[missing-attribute]  # idempotency marker read via getattr on wrapped handler
        self.context.redirect_handler = _with_offline_access

    async def _hermes_accept_origin_issued_metadata(self, response):
        """Accept an authorization server's metadata document whose ``issuer`` differs from the advertised
        identifier only in a shape the SDK's exact-string check (RFC 8414 §3.3) refuses: a path-scoped
        server naming its origin (see ``metadata_issued_by_origin``, Strava #116233), a root issuer
        spelled with the trailing slash on one side only (Otter.ai advertises ``https://otter.ai/`` and its
        document names ``https://otter.ai``, #132233), which the SDK's own ``issuers_match`` treats as
        one server but applies only on the legacy no-PRM path, or the ``{tenantid}`` template of a known
        Entra multi-tenant endpoint (see ``entra_issuer_template_matches``, Sentinel #132730).

        The SDK validates inside its Step 2 loop right after reading the response, so the document is
        installed on the context here and the SDK is handed an empty 204: ``handle_auth_metadata_response``
        reads that as "stop trying", leaving the installed document in place. ``auth_server_url`` is left
        untouched, so the SEP-2352 credential binding still uses the advertised identifier (stable across
        runs), while the RFC 9207 ``iss`` check and Hermes' refresh-token binding use the document's issuer.
        Every other response goes back to the SDK unchanged, including its issuer check."""
        # This compatibility shim is only for authorization-server metadata
        # responses. Never consume arbitrary 200 responses here: MCP resource
        # responses may be long-lived SSE streams (for example GET /v2/mcp),
        # and response.aread() would wait for that stream to end while holding
        # the OAuth state semaphore.
        req = getattr(response, "request", None)
        request_path = urlsplit(str(req.url)).path if req is not None else ""
        # The SDK's last discovery URL appends OIDC's suffix to a path issuer; Entra serves only that form.
        advertised_server = getattr(getattr(self, "context", None), "auth_server_url", None)
        oidc_appended = f"{str(advertised_server or '').rstrip('/')}/.well-known/openid-configuration"
        if not (any(request_path == base or request_path.startswith(f"{base}/") for base in _ASM_DISCOVERY_PATHS)
                or (req is not None and str(req.url) == oidc_appended)):
            return response

        from mcp.shared.auth import OAuthMetadata
        from pydantic import ValidationError
        try:
            metadata = OAuthMetadata.model_validate_json(await response.aread())
        except ValidationError:
            return response
        from mcp.client.auth.utils import issuers_match
        advertised, issuer = self.context.auth_server_url, str(metadata.issuer)
        if metadata_issued_by_origin(metadata, advertised, response):
            relation = "is the origin of"
        elif advertised and issuer != advertised and issuers_match(issuer, advertised):
            relation = "differs only by the root trailing slash from"
        elif entra_issuer_template_matches(metadata, advertised):
            relation = "is the Entra {tenantid} template of"
        else:
            return response
        self._hermes_logger.info("MCP OAuth: accepting authorization-server metadata from %s whose issuer %s %s "
                                 "the advertised server %s", response.url, issuer, relation, advertised)
        self.context.oauth_metadata = metadata
        return type(response)(204, request=response.request)

    async def _hermes_challenge_unauthenticated(self, response):
        """Inside ``request_authorization``, answer an anonymous 2xx resource response as a bare 401 so
        the SDK authorizes a server that never challenges; every other response passes unchanged.

        httpx reads the replaced response to the end before it sends the SDK's next request, and an
        anonymous ``text/event-stream`` answer may stay open indefinitely, which would hold discovery
        until the server hangs up. Its body is discarded here, so the connection is released now and
        httpx reads an empty body."""
        status = getattr(response, "status_code", None)
        if (not _authorization_requested.get() or status is None or not 200 <= status < 300
                or self.context.is_token_valid()):
            return response
        self._hermes_logger.info("MCP OAuth: %s answered without requiring a token; starting the requested "
                                 "authorization anyway", self.context.server_url)
        from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- tools.mcp.connection imports the MCP SDK lazily
        await response.stream.aclose()
        response.stream = sdk_httpx().ByteStream(b"")
        return type(response)(401, request=response.request)

    def _hermes_pin_registration_scope(self, out):
        """Dynamic client registration sends ``client_metadata.scope`` as the SDK's scope selection just
        set it (the challenge or the server's whole ``scopes_supported``), before ``_perform_authorization``
        pins it, so the registered client would claim every scope. The SDK's registration request is
        rebuilt with ``oauth.scope``; a challenge demanding more fails closed before anything registers."""
        if not self._hermes_configured_scope or self.context.client_info is not None or out.method != "POST":
            return out
        from mcp.client.auth.utils import create_client_registration_request  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module

        base = self.context.get_authorization_base_url(self.context.server_url)

        def registration():
            return create_client_registration_request(self.context.oauth_metadata, self.context.client_metadata, base)

        if registration().url != out.url:
            return out
        self._hermes_pin_configured_scope()
        return registration()

    async def _hermes_inspect_response(self, request, out, sent, discovery_failures: list[str]):
        """The response the SDK sees for *out*: a resource challenge records its scope demand, a
        discovery failure is collected for the error message, an anonymous resource success may become
        a synthetic 401, and a metadata document may be accepted in a tolerated issuer shape."""
        if out is request and getattr(sent, "status_code", None) in (401, 403):
            from mcp.client.auth.utils import extract_scope_from_www_auth  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
            self._hermes_challenge_scope = extract_scope_from_www_auth(sent)
        failure = _asm_discovery_failure(sent)
        if failure:
            discovery_failures.append(failure)
        elif out is request:
            sent = await self._hermes_challenge_unauthenticated(sent)
        elif getattr(sent, "status_code", None) == 200:
            sent = await self._hermes_accept_origin_issued_metadata(sent)
        return sent

    def _prepare_token_request(self, request):
        """Stamp a token/refresh request's User-Agent: the configured ``oauth.user_agent`` when set,
        else the shared ``Hermes-Agent/<version>`` default. These requests are built by hand — the
        SDK's ``_exchange_token_authorization_code``/``_refresh_token`` and ``tools.mcp.auth.flows``
        — and travel through ``client.send()``, which never merges the client's default headers, so
        without a stamp the POST leaves with NO ``User-Agent`` at all and a WAF-fronted authorization
        server answers 403 (#115329)."""
        ua = getattr(self, "_hermes_token_user_agent", None)
        if ua:
            request.headers["User-Agent"] = ua
        return stamp_default_user_agent(request)

    def _coerce_client_secret_post(self) -> None:
        """Same rule as ``HermesTokenStorage._coerce_secret_auth_method``, applied to the
        in-memory client info BEFORE the SDK builds a token-endpoint request from it."""
        info = self.context.client_info
        if not info:
            return
        from mcp.shared.auth import OAuthClientInformationFull
        data = info.model_dump(mode="json", exclude_none=True)
        if HermesTokenStorage._coerce_secret_auth_method(data):
            self.context.client_info = OAuthClientInformationFull.model_validate(data)

    async def _exchange_token_authorization_code(self, *args: Any, **kwargs: Any):
        self._coerce_client_secret_post()
        return self._prepare_token_request(await super()._exchange_token_authorization_code(*args, **kwargs))

    _hermes_fence: int | None = None

    async def _refresh_token(self):
        """Take the refresh fence, then build the request from the token we own.

        The fence is acquired BEFORE the final read of the refresh token and is
        released only after _handle_refresh_response has persisted the
        replacement, so one refresh generation is consumed by exactly one
        process. See tools.mcp.oauth.acquire_refresh_fence for the interleaving this
        closes.

        Holding a lock across ``yield`` in the SDK's generator-based auth flow
        is safe here because the SDK already serializes the whole flow under
        ``self.context.lock``: the generator is always driven to completion (or
        aborted) by one task, and async_auth_flow cannot interleave two
        refreshes inside one process.
        """
        self._coerce_client_secret_post()
        await self._hermes_acquire_refresh_fence()
        try:
            self._hermes_assert_authority()
            candidate = await self._hermes_rotated_candidate()
            if candidate is not None:
                if not self._hermes_install_disk_pair(candidate):
                    raise _RefreshCompletedByPeer
                if self._hermes_live_ttl() and self.context.is_token_valid():
                    raise _RefreshCompletedByPeer
            return self._prepare_token_request(await super()._refresh_token())
        except BaseException:
            await self._hermes_release_refresh_fence()
            raise

    def _hermes_live_ttl(self) -> bool:
        """True when the installed token is not known to be past due.

        Storage clamps a past-due token to ``expires_in == 0`` on read (see
        HermesTokenStorage.get_tokens); the SDK's is_token_valid() compares
        ``time.time() <= expiry`` and still reports True for that boundary,
        which would make us adopt a token the server rejects immediately.
        ``expires_in`` is optional in RFC 6749: None means no expiry was
        issued, which the SDK treats as valid, so it counts as live here too.
        """
        if self.context.current_tokens is None:
            return False
        exp = getattr(self.context.current_tokens, "expires_in", None)
        return exp is None or int(exp) > 0

    async def _hermes_acquire_refresh_fence(self) -> None:
        """Enter the fence, or let RefreshFenceTimeout abort this attempt.

        Fails closed on purpose: a refresh we are not certain we own must not
        be POSTed. A stale fence from an aborted attempt is replaced rather
        than stacked, so a crashed generator cannot leak ownership.
        """
        from tools.mcp.auth.storage import acquire_refresh_fence

        await self._hermes_release_refresh_fence()
        storage = self.context.storage
        tokens_path = getattr(storage, "_tokens_path", None)
        if tokens_path is None:  # pragma: no cover - non-Hermes storage
            return
        self._hermes_fence = await acquire_refresh_fence(tokens_path())

    async def _hermes_release_refresh_fence(self) -> None:
        """Release the fence if held. Idempotent and never raises."""
        from tools.mcp.auth.flows import release_refresh_fence

        fd, self._hermes_fence = self._hermes_fence, None
        if fd is not None:
            release_refresh_fence(fd)

    async def _hermes_rotated_candidate(self):
        """The on-disk pair, if a peer rotated it past the one we hold.

        A candidate must carry a refresh token different from ours (same
        token: disk has nothing newer) and a non-empty access token. A disk
        entry with no refresh token is never adopted: its access token may
        still be inside its TTL, but taking it trades an explicit reauth now
        for a silent one at expiry with no way to refresh in between.
        ``get_tokens`` already returns None for absent or corrupt files.
        """
        stored = await self.context.storage.get_tokens()
        if stored is None:
            return None
        current = self.context.current_tokens
        stored_refresh = getattr(stored, "refresh_token", None)
        if not stored_refresh or not getattr(stored, "access_token", None):
            return None
        if stored_refresh == getattr(current, "refresh_token", None):
            return None
        return stored

    def _hermes_install_disk_pair(self, tokens) -> bool:
        """Publish a disk pair to the context and re-run issuer binding on it.

        Returns False when the enforcer strips the refresh token (the pair was
        minted by a different issuer): there is nothing left to refresh with,
        and each caller decides what that means for its own flow.
        """
        self.context.current_tokens = tokens
        self.context.update_token_expiry(tokens)
        enforce_refresh_token_issuer(self.context)
        return bool(getattr(self.context.current_tokens, "refresh_token", None))

    def _hermes_assert_authority(self) -> None:
        """Fail closed when the pool's owner has withdrawn this provider's right to it (another process
        may have done so: the check reads the on-disk tombstone and config, not in-memory state).
        Drops the in-memory grant too, so nothing already loaded can still be presented."""
        if self._hermes_authority is None:
            return
        verdict = self._hermes_authority.revocation()
        if verdict is None:
            return
        reason, permanent = verdict
        name = self._hermes_authority.server_name
        if not permanent:
            # Unknown is not revoked: fail this request closed, keep the provider, retry next time.
            raise OAuthAuthorityUnavailableError(f"MCP OAuth '{name}': {reason}")
        self.context.clear_tokens()
        self._hermes_detached = True
        raise OAuthStorageDetachedError(f"MCP OAuth '{name}': {reason}; reconnect to build a fresh provider")

    async def _store_tokens(self, token_response) -> None:
        if self._hermes_fence is None and self._hermes_authority is not None:
            # A fresh authorization (not a refresh, which already holds the fence and re-proved
            # authority under it): write only while the fence excludes an owner's revocation, and only
            # if authority still stands — a grant minted after withdrawal must not land in the pool.
            await self._hermes_acquire_refresh_fence()
            try:
                self._hermes_assert_authority()
                await self._hermes_store_tokens(token_response)
            finally:
                await self._hermes_release_refresh_fence()
            return
        await self._hermes_store_tokens(token_response)

    async def _hermes_store_tokens(self, token_response) -> None:
        self.context.current_tokens = token_response
        self.context.update_token_expiry(token_response)
        bind_issuer_from_context(self.context)
        await self.context.storage.set_tokens(token_response)

    async def _handle_token_response(self, response):
        """Accept any 2xx token response; a 2xx body (it carries the tokens) never reaches an error.

        A non-2xx body carries no tokens and is the only clue to WHY the exchange failed — a WAF's
        HTML "Request blocked" page vs the issuer's ``invalid_grant`` JSON (#115329) — so a short,
        tag-stripped, redacted excerpt rides along with the status."""
        from mcp.client.auth.oauth2 import OAuthTokenError
        if not (200 <= response.status_code < 300):
            excerpt = " ".join(re.sub(r"<[^>]+>", " ", response.text).split())[:200]
            raise OAuthTokenError(f"Token exchange failed ({response.status_code}): {_sanitize_error(excerpt)}".rstrip(": "))
        from httpx import HTTPError
        from mcp.client.auth.utils import handle_token_response_scopes
        try:
            token_response = await handle_token_response_scopes(response)
        except (HTTPError, OAuthTokenError):
            raise OAuthTokenError("Invalid token response") from None
        await self._store_tokens(token_response)

    async def _handle_refresh_response(self, response) -> bool:
        """Accept any 2xx refresh response; never log the body.

        Always releases the refresh fence: this is the single exit point of the
        fenced section, whatever the outcome.
        """
        try:
            return await self._hermes_handle_refresh_response(response)
        finally:
            await self._hermes_release_refresh_fence()

    async def _hermes_handle_refresh_response(self, response) -> bool:
        if not (200 <= response.status_code < 300):
            self._hermes_logger.warning("Token refresh failed: %s", response.status_code)
            if await self._hermes_reload_tokens_after_refresh_failure():
                self._hermes_logger.info(
                    "Recovered a peer-rotated refresh token instead of clearing the session"
                )
                return True
            self.context.clear_tokens()
            return False
        from httpx import HTTPError
        from mcp.shared.auth import OAuthToken
        from pydantic import ValidationError
        try:
            token_response = OAuthToken.model_validate_json(await response.aread())
        except (HTTPError, ValidationError):
            self._hermes_logger.warning("Invalid refresh response: %s", response.status_code)
            self.context.clear_tokens()
            return False
        # RFC 6749 §6: a refresh response may omit refresh_token (AS does not rotate) and scope
        # (unchanged). The SDK's own _handle_refresh_response carries both forward; this override
        # must too, or every non-rotating refresh erases the stored refresh_token and the server
        # dies at the NEXT expiry with a forced browser re-auth (#62333).
        prior = self.context.current_tokens
        if prior is not None:
            if token_response.refresh_token is None:
                token_response.refresh_token = prior.refresh_token
            if token_response.scope is None:
                token_response.scope = prior.scope
        await self._store_tokens(token_response)
        return True

    async def _hermes_reload_tokens_after_refresh_failure(self) -> bool:
        """Re-read tokens from disk after a rejected refresh.

        Returns True only when disk holds a pair that is BOTH different from
        the one we just failed with AND still live. That is the signature of
        a writer outside the fence (an interactive ``hermes mcp login`` or a
        pre-fence Hermes) having rotated the grant between our read and our
        POST -- a recoverable race, not a dead credential.

        Returns False for the genuinely-expired case (nobody wrote a newer
        pair), so the caller still clears state and surfaces the reauth
        prompt.
        """
        candidate = await self._hermes_rotated_candidate()
        if candidate is None:
            return False
        # Publish, then restore on rejection. is_token_valid() reads the
        # context rather than taking a token argument, so the candidate has
        # to be installed to be tested; a losing probe must leave the context
        # exactly as it found it.
        previous_tokens = self.context.current_tokens
        if (
            self._hermes_install_disk_pair(candidate)
            and self._hermes_live_ttl()
            and self.context.is_token_valid()
        ):
            return True
        self.context.current_tokens = previous_tokens
        if previous_tokens is not None:
            self.context.update_token_expiry(previous_tokens)
        return False


    async def _prefetch_oauth_metadata(self) -> None:
        from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- avoid coordinator<->client cycle
        httpx = sdk_httpx()
        if httpx is None:
            return
        from mcp.client.auth.utils import (  # health: allow PLC0415 -- keep mcp SDK lazy on startup
            build_oauth_authorization_server_metadata_discovery_urls,
            build_protected_resource_metadata_discovery_urls,
            create_oauth_metadata_request,
            handle_auth_metadata_response,
            handle_protected_resource_response,
        )
        server_url = self.context.server_url

        async def _send(client, url: str, label: str):
            try:
                return await client.send(stamp_default_user_agent(create_oauth_metadata_request(url)))
            except httpx.HTTPError as exc:
                logger.debug("MCP OAuth '%s': %s discovery to %s failed: %s", self._hermes_server_name, label, url, exc)
                return None

        async def _first_valid(urls: list[str], label: str, parse_fn):
            tasks = [asyncio.create_task(_send(client, url, label)) for url in urls]
            try:
                for idx, task in enumerate(tasks):
                    resp = await task
                    if resp is None:
                        continue
                    done, value = await parse_fn(resp)
                    if done:
                        for tail in tasks[idx + 1:]:
                            tail.cancel()
                        return value
                return None
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        async def _parse_prm(resp):
            prm = await handle_protected_resource_response(resp)
            return (True, prm) if prm else (False, None)

        async def _parse_asm(resp):
            ok, asm = await handle_auth_metadata_response(resp)
            if not ok:
                return True, None
            return (True, asm) if asm else (False, None)

        async with httpx.AsyncClient(timeout=10.0) as client:
            prm_urls = build_protected_resource_metadata_discovery_urls(None, server_url)
            prm = await _first_valid(prm_urls, "PRM", _parse_prm)
            if prm:
                self.context.protected_resource_metadata = prm
                if prm.authorization_servers:
                    self.context.auth_server_url = str(prm.authorization_servers[0])
            asm_urls = build_oauth_authorization_server_metadata_discovery_urls(
                self.context.auth_server_url, server_url
            )
            asm = await _first_valid(asm_urls, "ASM", _parse_asm)
            if asm:
                self.context.oauth_metadata = asm
                storage = self._hermes_storage()
                if storage is not None:
                    storage.save_oauth_metadata(asm)
                logger.debug(
                    "MCP OAuth '%s': pre-flight ASM discovered token_endpoint=%s",
                    self._hermes_server_name,
                    asm.token_endpoint,
                )

    def _persist_oauth_metadata_if_changed(self) -> None:
        meta = self.context.oauth_metadata
        storage = self._hermes_storage()
        if meta is None or storage is None:
            return
        existing = storage.load_oauth_metadata()
        if existing is None or str(existing.token_endpoint) != str(meta.token_endpoint):
            storage.save_oauth_metadata(meta)

    async def _is_invalid_client_at_token_endpoint(self, response: Any) -> bool:
        token_endpoint = getattr(getattr(self.context, "oauth_metadata", None), "token_endpoint", None)
        req = getattr(response, "request", None)
        if not token_endpoint or req is None:
            return False
        try:
            pa, pb = urlsplit(str(req.url)), urlsplit(str(token_endpoint))
        except ValueError:
            return False
        if (pa.scheme, pa.netloc.lower(), pa.path.rstrip("/")) != (
            pb.scheme,
            pb.netloc.lower(),
            pb.path.rstrip("/"),
        ):
            return False
        return re.search(rb"\binvalid_client\b", (await response.aread()).lower()) is not None

    async def _maybe_flag_poisoned_client(self, response: Any) -> None:
        try:
            if (
                self._hermes_preregistered
                or getattr(response, "status_code", None) not in (400, 401)
                or not await self._is_invalid_client_at_token_endpoint(response)
            ):
                return
            storage = self._hermes_storage()
            cimd_url = getattr(self.context, "client_metadata_url", None)
            if cimd_url and getattr(self.context.client_info, "client_id", None) == cimd_url:
                logger.warning(
                    "MCP OAuth '%s': authorization server rejected our Client ID Metadata Document (%s) "
                    "with invalid_client — falling back to dynamic client registration.",
                    self._hermes_server_name,
                    cimd_url,
                )
                self.context.client_metadata_url = None
                if storage is not None:
                    storage.mark_cimd_rejected()
            if storage is not None:
                storage.poison_client_registration()
            self.context.client_info = None
            self._initialized = False
        except Exception as exc:
            self._log_nonfatal("invalid_client detection", exc)

    async def _maybe_reject_fabricated_registration(self, outgoing: Any) -> None:
        meta = getattr(self.context, "oauth_metadata", None)
        if meta is None or getattr(meta, "registration_endpoint", None) or getattr(outgoing, "method", None) != "POST":
            return
        url = outgoing.url
        expected = type(url)(urljoin(self.context.get_authorization_base_url(self.context.server_url), "/register"))
        if (url.scheme, url.host, url.port, url.path) != (expected.scheme, expected.host, expected.port, expected.path):
            return
        from mcp.client.auth.oauth2 import OAuthRegistrationError
        name = self._hermes_server_name
        raise OAuthRegistrationError(
            f"MCP OAuth '{name}': this provider does not support automatic client registration (its authorization "
            f"server advertises no registration_endpoint), so the SDK's fallback would POST {expected} and fail "
            "(Google's hosted Gmail/Drive MCP servers and similar providers return 404 for it). Create an OAuth "
            "client for this provider and add it under config.yaml mcp_servers.<name>.oauth (client_id, "
            f"client_secret), then run `hermes mcp login {name}`."
        )

    async def _drive_sdk_auth_flow(self, request):
        from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from mcp.client.auth.oauth2 import OAuthRegistrationError  # health: allow PLC0415 -- keep mcp SDK lazy on startup

        while True:
            inner = super().async_auth_flow(request)
            discovery_failures: list[str] = []
            try:
                sent, thrown = None, None
                while True:
                    try:
                        if thrown is not None:
                            exc, thrown = thrown, None
                            out = await inner.athrow(exc)
                        elif sent is None:
                            out = await anext(inner)
                        else:
                            out = await inner.asend(sent)
                    except StopAsyncIteration:
                        return
                    except _RefreshCompletedByPeer:
                        break
                    except OAuthRegistrationError as exc:
                        if discovery_failures and self.context.oauth_metadata is None:
                            raise _with_discovery_context(exc, discovery_failures) from exc
                        raise
                    if out is not request:
                        try:
                            out = self._hermes_pin_registration_scope(out)
                        except OAuthFlowError as exc:
                            thrown = exc
                            continue
                        stamp_default_user_agent(out)
                    try:
                        sent = yield out
                    except GeneratorExit:
                        await inner.aclose()
                        raise
                    except BaseException as exc:  # health: allow BLE001 -- forward caller exception into inner SDK auth generator
                        sent, thrown = None, exc
                    else:
                        sent = await self._hermes_inspect_response(request, out, sent, discovery_failures)
            finally:
                await self._hermes_release_refresh_fence()

    async def async_auth_flow(self, request):
        self._hermes_assert_authority()
        if self._hermes_detached:
            raise OAuthStorageDetachedError(
                f"MCP OAuth '{self._hermes_server_name}': provider detached from its token pool "
                "(server removed or re-identified); reconnect to build a fresh one")
        try:
            await get_manager().invalidate_if_disk_changed(self._hermes_server_name, hermes_home=self._hermes_home or None)
        except Exception as exc:
            self._log_nonfatal("pre-flow disk-watch", exc)
        inner = self._drive_sdk_auth_flow(request)
        resource_lock_released = retry_after_concurrent_auth = False
        sent_access_token = None
        try:
            outgoing = await inner.__anext__()
            while True:
                if outgoing is request:
                    tokens = self.context.current_tokens
                    sent_access_token = tokens.access_token if tokens is not None else None
                    self.context.lock.release()
                    resource_lock_released = True
                else:
                    try:
                        await self._maybe_reject_fabricated_registration(outgoing)
                    except Exception:
                        await inner.aclose()
                        raise
                self._hermes_assert_authority()
                incoming = yield outgoing
                if resource_lock_released:
                    await self.context.lock.acquire()
                    resource_lock_released = False
                tokens = self.context.current_tokens
                if (
                    getattr(incoming, "status_code", None) in (401, 403)
                    and self.context.is_token_valid()
                    and tokens is not None
                    and tokens.access_token != sent_access_token
                ):
                    self._add_auth_header(request)
                    await inner.aclose()
                    retry_after_concurrent_auth = True
                    break
                await self._maybe_flag_poisoned_client(incoming)
                outgoing = await inner.asend(incoming)
        except StopAsyncIteration:
            self._persist_oauth_metadata_if_changed()
        finally:
            with anyio.CancelScope(shield=True):
                if resource_lock_released:
                    await self.context.lock.acquire()
                await inner.aclose()
        if retry_after_concurrent_auth:
            self._hermes_assert_authority()
            yield request
            self._persist_oauth_metadata_if_changed()


_HERMES_PROVIDER_CLS: Optional[type] = HermesMCPOAuthProvider if _SDK_AVAILABLE else None


class MCPOAuthManager:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _ProviderEntry] = {}
        self._entries_lock = threading.Lock()
        self._inflight_tasks: set[asyncio.Task] = set()

    def get_or_build_provider(self, server_name: str, server_url: str, oauth_config: Optional[dict], *,
                              transport: Optional[str] = None) -> Optional[Any]:
        """Cached OAuth provider for ``server_name``, built on first use; None if the MCP SDK's OAuth
        support is unavailable or the pool is tombstoned (``remove(..., block_rebuild=True)``).

        Rebuilt when the endpoint, the ``oauth:`` block, or the resolved pool changes. A change that
        keeps the pool (same profile, new endpoint/client) also wipes that pool: the new identity
        must not reload tokens minted for the old one. A change that MOVES the profile off a shared
        root pool evicts only this provider — the root grant stays for root and sibling profiles."""

        key = self._key(server_name)
        requested = {"auth": "oauth", "url": server_url, "oauth": oauth_config, "transport": transport}
        requested_storage = HermesTokenStorage(server_name, hermes_home=key[0], requested=requested)
        requested_pool = requested_storage.pool_path
        requested_config = dict(oauth_config or {})
        if staged_token_directory(requested_pool) is not None:
            # A probe must never install its disposable storage in the live same-profile cache.
            entry = _ProviderEntry(server_url=server_url, oauth_config=requested_config,
                                   pool_path=requested_pool, transport=transport)
            provider = self._build_provider(server_name, entry, key[0])
            if provider is not None:
                provider._hermes_home = key[0]
                provider._hermes_authority = PoolAuthority.capture(requested_pool, key[0], server_name, requested)
            return provider
        with self._entries_lock:
            if requested_storage.rebuild_blocked():
                logger.info("MCP OAuth '%s': provider rebuild blocked after permanent removal", server_name)
                return None
            entry = self._entries.get(key)
            if entry is not None:
                identity_changed = (entry.server_url != server_url
                                    or oauth_identity(entry.oauth_config or {}) != oauth_identity(requested_config))
                if identity_changed or entry.pool_path != requested_pool:
                    logger.info("MCP OAuth '%s': server or OAuth identity changed, discarding cache", server_name)
                    if entry.provider is not None:
                        self._detach_provider(entry.provider)
                    if (identity_changed and entry.pool_path == requested_pool
                            and not requested_storage.holds_grant_for_bound_identity()):
                        # Wipe the old identity's grant, never one already minted for the new
                        # identity (another process may have authorized and saved the edit).
                        HermesTokenStorage(server_name, hermes_home=key[0],
                                           token_dir=Path(entry.pool_path).parent).remove()
                    entry = None
            if entry is not None and (entry.transport != transport or (entry.oauth_config or {}) != requested_config):
                # Same endpoint, client and pool (any pool move was handled above): the grant is still
                # valid for the new transport, flow or export flag, so keep the pool and rebuild the provider.
                entry = None
            if entry is not None and entry.provider is not None and self._provider_revoked(entry.provider):
                # Fenced by a revocation (seen or not yet seen) that another process made; the pool
                # may already hold a new grant for this same identity.
                self._detach_provider(entry.provider)
                if not self._saved_entry_unchanged(entry.provider, server_name, key[0]):
                    # This home's saved entry changed after the provider was built, so the caller's
                    # parameters may predate it. Renewing authority now would bind them to a grant
                    # minted for the new entry. Stay fenced until the caller reloads config.
                    logger.info("MCP OAuth '%s': reconnect predates a saved entry change, staying fenced",
                                server_name)
                    return entry.provider
                logger.info("MCP OAuth '%s': cached provider lost its pool authority, rebuilding", server_name)
                entry.provider = None
            if entry is None:
                entry = self._entries[key] = _ProviderEntry(
                    server_url=server_url, oauth_config=requested_config, pool_path=requested_pool,
                    transport=transport)
            if entry.provider is None:
                entry.provider = self._build_provider(server_name, entry, key[0])
                if entry.provider is not None:
                    entry.provider._hermes_home = key[0]
                    entry.provider._hermes_authority = PoolAuthority.capture(
                        requested_pool, key[0], server_name, requested)
            return entry.provider

    @staticmethod
    def _key(server_name: str, hermes_home: str | Path | None = None) -> tuple[str, str]:
        from hermes_constants import get_hermes_home
        home = Path(hermes_home) if hermes_home is not None else get_hermes_home()
        return (str(home.expanduser().resolve(strict=False)), server_name)

    @staticmethod
    def _clear_provider_oauth_state(provider: Any) -> None:
        """Drop an evicted provider's in-memory tokens and force a storage reload on its next request
        (a live session may keep the object until it reconnects; after a re-auth it must pick up
        the rotated grant rather than present the one it was built with)."""
        provider.context.clear_tokens()
        provider._initialized = False  # private SDK API, stable across pinned versions

    @staticmethod
    def _provider_revoked(provider: Any) -> bool:
        """True when *provider* is fenced or its authority is permanently gone. Authority that only
        cannot be proved right now (an unreadable epoch or config) is not revoked: keep and retry."""
        if getattr(provider, "_hermes_detached", False):
            return True
        authority = getattr(provider, "_hermes_authority", None)
        verdict = authority.revocation() if authority is not None else None
        return verdict is not None and verdict[1]

    @staticmethod
    def _saved_entry_unchanged(provider: Any, server_name: str, home: str) -> bool:
        """True when this home's saved entry is the one *provider* was built against (compared
        disk to disk, so ``${VAR}`` references compare as written)."""
        authority = getattr(provider, "_hermes_authority", None)
        if authority is None:
            return False
        return _storage_fingerprint(_load_mcp_server_config(Path(home), server_name)) == authority.saved_fingerprint

    @staticmethod
    def _detach_provider(provider: Any) -> None:
        """Fence an evicted provider whose pool moved or was tombstoned: it must neither read the pool
        it left nor re-authorize into it. ``async_auth_flow`` refuses every request from then on;
        the owning session reconnects on the config change and builds a fresh provider."""
        MCPOAuthManager._clear_provider_oauth_state(provider)
        provider._hermes_detached = True

    @staticmethod
    def _entry_pool(entry: _ProviderEntry) -> str:
        """The pool a cached entry reads: the live provider's storage wins over the recorded path."""
        storage = getattr(getattr(entry.provider, "context", None), "storage", None)
        pool = getattr(storage, "pool_path", None)
        return pool if isinstance(pool, str) and pool else entry.pool_path

    def _build_provider(self, server_name: str, entry: _ProviderEntry, home_key: str) -> Optional[Any]:
        if _HERMES_PROVIDER_CLS is None:
            logger.warning("MCP OAuth '%s': SDK auth module unavailable", server_name)
            return None
        from tools.mcp.auth.flows import get_dashboard_oauth_flow
        if not _auth_storage._OAUTH_AVAILABLE:
            return None
        cfg, storage = prepare_oauth_config(
            server_name, entry.server_url, entry.oauth_config,
            token_dir=Path(entry.pool_path).parent if entry.pool_path else None,
        )
        if get_dashboard_oauth_flow() is None and not _is_interactive() and not storage.has_cached_tokens():
            raise OAuthNonInteractiveError(
                f"MCP OAuth for '{server_name}': non-interactive environment and no cached tokens found. "
                f"Run `hermes mcp login {server_name}` interactively first to complete initial authorization."
            )
        return _HERMES_PROVIDER_CLS(
            server_name=server_name,
            preregistered=bool(cfg.get("client_id")),
            hermes_home=home_key,
            server_url=entry.server_url,
            **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False),
        )

    def remove(self, server_name: str, *, hermes_home: str | Path | None = None, pool_path: str | None = None,
               block_rebuild: bool = False, detach_participants: bool = False,
               quarantine_owner: str | None = None) -> _ProviderEntry | None:
        """Evict this home's provider and delete its pool from disk. The pool is ``pool_path`` when the
        caller captured one, else the cached provider's, else the one the current config resolves.

        A re-authorization (the default: ``hermes mcp login``, the dashboard/TUI Authorize button)
        touches only this home's entry: other cached participants of a shared pool keep their
        providers and adopt the new grant through the disk watch once it lands. A revocation by the
        pool's owner (``detach_participants``, implied by ``block_rebuild``) also fences every cached
        participant — the grant is gone for good — and ``block_rebuild`` tombstones the pool so no
        process rebuilds a provider for it until the server is re-added."""

        requested_key = self._key(server_name, hermes_home)
        with self._entries_lock:
            entry = self._entries.pop(requested_key, None)
            pool = pool_path or (self._entry_pool(entry) if entry is not None else "")
            storage = HermesTokenStorage(
                server_name, hermes_home=hermes_home,
                token_dir=Path(pool).parent if pool else None, canonical=True,
            )
            target = storage.pool_path
            fenced = 0
            revoking = detach_participants or block_rebuild
            if revoking:
                siblings = [k for k, e in self._entries.items() if self._entry_pool(e) == target]
                for participant in (entry, *(self._entries.pop(k) for k in siblings)):
                    if participant is not None and participant.provider is not None:
                        self._detach_provider(participant.provider)
                        fenced += 1
        # Disk work happens outside ``_entries_lock``: a same-process refresh holding the fence must be
        # able to finish (it may touch the manager) before we can take the fence below.
        if revoking:
            # An owner revocation reaches OTHER processes through disk: the tombstone and the config
            # the caller already saved, both re-checked by every provider before each use. Delete
            # under the refresh fence so a participant's in-flight refresh either persists first (and
            # is deleted here) or re-checks authority under the fence afterwards and fails closed —
            # it can never write a rotated grant back over the revocation.
            # Revocation is durable BEFORE we wait: once the epoch (and, for a removal, the tombstone)
            # is on disk, every provider re-checking authority fails closed — including one whose
            # in-flight refresh we are about to wait for, which re-checks under the fence. So even a
            # fence timeout below leaves no participant able to use or re-mint the grant.
            quarantine_owner = storage.quarantine(recoverable=True, owner=quarantine_owner)
            _auth_storage.advance_pool_epoch(Path(target))
            if block_rebuild:
                storage.write_removal_tombstone()
            with _auth_storage.hold_refresh_fence(Path(target)):
                # Close the generation after taking the fence too: a snapshot captured after
                # early withdrawal but before deletion must not label old bytes as current.
                storage.remove(permanent=block_rebuild)
                _auth_storage.advance_pool_epoch(Path(target))
                storage.cancel_quarantine(quarantine_owner)
        else:
            storage.remove(permanent=block_rebuild)
        logger.info("MCP OAuth '%s': removed disk state at %s (%d fenced participant provider(s))", server_name, target, fenced)
        return entry

    def logout_profile_grant(self, server_name: str) -> bool:
        """Clear this profile's grant, but never log out the owner of a shared pool."""
        home, _ = self._key(server_name)
        selected = HermesTokenStorage(server_name, hermes_home=home)
        local = HermesTokenStorage(server_name, hermes_home=home, token_dir=_get_token_dir(home))
        if selected.pool_path != local.pool_path:
            return False
        self.remove(server_name, hermes_home=home, pool_path=local.pool_path, detach_participants=True)
        return True

    def detach(self, server_name: str, *, hermes_home: str | Path | None = None) -> _ProviderEntry | None:
        """Evict this home's provider AND fence it: it left its pool (the entry's identity changed or the
        profile stopped sharing) and must not present or refresh the grant it was built with. The pool
        itself is untouched — it belongs to whoever still resolves it."""
        entry = self.evict(server_name, hermes_home=hermes_home)
        if entry is not None and entry.provider is not None:
            self._detach_provider(entry.provider)
        return entry

    def unblock(self, server_name: str, *, hermes_home: str | Path | None = None) -> None:
        """Lift a permanent-removal tombstone: the server was deliberately re-added or re-authorized."""
        home, _ = self._key(server_name, hermes_home)
        HermesTokenStorage(
            server_name, hermes_home=home, token_dir=_get_token_dir(home), canonical=True
        ).unblock_rebuild()

    def restore_entry(self, server_name: str, entry: _ProviderEntry | None, *, hermes_home: str | Path | None = None) -> None:
        if entry is None:
            return
        with self._entries_lock:
            self._entries.setdefault(self._key(server_name, hermes_home), entry)

    def evict(self, server_name: str, *, hermes_home: str | Path | None = None) -> _ProviderEntry | None:
        with self._entries_lock:
            return self._entries.pop(self._key(server_name, hermes_home), None)

    def close(self, *, loop: Optional[asyncio.AbstractEventLoop] = None, clear_entries: bool = True) -> None:
        with self._entries_lock:
            entries = list(self._entries.values())
            if clear_entries:
                self._entries.clear()
        for task in list(self._inflight_tasks):
            if loop is not None and task.get_loop() is not loop:
                continue
            if not task.done():
                task.cancel()
            self._inflight_tasks.discard(task)
        for entry in entries:
            for key, fut in list(entry.pending_401.items()):
                if loop is not None and fut.get_loop() is not loop:
                    continue
                if not fut.done():
                    fut.set_result(False)
                entry.pending_401.pop(key, None)

    async def invalidate_if_disk_changed(self, server_name: str, *, hermes_home: str | Path | None = None) -> bool:
        from utils import file_cache_version
        with self._entries_lock:
            entry = self._entries.get(self._key(server_name, hermes_home))
        if entry is None or entry.provider is None:
            return False
        async with entry.lock:
            try:
                pool = self._entry_pool(entry)
                path = Path(pool) if pool else HermesTokenStorage(server_name, hermes_home=hermes_home)._tokens_path()
                version = file_cache_version(path, always_digest=True)
            except OSError:
                return False
            if version == entry.last_version:
                return False
            mtime_ns, entry.last_version = version[0], version
            old, entry.last_mtime_ns = entry.last_mtime_ns, mtime_ns
            if old == 0 and getattr(getattr(entry.provider, "context", None), "current_tokens", None) is not None:
                return False
            if hasattr(entry.provider, "_initialized"):
                entry.provider._initialized = False
            logger.info("MCP OAuth '%s': tokens file changed (mtime %d -> %d), forcing reload", server_name, old, mtime_ns)
            return True

    async def _recover_401(
        self,
        server_name: str,
        entry: _ProviderEntry,
        key: str,
        pending: asyncio.Future[bool],
        hermes_home: str | None,
    ) -> None:
        try:
            can_refresh = await self.invalidate_if_disk_changed(server_name, hermes_home=hermes_home)
            if not can_refresh:
                try:
                    can_refresh = bool(entry.provider.context.can_refresh_token()) if entry.provider is not None else False
                except Exception:
                    can_refresh = False
        except Exception as exc:
            logger.warning("MCP OAuth '%s': 401 handler failed: %s", server_name, exc)
            can_refresh = False
        finally:
            async with entry.lock:
                entry.pending_401.pop(key, None)
        if not pending.done():
            pending.set_result(can_refresh)

    async def handle_401(
        self,
        server_name: str,
        failed_access_token: Optional[str] = None,
        *,
        hermes_home: str | Path | None = None,
    ) -> bool:
        resolved_key = self._key(server_name, hermes_home)
        with self._entries_lock:
            entry = self._entries.get(resolved_key)
        if entry is None or entry.provider is None:
            return False
        token_key = failed_access_token or "<unknown>"
        owner_home = getattr(entry.provider, "_hermes_home", "") or resolved_key[0]
        async with entry.lock:
            pending = entry.pending_401.get(token_key)
            if pending is None:
                pending = entry.pending_401[token_key] = asyncio.get_running_loop().create_future()
                task = asyncio.create_task(self._recover_401(server_name, entry, token_key, pending, owner_home))
                self._inflight_tasks.add(task)
                task.add_done_callback(self._inflight_tasks.discard)
        try:
            return await pending
        except Exception:
            logger.warning("MCP OAuth '%s': awaiting 401 handler failed", server_name, exc_info=True)
            return False


_MANAGER: Optional[MCPOAuthManager] = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> MCPOAuthManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = MCPOAuthManager()
        return _MANAGER


def reset_manager_for_tests() -> None:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None:
            _MANAGER.close()
        _MANAGER = None
