"""MCP OAuth provider customizations and per-server OAuth coordinator."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import http.client
import json
import logging
import re
import shlex
import tempfile
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import parse_qsl, unquote, urlencode, urljoin, urlsplit, urlunsplit

import anyio

from agent.redaction.cut import hidden_head
from hermes_cli.version_info import hermes_user_agent
from hermes_constants import get_hermes_home, mkdir_under_hermes_home, profile_cli_selector, secure_parent_dir
from tools.mcp.auth import early_renewal as _early_renewal
from tools.mcp.auth import flows as _auth_flows
from tools.mcp.auth import storage as _auth_storage
from tools.mcp.auth.entra import entra_refresh_retry
from tools.mcp.auth.flows import OAuthNonInteractiveError, _is_interactive, force_interactive_oauth
from tools.mcp.auth.storage import (
    HermesTokenStorage, _get_token_dir, _model_json, _safe_filename, _write_json, remove_oauth_tokens, served_by_advertised_server,
)
from tools.mcp.call_failures import _TOOL_CALL_REJECTIONS
from tools.mcp.missing_scope import insufficient_scope
from tools.mcp.models import _sanitize_error

logger = logging.getLogger(__name__)


# Authorization servers that advertise ``authorization_response_iss_parameter_supported`` and then
# omit ``iss`` from the redirect (#111135). Exact issuer match, nothing else is relaxed.
_ISS_OMITTING_ISSUERS = frozenset({"https://api.figma.com"})

# Path-scoped issuers whose redirect ``iss`` is their bare origin (monday.com, #96107). Exact issuer
# match; every other path issuer keeps the SDK's strict RFC 9207 comparison.
_ORIGIN_ISS_ISSUERS = frozenset({"https://auth.monday.com/mcp"})

_MAX_DISCOVERY_REDIRECTS = 5  # as many as the MCP SDK follows
# Authorization-server metadata documents the SDK tries in its 401 branch (RFC 8414 / OIDC discovery).
_ASM_DISCOVERY_PATHS = ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration")
_DISCOVERY_CONTEXT_LEAD = "Could not read authorization-server metadata"
# A set-aside grant is re-checked this long before its access token expires: the check runs before the
# request waits for the context lock, and the token may expire while it waits.
_SET_ASIDE_RECHECK_MARGIN_SECONDS = 60.0
# Longest a token endpoint's Retry-After is honored: a bogus one must not disable refresh for a day.
_MAX_REFRESH_WAIT_SECONDS = 3600.0
# Longest one phase (connect, read, write, waiting for a connection) of a sign-in request may take: the
# MCP SDK's own default for a request.
_OAUTH_REQUEST_TIMEOUT_SECONDS = 30.0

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


@contextmanager
def staged_sign_in(server_name: str) -> Generator[Callable[[], None], None, None]:
    """Run a browser sign-in beside the stored one, and yield the call that replaces it.

    Inside the block this server's OAuth state is a private, empty directory, so the attempt registers a
    new client and never presents the old grant. The stored sign-in stays in use, here and in every
    process sharing the files, until ``publish()`` runs. An attempt that fails, times out, is cancelled or
    never starts leaves it as it was, including a refresh that happened meanwhile."""
    home = get_hermes_home()
    stored = HermesTokenStorage(server_name, hermes_home=home)
    # Beside the token files: the same credential guards apply, and publishing is a rename.
    token_dir = mkdir_under_hermes_home(_get_token_dir(home))
    secure_parent_dir(stored._tokens_path())
    with tempfile.TemporaryDirectory(prefix=".sign-in-", dir=token_dir, ignore_cleanup_errors=True) as staged_home:
        staged = HermesTokenStorage(server_name, hermes_home=staged_home)
        stored.seed_sign_in(staged)

        def publish() -> None:
            fence = asyncio.run(_auth_storage.acquire_refresh_fence(stored._tokens_path()))
            try:
                stored.adopt_sign_in(staged)
            finally:
                _auth_storage.release_refresh_fence(fence)
            get_manager().evict(server_name, hermes_home=home)

        token = _auth_storage._staged_home.set(Path(staged_home))
        try:
            yield publish
        finally:
            _auth_storage._staged_home.reset(token)
            get_manager().evict(server_name, hermes_home=staged_home)


def _default_auth_request_user_agent() -> str:
    """``Hermes-Agent/<version>`` for SDK-built OAuth requests that would otherwise carry no User-Agent at
    all; versioned so an operator debugging a WAF block can tell which client they are looking at."""
    return hermes_user_agent("Hermes-Agent")


def __getattr__(name: str) -> str:
    """``DEFAULT_AUTH_REQUEST_USER_AGENT``, resolved when read: a source checkout asks git for the version."""
    if name == "DEFAULT_AUTH_REQUEST_USER_AGENT":
        return _default_auth_request_user_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
        request.headers["User-Agent"] = _default_auth_request_user_agent()
    return request


async def fetch_server_metadata(client: Any, url: str, *, redirects: int = _MAX_DISCOVERY_REDIRECTS) -> tuple[Any, bool]:
    """GET *url*: ``(response, whether it shows what the server publishes)``. Redirects are followed on the server's
    own origin, as in the SDK; one that leads elsewhere shows as little as a refusal or an overload."""
    from mcp.client.auth.utils import create_oauth_metadata_request  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    for left in range(redirects, -1, -1):
        headers = stamp_default_user_agent(create_oauth_metadata_request(url)).headers
        response = await client.get(url, headers=headers, follow_redirects=False)
        following = response.next_request
        if not left or following is None or not served_by_advertised_server(str(response.url), str(following.url)):
            break
        url = str(following.url)
    status = response.status_code
    return response, not (300 <= status < 400 or status in (403, 408, 429) or status >= 500)


# The SDK owns these on an OAuth request, or they belong to the MCP session; a configured value never replaces them.
_UNFORWARDED_HEADERS = frozenset({"authorization", "content-type", "content-length", "host",
                                  "mcp-session-id", "mcp-protocol-version"})


def stamp_configured_headers(request, headers, server_url: str):
    """Add a server's configured ``headers`` to an OAuth request bound for the MCP server's own origin.

    An auth proxy in front of the MCP host (Cloudflare Access service tokens, an API-gateway key) turns
    away every request without its headers, and the SDK-built discovery, registration and token requests
    never carry the client's default headers (see ``stamp_default_user_agent``), so login died on the
    proxy's 302 (#155708). Same origin only: the headers already go there on every MCP request, while an
    authorization server elsewhere must never receive them. A header the request already has wins."""
    if not headers:
        return request
    url = request.url
    origin = type(url)(server_url)  # same URL type as the request, so default ports compare equal
    if (url.scheme, url.host, url.port) != (origin.scheme, origin.host, origin.port):
        return request
    for name, value in headers.items():
        if name.lower() not in _UNFORWARDED_HEADERS and name not in request.headers:
            request.headers[name] = value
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


def _plain_registration_error(message: str) -> str:
    """*message* with an HTML error page replaced by what it says and what to check. The SDK appends the
    whole response body, so a server that answers with a web page put its markup in the terminal. The
    status keeps its standard phrase: ``humanize_oauth_registration_error`` reads 403 and 404 by it."""
    from agent.api_error_summary import html_page_title  # health: allow PLC0415 -- only a failed registration needs it
    title = html_page_title(message)
    if title is None:
        return message
    lead = message.split("<", 1)[0].strip()  # "Registration failed: <status>"
    status = re.search(r"\b[1-5]\d\d\b", lead)
    phrase = http.client.responses.get(int(status[0]), "") if status else ""
    titled = f' titled "{title[:120]}"' if title else ""
    return (f"{lead} {phrase}".strip() + f". The server sent a web page{titled} instead of registering Hermes. "
            "Check the server URL. If the server needs an API key, set it under `headers`. If it needs a "
            "pre-registered client, set `oauth.client_id`.")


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
    from tools.mcp.auth.storage import HermesTokenStorage
    storage = getattr(context, "storage", None)
    issuer = _metadata_issuer(context)
    if isinstance(storage, HermesTokenStorage) and issuer:
        storage.bind_issuer(issuer)


def _same_issuer(a: str, b: str) -> bool:
    """Whether two names of a server, as the SDK's models spell them, differ at most in a slash at the end. The
    SDK's ``issuers_match`` allows that for a root only; device login accepts it after a path too."""
    return a.rstrip("/") == b.rstrip("/")


def _metadata_names_server(metadata: Any, advertised: str) -> bool:
    """Whether *metadata* is the advertised server's own document, in an issuer shape the sign-in flow
    accepts: the advertised issuer itself, its origin (``metadata_issued_by_origin``), or the Entra
    multi-tenant template. Another origin can claim none of these."""
    from mcp.client.auth.utils import issuers_match  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
    issuer, parts = str(getattr(metadata, "issuer", "") or ""), urlsplit(advertised)
    return (issuers_match(issuer, advertised) or issuer.rstrip("/") == f"{parts.scheme}://{parts.netloc}"
            or entra_issuer_template_matches(metadata, advertised))


def bind_configured_client(context: Any, client_id: str | None, issuer: str | None, *, secret: str | None) -> None:
    """Record that the configured ``oauth.client_id`` belongs to authorization server *issuer*, so its
    secret is never presented to another one (``_maybe_preregister_client``). *issuer* is the string the
    SDK compares stored credentials against (SEP-2352: the PRM-advertised server, or the resource origin
    on a server without PRM), taken right after a sign-in, never from a refresh: a refresh has no proof
    of which server the client belongs to. The live client record is stamped too: this process keeps
    using it until the next provider build.

    Callers bind only when the flow used the configured registration itself: a dynamic registration
    at another server can be handed the same client_id string. The live record must also carry the
    configured *secret*, so a registration that slipped past the caller's check still never binds."""
    storage, info = getattr(context, "storage", None), getattr(context, "client_info", None)
    if not (client_id and issuer and isinstance(storage, HermesTokenStorage) and info is not None
            and info.client_id == client_id and (info.client_secret or None) == (secret or None)):
        return
    storage.bind_configured_client(client_id, str(issuer))
    if info.issuer is None:
        context.client_info = info.model_copy(update={"issuer": storage.configured_client_issuer(client_id)})
        storage.write_configured_client_info(context.client_info)


def settle_configured_client_evidence(storage: Any, client_id: str | None, advertised: str | None) -> str | None:
    """Where a configured client signed in before bindings existed belongs, from the issuer its tokens
    recorded (``HermesTokenStorage.record_configured_client_evidence``): *advertised* when the recorded
    issuer names it in a shape the sign-in flow accepts (itself, its origin, the Entra template) or
    *advertised* is the bare origin of the host the evidence lives on (a device sign-in on a server without
    PRM accepts a path-scoped issuer there; that host serves both), else the recorded issuer itself, so the
    SDK registers a new client at the new server (also when nothing is advertised to compare with). Two
    path-scoped servers on one host are different servers. None without evidence."""
    recorded = (storage.configured_client_evidence(client_id)
                if isinstance(storage, HermesTokenStorage) and client_id else None)
    if not recorded:
        return None
    return advertised if advertised and _issuer_names_server(recorded, advertised) else recorded


def _issuer_names_server(issuer: str, advertised: str) -> bool:
    """Whether metadata issuer *issuer* belongs to the server the SDK knows as *advertised*: a shape the
    sign-in flow accepts (``_metadata_names_server``), or *advertised* is the bare origin of the host
    *issuer* lives on (a server without PRM may publish a path-scoped issuer; that host serves both)."""
    target = urlsplit(advertised)
    host_root = target.path in ("", "/") and urlsplit(issuer)[:2] == target[:2]
    return host_root or _metadata_names_server(SimpleNamespace(issuer=issuer), advertised)


def configured_secret_belongs_at(storage: HermesTokenStorage, client_id: str, issuer: str, *,
                                 label: tuple[bool, str | None] = (False, None)) -> bool:
    """Whether the configured client may authenticate at the authorization server whose metadata names
    *issuer*: the server it is bound to, else the one its pre-binding evidence names, else any (nothing
    ties it to a server yet). Every token request carrying the configured secret is checked against this,
    whatever client record or tokens it was built from.

    *label* says which server the metadata was fetched for: (True, the PRM-advertised server), (True, None)
    without PRM, (False, None) when that is unknown. A labelled document must come from the bound server
    itself: path-scoped servers on one host may all name that host as their issuer, so the issuer alone
    cannot tell them apart. An unknown one must name the bound server (``_same_issuer``); the shapes that need the
    server to resolve (origin-issued, the Entra template, a path issuer without PRM) fail closed."""
    bound = storage.configured_client_issuer(client_id)
    known, server = label
    if bound and server:
        return _same_issuer(server, bound)
    if bound:
        return _same_issuer(issuer, bound) or (known and _issuer_names_server(issuer, bound))
    evidence = storage.configured_client_evidence(client_id)
    return not evidence or _same_issuer(evidence, issuer) or _issuer_names_server(evidence, issuer)


def configured_client_owner_elsewhere(storage: HermesTokenStorage, client_id: str, issuer: str) -> str | None:
    """The authorization server the configured client belongs to when that is not *issuer*: its binding,
    else its pre-binding evidence settled against *issuer*. None when it may be used at *issuer*, or when
    nothing ties it to a server yet. Evidence that names another server stays evidence: it is not
    persisted as a binding, since only the server it names can settle it (a path-scoped issuer recorded
    on a server without PRM is that host's origin when the server returns there)."""
    from mcp.client.auth.utils import issuers_match  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
    owner = storage.configured_client_issuer(client_id) or settle_configured_client_evidence(storage, client_id, issuer)
    return owner if owner and not issuers_match(owner, issuer) else None


def enforce_refresh_token_issuer(context: Any, *, owner_elsewhere: str | None = None) -> None:
    """Refuse to reuse a refresh token minted by a different issuer.

    The authorization server discovered for an MCP server can change (DNS takeover, protected-resource
    metadata edit, server migration); sending the stored refresh token to the new issuer hands it a
    long-lived credential. On mismatch the refresh token is stripped (memory + disk) while an unexpired
    access token stays usable; full re-authorization happens at expiry. Token files predating the field
    adopt the current issuer once rather than forcing a re-login, unless *owner_elsewhere* names the other
    server such a grant belongs to. Runs after ``_initialize`` restored
    tokens + metadata, before the SDK's ``can_refresh_token()`` decision."""
    from tools.mcp.auth.storage import HermesTokenStorage
    storage = getattr(context, "storage", None)
    tokens = getattr(context, "current_tokens", None)
    if not isinstance(storage, HermesTokenStorage) or tokens is None or not getattr(tokens, "refresh_token", None):
        return
    current = _metadata_issuer(context)
    if current is None:
        return
    stored = (storage.loaded_issuer or "").rstrip("/") or owner_elsewhere
    if stored is None:
        storage.stamp_issuer(current, tokens)
        return
    if owner_elsewhere or stored != current:
        logger.warning("MCP OAuth: authorization server issuer changed (%s -> %s); dropping the stored "
                       "refresh token rather than sending it to a different issuer", stored, current)
        storage.strip_refresh_token(tokens)
        tokens.refresh_token = None


def prepare_oauth_config(server_name: str, server_url: str, oauth_config: dict | None) -> tuple[dict, HermesTokenStorage]:
    cfg = _auth_flows.drop_unset_client(dict(oauth_config or {}), server_name)
    _auth_flows.apply_oauth_provider_defaults(cfg, server_name=server_name, server_url=server_url)
    return cfg, _auth_flows.HermesTokenStorage(server_name, server_url=server_url)


def build_provider_kwargs(cfg: dict, storage: HermesTokenStorage, *, ssh_proxy_hint: bool) -> dict[str, Any]:
    port = _auth_flows._configure_callback_port(cfg, storage)
    client_metadata = _auth_flows._build_client_metadata(cfg)
    _auth_flows._maybe_preregister_client(storage, cfg, client_metadata)
    redirect_uri = (cfg.get("redirect_uri") or None) if ssh_proxy_hint else None
    flow_state: dict[str, str] = {}  # redirect handler records the auth URL's state; the waiter checks it
    return {
        "client_metadata": client_metadata,
        "storage": storage,
        "redirect_handler": _auth_flows._make_redirect_handler(port, redirect_uri=redirect_uri, redirect_host=cfg.get("redirect_host"),
                                                               state_sink=flow_state),
        "callback_handler": _auth_flows._make_callback_waiter(port, cfg.get("_cimd_url"), timeout=float(cfg.get("timeout", 300)),
                                                             expected_state=flow_state),
        "token_user_agent": _auth_flows.token_request_user_agent(cfg),
        "oauth_flow": cfg.get("flow", "browser"),
        "configured_client_id": cfg.get("client_id") or None,
        "configured_client_secret": cfg.get("client_secret") or None,
        **_auth_flows.cimd_provider_kwargs(cfg),
    }


if TYPE_CHECKING:
    from mcp.client.auth.exceptions import OAuthFlowError as _SDKOAuthFlowError
    from mcp.client.auth.oauth2 import OAuthClientProvider as _SDKOAuthClientProvider
    _SDK_AVAILABLE = True
else:
    try:
        from mcp.client.auth.exceptions import OAuthFlowError as _SDKOAuthFlowError
        from mcp.client.auth.oauth2 import OAuthClientProvider as _SDKOAuthClientProvider
        _SDK_AVAILABLE = True
    except ImportError:
        _SDKOAuthClientProvider, _SDKOAuthFlowError = object, Exception
        _SDK_AVAILABLE = False


class SignInServerPublishesNothing(_SDKOAuthFlowError):
    """*servers* answered without metadata Hermes can use; none when it only lacks what a new login needs."""

    def __init__(self, message: str, servers: list[str] | None = None) -> None:
        super().__init__(message)
        self.servers = servers or []

    def advice(self, own: list[str]) -> str:
        """What this means for a stored sign-in at *own*, the names of its server."""
        if {url.rstrip("/") for url in self.servers} & {url.rstrip("/") for url in own}:
            return (f"The sign-in server {own[0]} does not publish its details in a form Hermes can use. The stored "
                    "sign-in is kept and not refreshed; the server's operator has to publish them.")
        if not self.servers:
            return f"The stored sign-in is kept, and the next use tries to refresh it with the details that {own[0]} publishes."
        return (f"The stored sign-in is kept; Hermes refreshes it once the details of {own[0]} are confirmed. "
                f"A new sign-in has to wait until {' or '.join(self.servers)} publishes its details.")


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
    last_version: tuple = ()
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_401: dict[str, asyncio.Future[bool]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_fingerprint:
            self.config_fingerprint = _config_fingerprint(self.oauth_config)


def _scope_names(scope: str | None) -> set[str]:
    """The names in a scope string. Commas separate them too: GitHub's OAuth Apps report the granted ones that way."""
    return set((scope or "").replace(",", " ").split())


class HermesMCPOAuthProvider(_SDKOAuthClientProvider):
    _hermes_logger = logger
    # The server's configured ``headers`` as of its latest connect (class default: tests build via __new__).
    _hermes_forward_headers: dict = {}

    def __init__(
        self,
        *args: Any,
        token_user_agent: str | None = None,
        oauth_flow: str = "browser",
        server_name: str = "",
        preregistered: bool = False,
        hermes_home: str = "",
        configured_client_id: str | None = None,
        configured_client_secret: str | None = None,
        scope_filled_in: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        # mcp 2.x uses a task-owned anyio.Lock held across the yielded request; HTTPX may close from another task.
        self.context.lock = anyio.Semaphore(1, max_value=1)  # ty: ignore[invalid-assignment]  # intentional Semaphore drop-in for task-owned anyio.Lock across cross-task HTTPX close
        self._hermes_oauth_flow = oauth_flow
        self._hermes_token_user_agent = token_user_agent
        # The refresh token the token endpoint answered 429/5xx for, and the monotonic time before which
        # it is not presented again.
        self._hermes_refresh_wait: tuple[str | None, float] = (None, 0.0)
        self._hermes_configured_scope = getattr(self.context.client_metadata, "scope", None) or None
        # That scope is a default of Hermes (Figma), not the user's oauth.scope.
        self._hermes_scope_filled_in = scope_filled_in
        self._hermes_challenge_scope: str | None = None
        # The live access token and the scopes its sign-in requested but was not granted. A refresh carries them
        # to the new token; tokens another process wrote (``hermes mcp login``) start without them.
        self._hermes_not_granted: tuple[str, set[str]] = ("", set())
        self._hermes_server_name = server_name
        self._hermes_home = hermes_home
        self._hermes_preregistered = preregistered
        # oauth.client_id from config: its first successful sign-in binds it to that authorization server.
        self._hermes_configured_client_id = configured_client_id
        self._hermes_configured_client_secret = configured_client_secret
        # Set once the live record is not the configured registration: the SDK refused it for this
        # server, the device flow registered instead, or a (re)load read a record Hermes did not write
        # from config. Whatever client_id such a record was handed, it never binds the configured client.
        self._hermes_configured_client_refused = False
        # A refresh token set aside because no metadata could say where it would go; reloaded from disk,
        # and discovery retried, once a token request is due (``async_auth_flow``).
        self._hermes_grant_set_aside = False
        self._hermes_early = _early_renewal.EarlyRenewal()
        # The live metadata document and the server it was fetched for, recorded when the document is
        # installed (``_hermes_metadata_label``): (document, recorded at all, server or None without PRM).
        self._hermes_metadata_labelled: tuple[Any, bool, str | None] = (None, False, None)
        self._hermes_metadata_served_from: str | None = None  # the URL that document was read from
        # The access token the resource refused before its expiry: due for a refresh, also after a reload from disk.
        self._hermes_refused_token: str | None = None
        self._hermes_last_read: Any = None  # the URL of the response the SDK flow was last given
        self._hermes_unpublished: str | None = None  # why owed metadata cannot be had, when its server did answer

    def _hermes_metadata_owed(self) -> bool:
        """Whether the saved metadata was declined and nothing has replaced it yet. The grant then stays as it
        is, in memory and on disk, and ``_refresh_token`` discovers the metadata before it builds a request."""
        storage = self._hermes_storage()
        return storage is not None and storage.declined_metadata is not None and self.context.oauth_metadata is None

    def _hermes_metadata_outage(self) -> ConnectionError | None:
        """The error for a refresh that waits for metadata nobody serves; None when none waits."""
        storage = self._hermes_storage()
        if storage is None or not (self._hermes_metadata_owed() and self.context.can_refresh_token()):
            return None
        if self._hermes_unpublished:
            return ConnectionError(f"MCP OAuth '{self._hermes_server_name}': {self._hermes_unpublished}")
        return ConnectionError(
            f"MCP OAuth '{self._hermes_server_name}': the authorization server's metadata is temporarily "
            "unavailable; the stored sign-in is kept and tried again. If this persists, run: "
            f"hermes {profile_cli_selector()}mcp login {shlex.quote(self._hermes_server_name)}{storage.declined_login_flow()}")

    async def _hermes_settle_owed_metadata(self) -> None:
        """Discover owed metadata and judge the grant by it, before a refresh. Runs under ``context.lock``, and
        a cancelled or failed attempt changes nothing, so the next refresh starts over. Raising the outage
        keeps the SDK from starting a new sign-in although the grant is fine."""
        found = self._hermes_unpublished = None
        try:
            found = await self._prefetch_oauth_metadata()
        except SignInServerPublishesNothing as exc:
            self._hermes_unpublished = exc.advice(self._hermes_storage().sign_in_servers())
        except Exception as exc:  # health: allow BLE001 -- any failed discovery is reported as the outage below
            self._log_nonfatal("metadata discovery before a refresh", exc)
        await self._hermes_apply_discovery(found)
        if outage := self._hermes_metadata_outage():
            raise outage
        if not self.context.can_refresh_token():
            raise _RefreshCompletedByPeer  # the grant belongs elsewhere: start over without it

    async def _hermes_apply_discovery(self, found: tuple[Any, str | None, Any] | None) -> None:
        """Judge the held grant by *found* (``_prefetch_oauth_metadata``) and save both, with the token file locked.

        The metadata file goes last. The one it replaces may be all that says whose grant this is, so a stop after
        any write leaves files that the next start judges in the same way. When a write before it fails, or
        another login, a logout or another process's refresh replaced the grant during the discovery,
        nothing is installed and the flow starts over from what is on disk. Nothing here waits: the lock is held."""
        storage, context, tokens = self._hermes_storage(), self.context, self.context.current_tokens
        if storage is None or tokens is None:
            if found:
                context.oauth_metadata, context.auth_server_url, _ = found
            return
        with storage.holding(tokens) as held:
            try:
                if not held:
                    raise _RefreshCompletedByPeer
                if found is None:
                    return
                context.oauth_metadata, context.auth_server_url, served_from = found
                known, server = self._hermes_metadata_label(served_from)
                owner, info = self._hermes_owner_elsewhere(storage, server), context.client_info
                if owner and info and info.issuer is None and info.client_id != self._hermes_configured_client_id:
                    # Registered there as well: a new sign-in elsewhere registers its own client.
                    context.client_info = info.model_copy(update={"issuer": owner})
                    await storage.set_client_info(context.client_info)
                if server and not owner:  # its own document may name it in another tolerated spelling
                    storage.stamp_issuer(str(_metadata_issuer(context)), tokens, renamed_from=server)
                enforce_refresh_token_issuer(context, owner_elsewhere=owner)
                self._hermes_drop_refresh_elsewhere()
                with storage.holding(tokens) as settled:  # a token write that fails is only logged
                    if not settled:
                        raise OSError(f"MCP OAuth '{self._hermes_server_name}': the token file could not be updated")
            except BaseException:
                self._initialized, context.oauth_metadata, tokens.refresh_token = False, None, None
                raise
            try:
                storage.save_oauth_metadata(context.oauth_metadata, server=server, known=known,
                                            served_from=self._hermes_metadata_served_from)
            except OSError as exc:  # the grant is settled: only the next start has to look again
                self._log_nonfatal("saving discovered metadata", exc)

    def _hermes_owner_elsewhere(self, storage: HermesTokenStorage, now: str | None) -> str | None:
        """The server the grant belongs to when the metadata just discovered, for server *now*, is not that
        server's; None when it is, or when nothing says whose it is. The token file says it, else the declined
        document saved with the grant: the server recorded for it, else its issuer, in any spelling a sign-in
        accepts."""
        issuer, recorded = _metadata_issuer(self.context), (storage.loaded_issuer or "").rstrip("/")
        if recorded:
            return None if recorded in (issuer, (now or "").rstrip("/")) else recorded
        if storage.declined_metadata is None:
            return None
        declined, server = storage.declined_metadata
        if server:
            same = bool(now) and now.rstrip("/") == server.rstrip("/")
        elif now:
            same = _same_issuer(str(declined.issuer), now) or _metadata_names_server(declined, now)
        else:
            same = str(declined.issuer).rstrip("/") == issuer
        return None if same else (server or str(declined.issuer))

    def _hermes_storage(self):
        return self.context.storage if isinstance(self.context.storage, HermesTokenStorage) else None

    def _log_nonfatal(self, what: str, exc: BaseException) -> None:
        logger.debug("MCP OAuth '%s': %s failed (non-fatal): %s", self._hermes_server_name, what, exc)

    def _hermes_warn_broader_grant(self) -> None:
        """A stored grant keeps its scopes when ``oauth.scope`` is narrowed afterwards (a refresh keeps them
        too), and an authorization server may grant more than was asked for: say so rather than let the
        config suggest the access is limited. ``offline_access`` is left out: the SDK asks for it itself.
        Commas separate scopes here too: GitHub's OAuth Apps report the granted ones that way."""
        tokens, pinned = self.context.current_tokens, self._hermes_configured_scope
        if tokens is None or not tokens.scope or not pinned or self._hermes_scope_filled_in:
            return
        granted, asked = (set(scope.replace(",", " ").split()) for scope in (tokens.scope, pinned))
        extra = sorted(granted - asked - {"offline_access"})
        if extra:
            self._hermes_logger.warning(
                "MCP OAuth '%s': the stored sign-in also carries (%s), beyond the oauth.scope requested for this server "
                "(%s), and stays in use. To sign in again with only the requested scopes, run: hermes %smcp login %s",
                self._hermes_server_name, " ".join(extra), pinned,
                profile_cli_selector(), shlex.quote(self._hermes_server_name))

    async def _initialize(self) -> None:
        await super()._initialize()
        self._hermes_warn_broader_grant()
        storage = self._hermes_storage()
        # The SDK re-reads the record whenever the provider re-initializes (the disk watch, a failed
        # refresh), so another provider's registration at another server can arrive here too.
        if not (storage is not None and storage.loaded_client_configured):
            self._hermes_configured_client_refused = True
        tokens = self.context.current_tokens
        # A document kept in memory from an earlier flow may be older than the grant just read from disk
        # (another process signed in elsewhere since): judge the grant by what is on disk now.
        if (self.context.oauth_metadata is not None and tokens is not None and tokens.refresh_token
                and self._hermes_presents_configured_secret_elsewhere()):
            self.context.oauth_metadata = None
        if storage is not None and self.context.oauth_metadata is None:
            meta = storage.load_oauth_metadata()
            if meta is not None:
                self.context.oauth_metadata = meta
                self._hermes_metadata_labelled = (meta, *storage.loaded_metadata_server)
                self._hermes_metadata_served_from = storage.loaded_metadata_served_from
                # A cache the grant would be refused under may be older than the grant (a sign-in whose
                # retried request failed before it saved its metadata, or one that never recorded its
                # server): fetch the current document; the grant is dropped only if that refuses it too.
                if self._hermes_presents_configured_secret_elsewhere():
                    self.context.oauth_metadata = None
        enforce_refresh_token_issuer(self.context)
        tokens = self.context.current_tokens
        if tokens is not None and tokens.expires_in is not None:
            if tokens.expires_in <= 0:
                self.context.token_expiry_time = time.time() - 1
            else:
                self.context.update_token_expiry(tokens)
        if tokens is not None and tokens.access_token == self._hermes_refused_token:
            self.context.token_expiry_time = time.time() - 1
        if self._hermes_metadata_owed():
            return
        if tokens is not None and self.context.oauth_metadata is None:
            try:
                await self._hermes_apply_discovery(await self._prefetch_oauth_metadata())
            except _RefreshCompletedByPeer:
                raise
            except Exception as exc:
                self._log_nonfatal("pre-flight metadata discovery", exc)
        self._hermes_drop_refresh_elsewhere()

    def _hermes_configured_secret_target(self) -> str | None:
        """The issuer a token request built now would present the configured secret to, or None when the
        live record does not carry that secret. Without metadata the SDK falls back to the resource
        origin's ``/token``."""
        storage, client_id, secret = (self._hermes_storage(), self._hermes_configured_client_id,
                                      self._hermes_configured_client_secret)
        info = self.context.client_info
        if not (storage is not None and client_id and secret and info is not None
                and info.client_id == client_id and info.client_secret == secret):
            return None
        meta = self.context.oauth_metadata
        return str(meta.issuer) if meta is not None else self.context.get_authorization_base_url(self.context.server_url)

    def _hermes_metadata_label(self, served_from: Any = None) -> tuple[bool, str | None]:
        """Which server the live metadata document was fetched for: (recorded at all, the PRM-advertised
        server or None without PRM). A document is labelled once, when first seen after it was installed:
        the cache load records what was saved with it; otherwise the advertised server of the discovery
        that installed it, which is ``auth_server_url`` then (the SDK sets it before fetching the document,
        and ``_drive_sdk_auth_flow`` observes every step, so no later discovery can have moved it). A later
        discovery that changes ``auth_server_url`` but fails to replace the document leaves its label.
        *served_from* is the URL of the response that installed it, kept with the label; in the SDK flow it
        is the one read last."""
        meta = self.context.oauth_metadata
        if meta is None:
            return (False, None)
        if meta is not self._hermes_metadata_labelled[0]:
            server = self.context.auth_server_url
            self._hermes_metadata_labelled = (meta, True, str(server) if server else None)
            self._hermes_metadata_served_from = str(served_from or self._hermes_last_read or "") or None
        return self._hermes_metadata_labelled[1:]

    def _hermes_presents_configured_secret_elsewhere(self) -> bool:
        target = self._hermes_configured_secret_target()
        storage = self._hermes_storage()
        return bool(target and storage is not None
                    and not configured_secret_belongs_at(storage, self._hermes_configured_client_id, target,
                                                         label=self._hermes_metadata_label()))

    def _hermes_drop_refresh_elsewhere(self) -> None:
        """Drop a loaded refresh token the configured client would redeem at a server it does not belong
        to: the tokens and the client record on disk come from separate writes, so a build between a
        registration elsewhere and that server's token write pairs the configured record with tokens it
        never minted. The provider signs in again instead, where the sign-in checks hold. A refresh
        targets the metadata loaded here, so checking at load covers it; ``_prepare_token_request``
        refuses any other token request that would carry the secret elsewhere.

        Without metadata (discovery failed for now) the target is only the SDK's fallback guess, so the
        grant is set aside and kept on disk; the first flow that needs a token request loads and checks it
        again, after retrying discovery."""
        tokens = self.context.current_tokens
        if tokens is None or not tokens.refresh_token or not self._hermes_presents_configured_secret_elsewhere():
            return
        if self.context.oauth_metadata is None:
            tokens.refresh_token = None
            self._hermes_grant_set_aside = True
            return
        logger.warning("MCP OAuth '%s': stored refresh token belongs to %s, not the server the configured OAuth "
                       "client is tied to; dropping it rather than sending the client secret there",
                       self._hermes_server_name, self._hermes_configured_secret_target())
        storage = self._hermes_storage()
        if storage is not None:
            storage.strip_refresh_token(tokens)
        tokens.refresh_token = None

    def _expected_issuer(self) -> str:
        """Settle a pending configured-client binding (a sign-in from before bindings existed) against
        the issuer the SDK is about to check stored credentials against, on the PRM and legacy paths alike:
        evidence naming it binds the client there; evidence naming another server stamps only the live
        record, so the SDK registers a new client instead (``configured_client_owner_elsewhere``)."""
        expected = super()._expected_issuer()
        storage, client_id = self._hermes_storage(), self._hermes_configured_client_id
        settled, info = settle_configured_client_evidence(storage, client_id, expected), self.context.client_info
        if settled == expected and not self._hermes_configured_client_refused:
            bind_configured_client(self.context, client_id, settled, secret=self._hermes_configured_client_secret)
        elif settled and settled != expected and info is not None and info.client_id == client_id and info.issuer is None:
            # Stamped even on a record that may not be the configured one: refusing it here costs a new
            # registration at most, presenting it could cost the secret.
            self.context.client_info = info.model_copy(update={"issuer": settled})
        return expected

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

        These spellings count only in a document the advertised server itself served: from its origin, or
        from the https upgrade of an http origin (see ``served_by_advertised_server``). The exact discovery
        URL is not required, because the SDK follows redirects within those limits.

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
        if not served_by_advertised_server(advertised_server, str(response.url)):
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
            if needed := insufficient_scope(sent):  # the SDK takes the first ``scope=`` it finds: make it this one
                sent.headers["WWW-Authenticate"] = (
                    f'Bearer error="insufficient_scope", scope="{needed}", {sent.headers["WWW-Authenticate"]}')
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
        if self._hermes_presents_configured_secret_elsewhere():
            from mcp.client.auth.exceptions import OAuthFlowError  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
            raise OAuthFlowError(
                f"Refusing to send the configured OAuth client secret to {self._hermes_configured_secret_target()}: "
                f"the client is tied to another authorization server. Re-authorize with: hermes mcp login "
                f"{self._hermes_server_name}")
        return self._hermes_stamp_token_request(request)

    def set_forward_headers(self, headers) -> None:
        """Record the server's resolved ``headers`` for its OAuth requests (see ``stamp_configured_headers``).
        Set on every connect, so a rotated proxy credential reaches the cached provider too."""
        self._hermes_forward_headers = dict(headers)

    def _hermes_stamp_outgoing(self, request):
        """Prepare an SDK-built OAuth request: configured headers (own origin only), then the default
        User-Agent, so a configured User-Agent outranks the default."""
        stamp_configured_headers(request, self._hermes_forward_headers, self.context.server_url)
        return stamp_default_user_agent(request)

    def _hermes_stamp_token_request(self, request):
        """Stamp a token/refresh request's User-Agent: the configured ``oauth.user_agent`` when set,
        else the shared ``Hermes-Agent/<version>`` default. These requests are built by hand — the
        SDK's ``_exchange_token_authorization_code``/``_refresh_token`` and ``tools.mcp.auth.flows``
        — and travel through ``client.send()``, which never merges the client's default headers, so
        without a stamp the POST leaves with NO ``User-Agent`` at all and a WAF-fronted authorization
        server answers 403 (#115329). ``Accept: application/json`` too: GitHub's token endpoint
        answers form-encoded without it, which the SDK's JSON-only parser rejects (#44592)."""
        ua = getattr(self, "_hermes_token_user_agent", None)
        if ua:
            request.headers["User-Agent"] = ua
        request.headers.setdefault("Accept", "application/json")
        return stamp_default_user_agent(request)

    def _coerce_client_secret_post(self) -> None:
        """Same rule as ``HermesTokenStorage._coerce_secret_auth_method``, applied to the
        in-memory client info BEFORE the SDK builds a token-endpoint request from it."""
        info = self.context.client_info
        if not info:
            return
        from mcp.shared.auth import OAuthClientInformationFull
        from tools.mcp.auth.storage import HermesTokenStorage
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
        if self._hermes_metadata_owed():
            await self._hermes_settle_owed_metadata()
        waiting, until = self._hermes_refresh_wait
        if (waiting == getattr(self.context.current_tokens, "refresh_token", None) and time.monotonic() < until
                and await self._hermes_rotated_candidate() is None):  # another grant on disk does not wait
            raise ConnectionError("MCP OAuth refresh deferred until the retry deadline")
        self._coerce_client_secret_post()
        await self._hermes_acquire_refresh_fence()
        try:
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
        await self._hermes_release_refresh_fence()
        storage = self.context.storage
        tokens_path = getattr(storage, "_tokens_path", None)
        if tokens_path is None:  # pragma: no cover - non-Hermes storage
            return
        self._hermes_fence = await _auth_storage.acquire_refresh_fence(tokens_path())

    async def _hermes_release_refresh_fence(self) -> None:
        """Release the fence if held. Idempotent and never raises."""
        fd, self._hermes_fence = self._hermes_fence, None
        if fd is not None:
            _auth_storage.release_refresh_fence(fd)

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

    async def _store_tokens(self, token_response) -> None:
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
            excerpt = hidden_head(" ".join(re.sub(r"<[^>]+>", " ", response.text).split()), 200, _sanitize_error)
            raise OAuthTokenError(f"Token exchange failed ({response.status_code}): {excerpt}".rstrip(": "))
        from httpx import HTTPError
        from mcp.client.auth.utils import handle_token_response_scopes
        try:
            token_response = await handle_token_response_scopes(response)
        except (HTTPError, OAuthTokenError):
            raise OAuthTokenError("Invalid token response") from None
        if token_response.scope is None:  # RFC 6749 §5.1: omitted means granted as requested
            token_response.scope = self.context.client_metadata.scope
        self._hermes_not_granted = (token_response.access_token, _scope_names(self.context.client_metadata.scope)
                                    - _scope_names(token_response.scope))
        await self._store_tokens(token_response)
        if not self._hermes_configured_client_refused:
            bind_configured_client(self.context, self._hermes_configured_client_id, self._hermes_signed_in_issuer(),
                                   secret=self._hermes_configured_client_secret)

    def _hermes_signed_in_issuer(self) -> str | None:
        """The SDK's expected issuer for the sign-in that just succeeded, when this process can prove it:
        the PRM-advertised server, or on a server without PRM the resource origin, accepted only when the
        authorization server's metadata names that origin (a step-up that reused cached metadata has no
        advertised server, and the origin is then not proven to be the one)."""
        from mcp.client.auth.utils import issuers_match  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
        if self.context.auth_server_url:
            return str(self.context.auth_server_url)
        origin, meta = super()._expected_issuer(), self.context.oauth_metadata
        # No metadata at all: the SDK's token request went to its fallback endpoint on that origin.
        return origin if meta is None or issuers_match(str(meta.issuer), origin) else None

    def _hermes_discovered_issuer(self) -> str:
        """The server the discovery this process just ran found (the device flow runs its own every time,
        so no cached metadata is involved): the PRM-advertised server, else the origin. Without PRM the
        device flow accepts metadata whose issuer lives on another host, and a refresh is checked against
        that issuer (``configured_secret_belongs_at``), so that issuer is the server (@BearHuddleston).
        Same-host shapes (a path issuer, the root slash) stay the origin, the string the SDK compares."""
        if self.context.auth_server_url:
            return str(self.context.auth_server_url)
        origin, meta = super()._expected_issuer(), self.context.oauth_metadata
        if meta is not None and urlsplit(str(meta.issuer))[:2] != urlsplit(origin)[:2]:
            return str(meta.issuer)
        return origin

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
            if response.status_code == 429 or 500 <= response.status_code <= 599:
                from agent.retry_utils import parse_retry_after_seconds  # health: allow PLC0415 -- only on a failed refresh

                delay = parse_retry_after_seconds(response.headers)
                self._hermes_refresh_wait = (  # 0 also means a negative or past value
                    getattr(self.context.current_tokens, "refresh_token", None),
                    time.monotonic() + min(delay or 1.0, _MAX_REFRESH_WAIT_SECONDS))
                # False would make the SDK send an anonymous resource request and enter full
                # authorization; an auth error would park the server until a new sign-in.
                raise ConnectionError(
                    f"MCP OAuth refresh temporarily unavailable (HTTP {response.status_code})")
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
            if self._hermes_not_granted[0] == prior.access_token:
                self._hermes_not_granted = (token_response.access_token, self._hermes_not_granted[1])
        await self._store_tokens(token_response)
        self._hermes_refused_token = None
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
        previous_tokens, previous_expiry = self.context.current_tokens, self.context.token_expiry_time
        if (
            self._hermes_install_disk_pair(candidate)
            and self._hermes_live_ttl()
            and self.context.is_token_valid()
        ):
            return True
        self.context.current_tokens = previous_tokens
        self.context.token_expiry_time = previous_expiry
        return False


    async def _prefetch_oauth_metadata(self) -> tuple[Any, str | None, Any] | None:
        """Discover the metadata a refresh needs before it is sent: ``(document, advertised server, URL it was
        read from)``, or None. ``_hermes_apply_discovery`` installs and saves it. ``replacing`` below is a
        declined saved document, with the advertised server recorded for it. That server is asked while the resource still
        lists it (device login may have skipped the first one listed) or names none now; when the file names
        none either, the resource's 401 challenge is asked. Without any server the issuer of the sign-in decides
        (``flows._named_issuer_metadata``), unless the MCP host names another one. Redirects are followed as in the SDK's own
        discovery, so the replacement is found where the document came from."""
        from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- avoid coordinator<->client cycle
        httpx = sdk_httpx()
        if httpx is None:
            return None
        from mcp.client.auth.utils import (  # health: allow PLC0415 -- keep mcp SDK lazy on startup
            build_oauth_authorization_server_metadata_discovery_urls,
            build_protected_resource_metadata_discovery_urls,
            extract_resource_metadata_from_www_auth,
            handle_auth_metadata_response,
            handle_protected_resource_response,
        )
        server_url, storage = self.context.server_url, self._hermes_storage()
        replacing = storage.declined_metadata if storage is not None and self._hermes_metadata_owed() else None
        served_from, previous, names_another = None, self.context.auth_server_url, False
        unanswered: list[str] = []  # what was asked for in vain: no answer, or one that says to try later
        # Who the stored grant belongs to: another server's document is no replacement, whatever the host says now.
        owner = storage.sign_in_servers()[0].rstrip("/") if storage is not None and replacing else ""

        async def _send(client, url: str, label: str):
            try:
                resp, definite = await fetch_server_metadata(client, url, redirects=_MAX_DISCOVERY_REDIRECTS if replacing else 0)
                if not definite:
                    unanswered.append(label)
                return resp
            except httpx.HTTPError as exc:
                unanswered.append(label)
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
            nonlocal served_from, names_another
            ok, asm = await handle_auth_metadata_response(resp)
            if not ok:
                return True, None
            if replacing and resp.status_code == 200 and not (asm and self.context.auth_server_url):
                asm = _auth_flows.refresh_metadata(resp)
            if replacing and not self.context.auth_server_url:
                names_another, served_from = _auth_flows.issuer_named_in(resp) not in ("", owner), resp.url
                return True, None if names_another else asm
            if asm and not self._hermes_prefetched_metadata_names_server(asm, resp):
                logger.warning("MCP OAuth '%s': ignoring authorization-server metadata from %s: its issuer %s is not "
                               "the server it was fetched for", self._hermes_server_name, resp.url, asm.issuer)
                return True, None
            served_from = resp.url
            return (True, asm) if asm else (False, None)

        async def _confirmed_by_issuer(metadata, url):
            """The document of the MCP host that names an issuer elsewhere, or that issuer's own one."""
            async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as reader:
                found, server, url = await _auth_flows._named_issuer_metadata(reader, server_url, metadata, url, owner=owner)
            if server:
                self.context.auth_server_url = server
            return found, url

        async def _challenged_prm(client):
            """The metadata the resource's 401 challenge points at, for a ``ping`` without credentials."""
            ping = client.build_request("POST", server_url, json={"jsonrpc": "2.0", "id": 0, "method": "ping"},
                                        headers={"Accept": "application/json, text/event-stream"})
            try:
                challenge = await client.send(stamp_default_user_agent(ping), stream=True)
                await challenge.aclose()  # an open event stream is not waited for
            except httpx.HTTPError as exc:
                self._log_nonfatal("asking the resource for its challenge", exc)
                return None
            url = extract_resource_metadata_from_www_auth(challenge)
            found = await _first_valid([url], "PRM", _parse_prm) if url else None
            if found:
                await self._validate_resource_match(found)
            return found

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                prm_urls = build_protected_resource_metadata_discovery_urls(None, server_url)
                prm = await _first_valid(prm_urls, "PRM", _parse_prm)
                saved = replacing[1] if replacing else None
                if replacing and not (prm or previous or saved):
                    prm = await _challenged_prm(client)
                if prm:
                    self.context.protected_resource_metadata = prm
                    if prm.authorization_servers:
                        listed = [str(url) for url in prm.authorization_servers]
                        asked = (saved or owner).rstrip("/")
                        self.context.auth_server_url = next((url for url in listed if url.rstrip("/") == asked), listed[0])
                elif saved and not previous:
                    self.context.auth_server_url = saved
                asm_urls = build_oauth_authorization_server_metadata_discovery_urls(
                    self.context.auth_server_url, server_url
                )
                asm = await _first_valid(asm_urls, "ASM", _parse_asm)
            if replacing and not asm and self.context.auth_server_url and "ASM" not in unanswered:
                raise SignInServerPublishesNothing("No usable OAuth authorization server metadata", [self.context.auth_server_url])
            if (replacing and not self.context.auth_server_url and not names_another
                    and not (asm and served_by_advertised_server(str(asm.issuer), str(served_from)))):
                asm, served_from = await _confirmed_by_issuer(asm, served_from)
            if not asm:
                return None
            logger.debug("MCP OAuth '%s': pre-flight ASM discovered token_endpoint=%s",
                         self._hermes_server_name, asm.token_endpoint)
            return asm, self.context.auth_server_url, served_from
        finally:
            if replacing:
                self.context.auth_server_url = previous

    def _hermes_prefetched_metadata_names_server(self, metadata: Any, response: Any) -> bool:
        """The issuer check the sign-in flow applies to discovered metadata (RFC 8414 §3.3), for a document
        fetched before any request: its endpoints are used for a refresh, which carries the client's
        credentials. With PRM the issuer must name the advertised server in a shape the sign-in accepts (the
        server itself, either root slash, its origin from its own well-known URL, the Entra template).
        Without PRM it must live on the resource's host (the device flow's no-PRM path also takes an issuer on
        another host that stands behind the endpoints, so a device sign-in whose metadata names another host
        refreshes at the SDK's fallback endpoint once that metadata is lost)."""
        from mcp.client.auth.utils import issuers_match  # health: allow PLC0415 -- the MCP SDK is imported lazily across this module
        advertised, issuer = self.context.auth_server_url, str(metadata.issuer)
        if advertised:
            return (issuers_match(issuer, str(advertised)) or metadata_issued_by_origin(metadata, advertised, response)
                    or entra_issuer_template_matches(metadata, advertised))
        origin = urlsplit(super()._expected_issuer())
        return urlsplit(issuer)[:2] == origin[:2]

    def _persist_oauth_metadata_if_changed(self) -> None:
        meta = self.context.oauth_metadata
        storage = self._hermes_storage()
        if meta is None or storage is None:
            return
        existing, (known, server) = storage.load_oauth_metadata(), self._hermes_metadata_label()
        if (existing is None or str(existing.token_endpoint) != str(meta.token_endpoint)
                or storage.loaded_metadata_server != (known, server)):
            storage.save_oauth_metadata(meta, server=server, known=known, served_from=self._hermes_metadata_served_from)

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

        refreshed_on_401 = False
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
                        # In place: connect-error formatting prints the whole exception chain.
                        exc.args = (_plain_registration_error(str(exc)),)
                        if discovery_failures and self.context.oauth_metadata is None:
                            raise _with_discovery_context(exc, discovery_failures) from exc
                        raise
                    # Within a flow the SDK replaces the loaded record only through None (refused for
                    # this server, then registered; rediscovery sends a request in between), so a request
                    # sent while there is none means whatever comes next is not the configured client.
                    # A reload from disk is judged in _initialize.
                    if self.context.client_info is None:
                        self._hermes_configured_client_refused = True
                    self._hermes_metadata_label()  # label a document the step just installed
                    if out is not request:
                        try:
                            out = self._hermes_pin_registration_scope(out)
                        except OAuthFlowError as exc:
                            thrown = exc
                            continue
                        self._hermes_stamp_outgoing(out)
                        # httpx applies a client's timeout only to the request handed to ``send()``, not to
                        # the ones an auth flow yields: a sign-in server that accepts the connection and
                        # then says nothing held this flow, and every call behind its lock, without limit.
                        out.extensions.setdefault("timeout", dict.fromkeys(
                            ("connect", "read", "write", "pool"), _OAUTH_REQUEST_TIMEOUT_SECONDS))
                    try:
                        sent = yield out
                        if (again := await entra_refresh_retry(self.context.current_tokens, out, sent)) is not None:
                            sent = yield again
                    except GeneratorExit:
                        await inner.aclose()
                        raise
                    except BaseException as exc:  # health: allow BLE001 -- forward caller exception into inner SDK auth generator
                        sent, thrown = None, exc
                    else:
                        if out is request and not refreshed_on_401 and self._hermes_refreshes_on(sent):
                            # Kept with the token, so a later request refreshes too if this one cannot.
                            refreshed_on_401, self.context.token_expiry_time = True, time.time() - 1
                            self._hermes_refused_token = self.context.current_tokens.access_token
                            await inner.aclose()
                            break
                        self._hermes_last_read = getattr(sent, "url", None)
                        sent = await self._hermes_inspect_response(request, out, sent, discovery_failures)
                        self._hermes_metadata_label()
            finally:
                await self._hermes_release_refresh_fence()

    def _hermes_refreshes_on(self, response) -> bool:
        """Whether a resource answer means "refresh and send again", not the SDK's new sign-in: a 401 while
        metadata is owed, or once another request has marked the same token as due for that reason."""
        return (getattr(response, "status_code", None) == 401 and self.context.can_refresh_token()
                and (self._hermes_metadata_owed() or not self.context.is_token_valid()))

    def _hermes_token_due_soon(self) -> bool:
        """Whether a token request is due, or will be within ``_SET_ASIDE_RECHECK_MARGIN_SECONDS``."""
        expiry = self.context.token_expiry_time
        return (not self.context.is_token_valid()
                or (expiry is not None and expiry - time.time() <= _SET_ASIDE_RECHECK_MARGIN_SECONDS))

    def _hermes_refuses_step_up(self, response) -> bool:
        """Whether a tool call's 403 ``insufficient_scope`` goes back to the call as it is, because nobody is
        there to approve more access. The SDK's step-up would raise inside the transport's request task, which
        closes the session, and the call would only see "Connection closed".

        With a user there, it still goes back when the server names no scope the sign-in lacks, or only ones the
        provider did not grant when this sign-in asked for them: the same consent page would open again on every
        such call (#163259)."""
        if _TOOL_CALL_REJECTIONS.get() is None or (needed := insufficient_scope(response)) is None:
            return False
        if _auth_flows.get_dashboard_oauth_flow() is None and not _is_interactive():
            return True
        tokens = self.context.current_tokens
        if tokens is None or not self.context.is_token_valid():
            return False
        asked_with, not_granted = self._hermes_not_granted
        settled = _scope_names(tokens.scope) | (not_granted if asked_with == tokens.access_token else set())
        return _scope_names(needed) <= settled

    async def async_auth_flow(self, request):
        if self._hermes_grant_set_aside and self._hermes_token_due_soon():
            self._hermes_grant_set_aside, self._initialized = False, False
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
                    self._hermes_early.on_request(self)
                    self.context.lock.release()
                    resource_lock_released = True
                else:
                    try:
                        await self._maybe_reject_fabricated_registration(outgoing)
                    except Exception:
                        await inner.aclose()
                        raise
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
                if outgoing is request and self._hermes_refuses_step_up(incoming):
                    await inner.aclose()
                    self._persist_oauth_metadata_if_changed()  # also the answer after an approval in this flow
                    break
                await self._maybe_flag_poisoned_client(incoming)
                outgoing = await inner.asend(incoming)
        except StopAsyncIteration:
            self._persist_oauth_metadata_if_changed()
        finally:
            with anyio.CancelScope(shield=True):
                if resource_lock_released:
                    await self.context.lock.acquire()
                # httpx closes this flow when a yielded request fails (a timeout). Close the inner one here, in
                # the task that holds the SDK's lock and the refresh fence, not whenever it is collected.
                await inner.aclose()
        if retry_after_concurrent_auth:
            yield request
            self._persist_oauth_metadata_if_changed()


_HERMES_PROVIDER_CLS: Optional[type] = HermesMCPOAuthProvider if _SDK_AVAILABLE else None


class MCPOAuthManager:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _ProviderEntry] = {}
        self._entries_lock = threading.Lock()
        self._inflight_tasks: set[asyncio.Task] = set()

    def get_or_build_provider(self, server_name: str, server_url: str, oauth_config: Optional[dict],
                              headers: Optional[dict] = None) -> Optional[Any]:
        """Cached OAuth provider for ``server_name``. ``headers`` (the server's resolved configured headers,
        from the connect path) replace the provider's set for its OAuth requests on every connect."""
        key = self._key(server_name)
        fp = _config_fingerprint(oauth_config)
        with self._entries_lock:
            entry = self._entries.get(key)
            if entry is not None and (entry.server_url != server_url or entry.config_fingerprint != fp):
                logger.info("MCP OAuth '%s': endpoint/config changed, discarding cache", server_name)
                entry = None
            if entry is None:
                entry = self._entries[key] = _ProviderEntry(
                    server_url=server_url,
                    oauth_config=oauth_config,
                    config_fingerprint=fp,
                )
            if entry.provider is None:
                entry.provider = self._build_provider(server_name, entry, key[0])
            if headers is not None and entry.provider is not None:
                entry.provider.set_forward_headers(headers)
            return entry.provider

    @staticmethod
    def _key(server_name: str, hermes_home: str | Path | None = None) -> tuple[str, str]:
        return (str(_auth_storage.oauth_home(hermes_home).expanduser().resolve(strict=False)), server_name)

    def _build_provider(self, server_name: str, entry: _ProviderEntry, home_key: str) -> Optional[Any]:
        if _HERMES_PROVIDER_CLS is None:
            logger.warning("MCP OAuth '%s': SDK auth module unavailable", server_name)
            return None
        from tools.mcp.auth.flows import get_dashboard_oauth_flow
        if not _auth_storage._OAUTH_AVAILABLE:
            return None
        cfg, storage = prepare_oauth_config(server_name, entry.server_url, entry.oauth_config)
        if get_dashboard_oauth_flow() is None and not _is_interactive() and not storage.has_cached_tokens():
            raise OAuthNonInteractiveError(
                f"MCP OAuth for '{server_name}': non-interactive environment and no cached tokens found "
                f"(looked for {storage._tokens_path()}). "
                f"Run `hermes mcp login {server_name}` interactively first to complete initial authorization."
            )
        return _HERMES_PROVIDER_CLS(
            server_name=server_name,
            preregistered=bool(cfg.get("client_id")),
            hermes_home=home_key,
            scope_filled_in=not (entry.oauth_config or {}).get("scope"),
            server_url=entry.server_url,
            **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False),
        )

    def remove(self, server_name: str, *, hermes_home: str | Path | None = None) -> _ProviderEntry | None:
        entry = self.evict(server_name, hermes_home=hermes_home)
        remove_oauth_tokens(server_name, hermes_home=hermes_home)
        logger.info("MCP OAuth '%s': evicted from cache and removed from disk", server_name)
        return entry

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
                version = file_cache_version(
                    _get_token_dir(hermes_home) / f"{_safe_filename(server_name)}.json",
                    always_digest=True,
                )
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

    def metadata_outage(self, server_name: str) -> ConnectionError | None:
        """The temporary failure this server's stored sign-in is waiting out, if any."""
        with self._entries_lock:
            entry = self._entries.get(self._key(server_name))
        return entry.provider._hermes_metadata_outage() if entry is not None and entry.provider is not None else None

    def known_scopes(self, server_name: str) -> str:
        """The scopes in this server's ``oauth.scope``, then any others its stored sign-in carries."""
        with self._entries_lock:
            entry = self._entries.get(self._key(server_name))
        if entry is None or entry.provider is None:
            return ""
        tokens = entry.provider.context.current_tokens
        both = (entry.provider._hermes_configured_scope, tokens.scope if tokens is not None else None)
        return " ".join(dict.fromkeys(" ".join(scope or "" for scope in both).split()))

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
