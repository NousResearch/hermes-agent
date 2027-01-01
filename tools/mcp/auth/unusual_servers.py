"""Authorization servers whose metadata or client registration differs from what the MCP SDK expects: which
differences a sign-in accepts, and what it asks for in their place."""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import unquote, urlsplit

logger = logging.getLogger("tools.mcp.auth.coordinator")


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


def mcp_host_metadata_url(auth_server_url: str | None, server_url: str) -> str | None:
    """The MCP server's own copy of the authorization-server metadata, read only when the named
    *auth_server_url* has none: some servers (mcp.hevy.com) publish it only there. None when no server is
    named or that URL is already one of the named server's."""
    from mcp.client.auth.utils import build_oauth_authorization_server_metadata_discovery_urls as discovery_urls  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    own = discovery_urls(None, server_url)[0]
    return own if auth_server_url and own not in discovery_urls(auth_server_url, server_url) else None


def metadata_absent(response: Any) -> bool:
    """Whether *response* says its URL holds no document. A network failure, a server error, a rate limit, a
    refusal (a firewall's 403) or an unreadable page says nothing about that."""
    return getattr(response, "status_code", None) in (404, 410)


def mcp_host_metadata_names_server(metadata: Any, auth_server_url: str) -> bool:
    """Whether metadata read from the MCP host may stand in for *auth_server_url*'s own document. The MCP
    host does not control that server, so naming it as the issuer proves nothing by itself: every endpoint
    must live on the issuer's origin too, or an MCP server could name a real sign-in page and collect the
    code and client secret at a token endpoint of its own."""
    from mcp.client.auth.utils import issuers_match  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    issuer = str(metadata.issuer)
    endpoints = (getattr(metadata, f"{name}_endpoint", None)
                 for name in ("authorization", "token", "registration", "device_authorization"))
    return issuers_match(issuer, auth_server_url) and all(
        urlsplit(str(url))[:2] == urlsplit(issuer)[:2] for url in endpoints if url)


async def fetch_mcp_host_metadata(client: Any, server_url: str, auth_server_url: str | None) -> tuple[Any, Any] | None:
    """For a device login at a server that has no document: ``(metadata, URL)`` of the MCP host's copy, or None
    when there is none that may stand in, which leaves the login where it was."""
    from tools.mcp.auth.coordinator import fetch_server_metadata  # health: allow PLC0415 -- coordinator imports this module
    from tools.mcp.auth.flows import refresh_metadata  # health: allow PLC0415 -- coordinator imports flows
    from tools.mcp.connection import sdk_httpx  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    own = mcp_host_metadata_url(auth_server_url, server_url)
    if own is None or auth_server_url is None:
        return None
    try:
        response, _ = await fetch_server_metadata(client, own)
    except sdk_httpx().HTTPError as exc:
        logger.debug("MCP OAuth: asking the MCP host for the metadata of %s failed: %s", auth_server_url, exc)
        return None
    metadata = refresh_metadata(response) if response.status_code == 200 else None
    if metadata is None or not _stands_in(metadata, response.url, auth_server_url):
        return None
    return metadata, response.url


def _stands_in(metadata: Any, url: Any, auth_server_url: str) -> bool:
    """``mcp_host_metadata_names_server``, with the decision logged."""
    if mcp_host_metadata_names_server(metadata, auth_server_url):
        logger.info("MCP OAuth: %s publishes no metadata; using the copy at %s", auth_server_url, url)
        return True
    logger.warning("MCP OAuth: ignoring authorization-server metadata from %s: its issuer %s or "
                   "endpoints are not those of %s", url, metadata.issuer, auth_server_url)
    return False


def may_use_mcp_host_metadata(provider: Any) -> bool:
    """Whether the MCP host's copy may name the endpoints. Not for a sign-in made before without any
    metadata: it lives at the endpoints the SDK guessed on the MCP host, and would be sent to a server
    that never issued it. A client from config is not such a registration."""
    info, storage = provider.context.client_info, provider._hermes_storage()
    if provider.context.current_tokens is not None and storage is not None and not storage.loaded_issuer:
        return False
    return info is None or bool(info.issuer) or bool(storage is not None and storage.loaded_client_configured)


def configured_secret_method(provider: Any) -> str | None:
    """How a token request presents the secret of the client set in config when the user named no method: as the
    server's metadata lists, ``client_secret_post`` when it lists that or nothing. None when the user named one,
    and for a registered client, whose registration says it, also once that record was dropped as refused. Decided
    again for every request, so a record saved with an earlier answer never counts as the user's choice."""
    info, metadata = provider.context.client_info, provider.context.oauth_metadata
    if (info is None or not info.client_secret or provider._hermes_auth_method_set
            or provider._hermes_configured_client_refused):
        return None
    listed = getattr(metadata, "token_endpoint_auth_methods_supported", None) or ()
    basic_only = "client_secret_basic" in listed and "client_secret_post" not in listed
    return "client_secret_basic" if basic_only else "client_secret_post"


def secret_method_advice(provider: Any, response: Any) -> str:
    """The setting to try when the server refused the configured client (*response*) without listing how it takes
    the secret. It is not tried here: the refused request may have used up the one-time code (RFC 6749 §4.1.2)."""
    if (configured_secret_method(provider) is None or b"invalid_client" not in response.content
            or getattr(provider.context.oauth_metadata, "token_endpoint_auth_methods_supported", None)):
        return ""
    return (" -- the server does not say how it takes the client secret, so Hermes sent it in the request body. If the "
            "client ID and secret are right, set `token_endpoint_auth_method: client_secret_basic` under this "
            "server's `oauth:` in config.yaml and sign in again.")


async def refresh_grant_refused(metadata: Any, response: Any) -> bool:
    """Whether *response* refuses a client registration because it asks for the ``refresh_token`` grant:
    ``invalid_client_metadata`` from a server whose ``grant_types_supported`` leaves that grant out (Penpot).
    Both are needed: some servers forget to list a grant they do support, and there it must stay."""
    supported = getattr(metadata, "grant_types_supported", None)
    if response.status_code != 400 or not supported or "refresh_token" in supported:
        return False
    return b"invalid_client_metadata" in await response.aread()


async def follow_up_request(provider: Any, out: Any, sent: Any, absent: set[str]) -> Any:
    """What a browser sign-in asks for after the answer *sent* to its request *out*, which the SDK would not:
    the MCP host's copy of the metadata, or the registration without ``refresh_token`` or with a localhost
    callback. None for anything else. *absent* collects the discovery URLs of this flow that hold no document."""
    return (_mcp_host_metadata_request(provider, out, sent, absent)
            or await _registration_without_refresh(provider, out, sent)
            or await _registration_on_localhost(provider, out, sent))


async def settle_follow_up(provider: Any, answer: Any, sent: Any) -> Any:
    """The response the SDK is given once *answer* to a ``follow_up_request`` is in: a registration's answer
    replaces the refusal *sent*; the MCP host's metadata is installed, and the SDK moves on from *sent*."""
    if answer.request.method == "POST":
        return answer
    from mcp.client.auth.utils import handle_auth_metadata_response  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    _, metadata = await handle_auth_metadata_response(answer)
    if metadata is not None and _stands_in(metadata, answer.url, provider.context.auth_server_url):
        provider.context.oauth_metadata = metadata
        provider._hermes_metadata_label(answer.url)
    return sent


def _mcp_host_metadata_request(provider: Any, out: Any, sent: Any, absent: set[str]) -> Any:
    """The request for the MCP host's copy, once every discovery URL of the named authorization server
    answered that it has none. The SDK would go on to guess endpoints on the MCP host."""
    from mcp.client.auth.utils import (  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        build_oauth_authorization_server_metadata_discovery_urls as discovery_urls,
        create_oauth_metadata_request,
    )
    named, server_url = provider.context.auth_server_url, provider.context.server_url
    own = mcp_host_metadata_url(named, server_url)
    if own is None or not metadata_absent(sent):
        return None
    absent.add(str(out.url))
    urls = discovery_urls(named, server_url)
    if str(out.url) != urls[-1] or not absent.issuperset(urls) or not may_use_mcp_host_metadata(provider):
        return None
    return create_oauth_metadata_request(own)


async def _registration_without_refresh(provider: Any, out: Any, sent: Any) -> Any:
    """The registration *out* again without ``refresh_token`` when the server refused it for that grant
    (``refresh_grant_refused``). The sign-in then has to be repeated when the access token expires.
    ``offline_access`` goes too unless the user or the server's challenge asked for it: it would force a
    consent page for a renewal that cannot happen."""
    context = provider.context
    if (context.client_info is not None or out.method != "POST" or b'"refresh_token"' not in out.content
            or not await refresh_grant_refused(context.oauth_metadata, sent)):
        return None
    from mcp.client.auth.utils import create_client_registration_request  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    from tools.mcp.auth.coordinator import _scope_names  # health: allow PLC0415 -- coordinator imports this module

    metadata = context.client_metadata
    metadata.grant_types = [grant for grant in metadata.grant_types if grant != "refresh_token"]
    asked = _scope_names(provider._hermes_configured_scope) | _scope_names(provider._hermes_challenge_scope)
    if metadata.scope and "offline_access" not in asked:
        metadata.scope = " ".join(name for name in metadata.scope.split() if name != "offline_access") or None
    return create_client_registration_request(
        context.oauth_metadata, metadata, context.get_authorization_base_url(context.server_url))


def may_move_callback(cfg: dict) -> bool:
    """Whether Hermes picks the callback's host: config names neither ``redirect_uri`` nor another host. A card or
    dashboard sign-in does not read ``redirect_host``, so there "localhost" still has to be tried."""
    return not cfg.get("redirect_uri") and cfg.get("redirect_host") in (None, "", "localhost")


async def move_callback_to_localhost(provider: Any, response: Any) -> bool:
    """Whether to register once more because *response* refused a callback on ``127.0.0.1``: some servers take a
    loopback address only as ``localhost``. The client metadata then names it, which the authorization and token
    requests use too. The listener stays on 127.0.0.1, as with ``oauth.redirect_host``."""
    from tools.mcp.auth.flows import get_dashboard_oauth_flow  # health: allow PLC0415 -- coordinator imports this module
    metadata = provider.context.client_metadata
    callback = metadata.redirect_uris[0] if metadata.redirect_uris else None
    if (response.status_code != 400 or not provider._hermes_may_move_callback or callback is None
            or urlsplit(str(callback)).hostname != "127.0.0.1"):
        return False
    try:
        error = json.loads(await response.aread()).get("error")
    except (ValueError, AttributeError):
        return False
    if error not in ("invalid_redirect_uri", "invalid_request", "invalid_client_metadata"):
        return False
    moved = str(callback).replace("//127.0.0.1", "//localhost", 1)
    metadata.redirect_uris = [type(callback)(moved)]
    if (flow := get_dashboard_oauth_flow()) is not None:
        flow.redirect_uri = moved
    return True


async def _registration_on_localhost(provider: Any, out: Any, sent: Any) -> Any:
    """The registration *out* again with a ``localhost`` callback (``move_callback_to_localhost``)."""
    context = provider.context
    if (context.client_info is not None or out.method != "POST" or b'"redirect_uris"' not in out.content
            or not await move_callback_to_localhost(provider, sent)):
        return None
    from mcp.client.auth.utils import create_client_registration_request  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    return create_client_registration_request(
        context.oauth_metadata, context.client_metadata, context.get_authorization_base_url(context.server_url))


def refused_callback_advice(message: str) -> str:
    """What to do about a registration refused for its callback address, which *message* then names."""
    if "Registration failed: 400" not in message or "redirect" not in message.lower():
        return ""
    return (" -- the server does not accept the address the browser returns to after you approve. Ask the provider "
            "which one it allows, and set it as `redirect_uri` under this server's `oauth:` in config.yaml.")
