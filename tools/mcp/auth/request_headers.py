"""The headers Hermes puts on the OAuth requests of an MCP sign-in."""

from __future__ import annotations

from typing import Any

from hermes_cli.version_info import hermes_user_agent

# The SDK owns these on an OAuth request, or they belong to the MCP session; a configured value never replaces them.
_UNFORWARDED_HEADERS = frozenset({"accept", "authorization", "content-type", "content-length", "host",
                                  "mcp-session-id", "mcp-protocol-version"})


def _default_auth_request_user_agent() -> str:
    """``Hermes-Agent/<version>`` for SDK-built OAuth requests that would otherwise carry no User-Agent at
    all; versioned so an operator debugging a WAF block can tell which client they are looking at."""
    return hermes_user_agent("Hermes-Agent")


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


def stamp_configured_headers(request, headers, server_url: str, client_defaults=None):
    """Add a server's configured ``headers`` to an OAuth request bound for the MCP server's own origin.

    An auth proxy in front of the MCP host (Cloudflare Access service tokens, an API-gateway key) turns
    away every request without its headers, and the SDK-built discovery, registration and token requests
    never carry the client's default headers (see ``stamp_default_user_agent``), so login died on the
    proxy's 302 (#155708). Same origin only: the headers already go there on every MCP request, while an
    authorization server elsewhere must never receive them; the SDK follows a redirect of an OAuth request
    only within its origin, so none carries them off it either. A header the request already has wins,
    unless it is just a default: Hermes' own User-Agent, or one of the HTTP client's (*client_defaults*)."""
    if not headers:
        return request
    url = request.url
    origin = type(url)(server_url)  # same URL type as the request, so default ports compare equal
    if (url.scheme, url.host, url.port) != (origin.scheme, origin.host, origin.port):
        return request
    for name, value in headers.items():
        present = request.headers.get(name)
        if name.lower() in _UNFORWARDED_HEADERS:
            continue
        if (present is None or (client_defaults is not None and present == client_defaults.get(name))
                or (name.lower() == "user-agent" and present == _default_auth_request_user_agent())):
            request.headers[name] = value
    return request


def forwarding_configured_headers(client: Any, headers, server_url: str) -> Any:
    """*client*, set up to put the configured ``headers`` on every request it sends (``stamp_configured_headers``)."""
    async def _stamp(request) -> None:
        stamp_configured_headers(request, headers, server_url, client.headers)

    client.event_hooks = {"request": [_stamp]}
    return client
