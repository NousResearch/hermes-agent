"""Listener boundary primitives shared by the dashboard app and the gateway's session listener:
Host validation, the auth-gate decision and the native WebSocket ticket subprotocol.

Import-light on purpose (no FastAPI): ``gateway.run_api`` serves the native session WebSocket
without importing the dashboard app (about 690 routes, ~0.6 s), and must apply the same
DNS-rebinding Host check and gate decision. ``hermes_cli.web_server`` and
``hermes_cli.web_server_chat`` re-export these names, so ``web_server.<name>`` keeps working.
"""

import hmac
import ipaddress
import os
import re
import urllib.parse
from typing import Optional

# Accepted Host values for loopback binds. DNS rebinding TTL-flips an attacker
# hostname to 127.0.0.1 so the browser treats it as same-origin; validating Host
# at the app layer rejects it. See GHSA-ppp5-vxwm-4cf7.
_LOOPBACK_HOST_VALUES: frozenset = frozenset({"localhost", "127.0.0.1", "::1"})

# Starlette's TestClient reports the peer as "testclient"; treat it as
# loopback so tests don't need to rewrite request scope.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})

# Desktop file.attach sends a whole base64 data URL in one JSON-RPC frame;
# uvicorn's 16 MiB default rejects files under the 256 MiB raw attach cap.
_DESKTOP_ATTACHMENT_WS_MAX_BYTES = 384 * 1024 * 1024


class DashboardAuthRefusal(SystemExit):
    """The auth gate refused a gated bind because no sign-in provider is registered.

    ``code`` is the actionable message, as for any ``SystemExit(<message>)``; the gateway's Webapp
    listener reports it as its fallback reason. The type lets both the gateway
    (``gateway.run_bootstrap``) and the standalone dashboard (``main_dashboard``) leave with
    ``exit_status``: EX_CONFIG when the configuration decided it, 1 (restarted) when
    ``retryable``, i.e. a plugin that could register a provider failed to load or plugin loading
    had not finished.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable

    @property
    def exit_status(self) -> int:
        """1 when a restart may register a provider, else EX_CONFIG, which the generated gateway
        units and the Docker dashboard slot park on instead of restarting into the same refusal."""
        from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE

        return 1 if self.retryable else GATEWAY_FATAL_CONFIG_EXIT_CODE


def is_provisioned_session_token(candidate: str, state=None) -> bool:
    """True when *candidate* matches a provisioned ``HERMES_DASHBOARD_SESSION_TOKEN`` preserved on
    *state* alongside the Webapp's rotatable browser credential."""
    if not candidate or state is None:
        return False
    provisioned = getattr(state, "provisioned_session_token", None)
    return bool(provisioned) and hmac.compare_digest(candidate.encode(), provisioned.encode())


def matches_loopback_session_token(candidate: str, session_token: str, state=None) -> bool:
    """True when *candidate* matches *session_token* or a provisioned ``HERMES_DASHBOARD_SESSION_TOKEN``
    preserved on *state* alongside the Webapp's rotatable browser credential."""
    if not candidate:
        return False
    if session_token and hmac.compare_digest(candidate.encode(), session_token.encode()):
        return True
    return is_provisioned_session_token(candidate, state)


def loopback_browser_token(request, session_token: str, header_name: str) -> Optional[str]:
    """Return the browser credential *request* presented on the loopback gate, or None when it
    authenticated with the provisioned ``HERMES_DASHBOARD_SESSION_TOKEN`` (or carried no token).

    Matches ``web_server._has_valid_session_token`` header precedence (dedicated session header
    before ``Authorization: Bearer``). A presented token that matches neither current credential
    (such as a stale browser token racing ``browser_credential.rotate()``) is still returned so
    generation binding fails closed on sign-out."""
    state = request.app.state
    session_header = request.headers.get(header_name, "")
    auth = request.headers.get("authorization", "")
    bearer = auth[7:] if auth.startswith("Bearer ") else ""
    for candidate in (session_header, bearer):
        if not candidate:
            continue
        if is_provisioned_session_token(candidate, state):
            return None
        if session_token and hmac.compare_digest(candidate.encode(), session_token.encode()):
            return candidate
    return session_header or bearer or None


def _dashboard_public_hosts() -> frozenset[str]:
    """Return the exact hostname declared by ``dashboard.public_url``.

    One source of truth for OAuth redirects, Host and WS Origin validation.
    Malformed or unset values fail closed as an empty set.
    """
    from hermes_cli.dashboard_auth.prefix import resolve_public_url

    return public_url_hosts(resolve_public_url())


def public_url_hosts(public_url: str) -> frozenset[str]:
    """The exact hostname *public_url* declares, as the trusted public host set; empty when unset or
    malformed."""
    try:
        hostname = urllib.parse.urlparse(public_url).hostname if public_url else None
    except ValueError:
        hostname = None
    return frozenset({hostname.lower()}) if hostname else frozenset()


def _host_header_hostname(host_header: str) -> str:
    """Return a normalized hostname from a valid HTTP Host authority.

    Host headers are authorities, not full URLs. Reject ambiguous ports,
    malformed IPv6 brackets, and URL syntax so validation always fails closed.
    """
    value = (host_header or "").strip()
    if not value or "://" in value or any(c in value for c in '"\'<> \n\r\t/?#@'):
        return ""

    if value.startswith("["):
        close = value.find("]")
        if close == -1:
            return ""
        hostname = value[1:close]
        # Bracket notation is reserved for IPv6 literals.
        if ":" not in hostname:
            return ""
        suffix = value[close + 1:]
        if suffix and not re.fullmatch(r":\d+", suffix):
            return ""
        return hostname.lower()

    # Unbracketed IPv6 authorities are ambiguous with a port separator.
    if value.count(":") > 1:
        return ""
    if ":" in value:
        hostname, port = value.rsplit(":", 1)
        if not hostname or not port.isdigit():
            return ""
        return hostname.lower()
    return value.lower()


def _is_accepted_host(
    host_header: str,
    bound_host: str,
    trusted_public_hosts: frozenset[str] = frozenset(),
    loopback_companion: bool = False,
) -> bool:
    """True if the Host header targets the interface we bound to.

    Accepts:
    - Exact bound host (with or without port suffix)
    - Loopback aliases when bound to loopback, or when the listener also binds a loopback
      socket beside a specific address (*loopback_companion*: the gateway's Webapp)
    - Exact operator-declared public hosts (with or without port suffix)
    - Any host when bound to 0.0.0.0 (explicit opt-in to non-loopback,
      no protection possible at this layer)
    """
    host_only = _host_header_hostname(host_header)
    if not host_only:
        return False
    # All-interfaces bind: no Host-layer defence is possible; rely on operator
    # network controls.
    if host_only in trusted_public_hosts or bound_host in {"0.0.0.0", "::"}:
        return True
    bound_lc = bound_host.lower()
    if bound_lc in _LOOPBACK_HOST_VALUES or (loopback_companion and host_only in _LOOPBACK_HOST_VALUES):
        return host_only in _LOOPBACK_HOST_VALUES
    return host_only == bound_lc


#: Headers a reverse proxy, tunnel or CDN adds when it relays a request. The repo's trusted-proxy
#: normalisation (uvicorn ``proxy_headers`` with ``dashboard.trusted_proxies``) reads the
#: X-Forwarded-For/Proto pair; the rest are the other common relay markers (RFC 7239, nginx,
#: Cloudflare, Akamai). Any one of them means the request did not come straight from a local client.
_RELAY_HEADERS = frozenset({
    "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-forwarded-port",
    "x-forwarded-server", "x-forwarded-prefix", "x-real-ip", "cf-connecting-ip", "cf-ray",
    "true-client-ip", "via"})


def _is_loopback_peer_host(host: str) -> bool:
    if host in _LOOPBACK_HOSTS:
        return True
    # A dual-stack :: listener reports IPv4 peers as IPv4-mapped IPv6 addresses.
    try:
        mapped = ipaddress.IPv6Address(host).ipv4_mapped
    except ValueError:
        return False
    return mapped is not None and str(mapped) in _LOOPBACK_HOSTS


def is_direct_loopback_request(conn) -> bool:
    """True when *conn* (a Starlette request or WebSocket) reached this listener directly from a
    client on this machine: a loopback socket peer (the gateway's saved raw peer when there is one),
    a loopback Host, and no relay header (``_RELAY_HEADERS``, in any letter case).

    This proves a direct local connection, not where the caller started. A same-machine tunnel that
    keeps the public Host fails the Host check; one that rewrites Host to ``localhost`` but adds
    forwarding headers fails the relay check; a LAN peer naming ``localhost`` fails the peer check.
    A local relay that rewrites Host and adds no forwarding header is indistinguishable from a local
    client and still passes: plain TCP forwarding (``ssh -L``, ``socat``) adds none to begin with,
    and a proxy can be set to strip them. Gate only values that are safe to leak that way."""
    # A saved but unknown socket peer must not inherit a proxy-rewritten client.
    peer = (conn.scope["hermes.gateway_socket_peer"] if "hermes.gateway_socket_peer" in conn.scope
            else conn.scope.get("client"))
    headers = conn.headers
    hosts = headers.getlist("host")
    return (bool(peer) and _is_loopback_peer_host(peer[0])
            and len(hosts) == 1 and _host_header_hostname(hosts[0]) in _LOOPBACK_HOST_VALUES
            and not any(name.lower() in _RELAY_HEADERS for name in headers.keys()))


def should_require_auth(host: str, allow_public: bool = False) -> bool:
    """True iff the auth gate must be active: any non-loopback bind.

    RFC1918 / CGNAT / link-local are deliberately PUBLIC — a hostile LAN device
    is the threat model. ``allow_public`` (legacy ``--insecure``) is accepted for
    old launch scripts but IGNORED since the June 2026 hermes-0day campaign.
    """
    return host not in _LOOPBACK_HOST_VALUES


def public_hosts_engage_gate(trusted_public_hosts: frozenset[str]) -> bool:
    """A non-loopback ``dashboard.public_url`` host engages the auth gate even on a loopback bind."""
    return any(h not in _LOOPBACK_HOST_VALUES for h in trusted_public_hosts)


def _desktop_loopback_auth_exempt(
    host: str,
    ssh_session_token: Optional[str] = None,
    ssh_owner_nonce: Optional[str] = None,
) -> bool:
    """True for a Desktop-owned loopback backend (#96490).

    A non-loopback ``dashboard.public_url`` would otherwise engage the
    ticket-only gate for the private loopback backends Desktop spawns, whose
    per-spawn session token the gate's WS path refuses — Desktop could not boot.
    The public dashboard is a separate non-loopback process that stays gated, so
    this never opens the public surface. Requires ALL of: loopback bind,
    ``HERMES_DESKTOP=1``, and an operator-minted credential (env token, SSH
    session token, or owner nonce).
    """
    return (
        host in _LOOPBACK_HOST_VALUES
        and os.environ.get("HERMES_DESKTOP") == "1"
        and bool(os.environ.get("HERMES_DASHBOARD_SESSION_TOKEN") or ssh_session_token or ssh_owner_nonce)
    )


def listener_auth_required(host: str, trusted_public_hosts: frozenset[str]) -> bool:
    """The ``app.state.auth_required`` value ``web_server._configure_auth_gate(host, False, None,
    None)`` resolves for a listener with no SSH credentials (the gateway's session listener)."""
    if _desktop_loopback_auth_exempt(host):
        return should_require_auth(host)
    return should_require_auth(host) or public_hosts_engage_gate(trusted_public_hosts)


_GATEWAY_WS_PROTOCOL = "hermes-gateway-v1"
_GATEWAY_WS_TICKET_PROTOCOL_PREFIX = "hermes-gateway-ticket."
_PLUGIN_WS_PROTOCOL = "hermes-plugin-v1"
_PLUGIN_WS_TICKET_PROTOCOL_PREFIX = "hermes-plugin-ticket."
_WORKER_WS_PROTOCOL_PREFIX = "hermes-worker."
_DEVICE_WORKER_WS_PROTOCOL = "hermes-device-worker-v1"
_DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX = "hermes-device-worker-ticket."


def ws_offered_protocols(ws) -> list[str]:
    """Return every offered ``Sec-WebSocket-Protocol`` token across all header lines."""
    headers = getattr(ws, "headers", None)
    if headers is None:
        return []
    getlist = getattr(headers, "getlist", None)
    values = getlist("sec-websocket-protocol") if callable(getlist) else [headers.get("sec-websocket-protocol", "")]
    return [token.strip() for raw in values if raw for token in str(raw).split(",") if token.strip()]


def _ws_subprotocol_ticket(ws, base_protocol: str, ticket_prefix: str) -> tuple[str, str]:
    """Return ``(ticket, reason)`` from an unambiguous ``Sec-WebSocket-Protocol`` set."""
    protocols = ws_offered_protocols(ws)
    ticket_protocols = [value for value in protocols if value.startswith(ticket_prefix)]
    if not ticket_protocols:
        return "", "none"
    if base_protocol not in protocols or len(ticket_protocols) != 1:
        return "", "invalid"
    ticket = ticket_protocols[0][len(ticket_prefix):]
    return (ticket, "ok") if ticket else ("", "invalid")


def _gateway_ws_ticket_from_subprotocol(ws) -> tuple[str, str]:
    """Return ``(ticket, reason)`` from an unambiguous gateway protocol set."""
    return _ws_subprotocol_ticket(ws, _GATEWAY_WS_PROTOCOL, _GATEWAY_WS_TICKET_PROTOCOL_PREFIX)


def _plugin_ws_ticket_from_subprotocol(ws) -> tuple[str, str]:
    """Return ``(ticket, reason)`` from an unambiguous plugin WebSocket protocol set."""
    return _ws_subprotocol_ticket(ws, _PLUGIN_WS_PROTOCOL, _PLUGIN_WS_TICKET_PROTOCOL_PREFIX)


def _device_worker_ws_ticket_from_subprotocol(ws) -> tuple[str, str]:
    """Return ``(ticket, reason)`` from an unambiguous device-worker WebSocket protocol set."""
    return _ws_subprotocol_ticket(ws, _DEVICE_WORKER_WS_PROTOCOL, _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX)


def ws_client_reason(ws, state) -> Optional[str]:
    """Rejection reason token for the WebSocket peer IP under listener *state*
    (``auth_required`` / ``bound_host``), or None when allowed.

    Loopback bind: only loopback peers (the legacy ``?token=`` is the only auth,
    LAN hosts must not get to guess it); an empty peer fails closed.  Explicit
    non-loopback bind (``--insecure``) or gated mode: any peer — DNS-rebinding is
    blocked by :func:`ws_host_origin_reason`, and in gated mode
    ``ws.client.host`` is the X-Forwarded-For value anyway.
    """
    if getattr(state, "auth_required", False):
        return None
    bound_host = (getattr(state, "bound_host", "") or "").strip().lower()
    if bound_host and bound_host not in _LOOPBACK_HOSTS:
        return None
    client_host = ws.client.host if ws.client else ""
    if not client_host:
        return f"missing_or_empty_peer bound={bound_host or '?'}"
    if client_host in _LOOPBACK_HOSTS:
        return None
    return f"peer_not_loopback peer={client_host} bound={bound_host or '?'}"


# CORS: this backend's own loopback origin (the port actually bound) and the desktop dev renderer it
# was spawned for, nothing else (web-dashboard.md § CORS). allow_origins=["*"] on 0.0.0.0 would let
# any website read/modify config and secrets; ANY local port would let a page previewed from another
# port (an agent-built site, Live Server, a compromised dev app) read index.html's session token and
# drive /api/pty. No fixed dev port is trusted either: 3000, 5173 and 5174 are where most local dev
# servers land (Vite takes 5174 when 5173 is busy). The dashboard's Vite dev server proxies with
# Host and Origin unchanged (web/vite.config.ts), so its page's upgrades name the Host they dial and
# ws_host_origin_reason admits them; it needs no grant here. The WebSocket Origin gate applies the
# same rule (ws_host_origin_reason).


def _loopback_origin(origin: str) -> Optional[tuple[str, str, int]]:
    """``(scheme, host, port)`` of an http(s) loopback origin (default port filled in), else None."""
    try:
        parsed = urllib.parse.urlparse(origin)
        port = parsed.port or {"http": 80, "https": 443}.get(parsed.scheme)
    except ValueError:  # malformed authority, out-of-range / non-numeric port
        return None
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOOPBACK_HOST_VALUES or parsed.hostname is None or port is None:
        return None
    return parsed.scheme, parsed.hostname, port


def public_url_origins(public_url: str) -> frozenset[tuple[str, str, int]]:
    """The loopback origin a ``public_url`` declares (a reverse proxy on another local port), as the
    set :func:`is_trusted_local_origin` reads from ``state.trusted_public_origins``; empty for an
    unset, malformed or non-loopback URL (a non-loopback Origin never meets the port check)."""
    origin = _loopback_origin(public_url) if public_url else None
    return frozenset({origin}) if origin else frozenset()


def _dashboard_public_origins() -> frozenset[tuple[str, str, int]]:
    """:func:`public_url_origins` of ``dashboard.public_url``."""
    from hermes_cli.dashboard_auth.prefix import resolve_public_url

    return public_url_origins(resolve_public_url())


def is_trusted_local_origin(origin: str, state) -> bool:
    """True for a loopback origin on *state*'s bound port, the exact origin of the configured public
    URL (``state.trusted_public_origins``: a proxy at ``https://localhost:8443`` that rewrites Host to
    the backend's), or the desktop dev renderer this backend serves. Electron hands its
    ``HERMES_DESKTOP_DEV_SERVER`` down to the backend it spawns, and worktree-ui-dev.md's ``hgui``
    slots run that renderer on 5174+N."""
    loopback = _loopback_origin(origin)
    if loopback is None:
        return False
    if loopback[2] == getattr(state, "bound_port", None):
        return True
    if loopback in (getattr(state, "trusted_public_origins", None) or frozenset()):
        return True
    return _loopback_origin(os.environ.get("HERMES_DESKTOP_DEV_SERVER", "")) == loopback


def ws_host_origin_reason(ws, state) -> Optional[str]:
    """``host_mismatch …`` / ``origin_mismatch …`` under listener *state*, or None when allowed.

    HTTP middleware does not run for WebSocket routes, so the DNS-rebinding
    Host check is repeated here; an Origin header, when present, must target the
    bound host.  Non-web origins (packaged Electron: file://, null, app://) are
    trusted — the credential check is the real auth boundary there.
    """
    bound_host = getattr(state, "bound_host", None)
    if not bound_host:
        return None
    trusted_public_hosts = getattr(state, "trusted_public_hosts", frozenset())
    companion = bool(getattr(state, "loopback_companion", None))
    host_header = ws.headers.get("host", "")
    if not _is_accepted_host(host_header, bound_host, trusted_public_hosts, companion):
        return f"host_mismatch host={host_header or '?'} bound={bound_host}"
    origin = ws.headers.get("origin", "")
    if not origin:
        return None
    try:
        parsed = urllib.parse.urlparse(origin)
    except ValueError:  # malformed authority, e.g. "http://[::1" — fail closed
        parsed = None
    if parsed is not None and parsed.scheme not in {"http", "https"}:
        return None
    if parsed is None or not parsed.netloc or not _is_accepted_host(parsed.netloc, bound_host, trusted_public_hosts,
                                                                             companion):
        return f"origin_mismatch origin={origin} bound={bound_host}"
    # _is_accepted_host drops the port: a page on ANOTHER loopback port is a different origin, the
    # same one CORS refuses — without this it opens /api/pty with a token it read off index.html.
    # An Origin naming the very authority the upgrade targets is this server's own page reached
    # through a port forward (``ssh -L 8000:localhost:9119``, ``docker -p 8080:9119``): same-origin
    # by definition, and a page on another port cannot make the two match.
    if (parsed.hostname in _LOOPBACK_HOST_VALUES and parsed.netloc.lower() != host_header.strip().lower()
            and not is_trusted_local_origin(origin, state)):
        return f"origin_mismatch origin={origin} bound={bound_host}"
    return None
