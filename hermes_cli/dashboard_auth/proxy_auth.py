"""Trusted reverse-proxy identity header authentication (e.g. Tailscale Serve).

Opt-in only (``webapp.proxy_auth.enabled: true`` with a non-empty ``allowed_users``
allowlist). Fails closed unless:
  1. ``webapp.proxy_auth.enabled`` is True and ``allowed_users`` is non-empty.
  2. The raw ASGI socket peer (before ``X-Forwarded-For`` rewriting) is loopback
     or inside a bounded CIDR from ``dashboard.trusted_proxies`` (``/0`` rejected).
  3. The configured header (default ``Tailscale-User-Login``) is present exactly
     once, contains no whitespace/separators/control characters, and matches
     ``allowed_users`` (case-insensitive).
"""
from __future__ import annotations

import ipaddress
import re
import time
from typing import Any, Mapping, Optional

from fastapi import Request

from hermes_cli.dashboard_auth.base import Session
from hermes_cli.web_server_boundary import _is_loopback_peer_host

PROXY_AUTH_PROVIDER = "proxy-auth"
DEFAULT_PROXY_AUTH_HEADER = "Tailscale-User-Login"
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_FORBIDDEN_VALUE_CHARS = frozenset(",;\r\n\t ")


def _peer_is_trusted_proxy(peer_host: str, trusted_proxies: Any) -> bool:
    """True when *peer_host* is loopback or inside a bounded CIDR in *trusted_proxies*."""
    if not peer_host:
        return False
    if _is_loopback_peer_host(peer_host):
        return True
    if not isinstance(trusted_proxies, (list, tuple)):
        return False
    try:
        addr = ipaddress.ip_address(peer_host)
    except ValueError:
        return False
    for raw in trusted_proxies:
        if not isinstance(raw, str) or not raw.strip():
            continue
        entry = raw.strip()
        try:
            net = ipaddress.ip_network(entry, strict=False) if "/" in entry else ipaddress.ip_network(
                f"{ipaddress.ip_address(entry)}/{32 if ipaddress.ip_address(entry).version == 4 else 128}",
                strict=False,
            )
        except ValueError:
            continue
        if net.prefixlen > 0 and addr in net:
            return True
    return False


def _load_proxy_auth_settings(request: Request) -> tuple[Mapping[str, Any], Any]:
    """Read ``(webapp.proxy_auth, dashboard.trusted_proxies)`` from ``app.state`` or config."""
    state = getattr(request.app, "state", None)
    cfg = getattr(state, "proxy_auth_config", None)
    trusted = getattr(state, "trusted_proxies", None)
    if isinstance(cfg, Mapping):
        return cfg, trusted if trusted is not None else []
    try:
        from hermes_cli.config import load_config
        full = load_config() or {}
    except Exception:
        return {}, []
    webapp_cfg = full.get("webapp") if isinstance(full.get("webapp"), Mapping) else {}
    dash_cfg = full.get("dashboard") if isinstance(full.get("dashboard"), Mapping) else {}
    proxy_cfg = webapp_cfg.get("proxy_auth") if isinstance(webapp_cfg.get("proxy_auth"), Mapping) else {}
    return proxy_cfg, dash_cfg.get("trusted_proxies", [])


def proxy_auth_session(request: Request) -> Optional[Session]:
    """Return a verified :class:`Session` from a trusted proxy identity header, or ``None``."""
    proxy_cfg, trusted_proxies = _load_proxy_auth_settings(request)
    if not proxy_cfg.get("enabled"):
        return None
    raw_allowed = proxy_cfg.get("allowed_users")
    if not isinstance(raw_allowed, (list, tuple)):
        return None
    allowed = {u.strip().lower() for u in raw_allowed if isinstance(u, str) and u.strip()}
    if not allowed:
        return None

    header_name = str(proxy_cfg.get("header") or DEFAULT_PROXY_AUTH_HEADER).strip()
    if not _HEADER_NAME_RE.fullmatch(header_name):
        return None

    # Use raw ASGI peer address (never X-Forwarded-For) to verify the proxy boundary.
    client = request.scope.get("client")
    peer_host = client[0] if isinstance(client, (list, tuple)) and client else ""
    if not _peer_is_trusted_proxy(peer_host, trusted_proxies):
        return None

    target = header_name.lower().encode("latin-1")
    raw_headers = request.scope.get("headers") or ()
    values: list[str] = []
    for k, v in raw_headers:
        if k.lower() == target:
            try:
                values.append(v.decode("latin-1"))
            except UnicodeDecodeError:
                return None
    if len(values) != 1:
        return None
    raw_value = values[0]
    if any(ch in _FORBIDDEN_VALUE_CHARS or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_value.strip(" ")):
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_value):
        return None
    raw_user = raw_value.strip(" ")
    if not raw_user:
        return None

    normalized = raw_user.lower()
    if normalized not in allowed:
        return None

    return Session(
        user_id=normalized,
        email=normalized if "@" in normalized else "",
        display_name=raw_user,
        org_id="",
        provider=PROXY_AUTH_PROVIDER,
        expires_at=int(time.time()) + 300,
        access_token="",
        refresh_token="",
        issuer="trusted-proxy",
    )
