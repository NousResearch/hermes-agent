"""Sanitized extraction of MCP ``serverInfo.icons`` from an ``initialize`` result.

Trust boundary: an MCP server can advertise arbitrary strings in ``serverInfo.icons``.
Clients must never fetch attacker-chosen third-party or private-network URLs or execute
scripted SVGs. We admit only:
  1. Small inline ``data:image/...;base64,...`` URIs (<= 64 KiB, SVG checked for scripts/handlers).
  2. ``https://`` URLs whose exact origin (scheme, host, port) matches the configured server URL.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any
from urllib.parse import urljoin, urlparse

MAX_DATA_URI_CHARS = 65536

_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif|svg\+xml|x-icon|vnd\.microsoft\.icon);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_UNSAFE_SVG_RE = re.compile(
    r"<\s*script\b|<\s*foreignobject\b|\bon[a-z]+\s*=|javascript\s*:",
    re.IGNORECASE,
)


def _attr_or_key(obj: Any, *names: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _origin_key(raw_url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlparse(raw_url)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme != "https" or not host or parsed.username or parsed.password:
        return None
    try:
        port = parsed.port or 443
    except ValueError:
        return None
    return (scheme, host, port)


def sanitize_advertised_icon_src(src: Any, server_url: str | None = None) -> str | None:
    """Return a safe icon ``src`` (inline data URI or same-origin HTTPS URL), else ``None``."""
    if not isinstance(src, str):
        return None
    candidate = src.strip()
    if not candidate:
        return None

    if candidate.lower().startswith("data:"):
        if len(candidate) > MAX_DATA_URI_CHARS:
            return None
        match = _DATA_IMAGE_RE.match(candidate)
        if not match:
            return None
        subtype = match.group(1).lower()
        payload = match.group(2)
        try:
            decoded = base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error):
            return None
        if not decoded:
            return None
        if subtype == "svg+xml":
            text = decoded.decode("utf-8", errors="ignore")
            if _UNSAFE_SVG_RE.search(text):
                return None
        return candidate

    if not server_url or not isinstance(server_url, str):
        return None
    server_origin = _origin_key(server_url.strip())
    if server_origin is None:
        return None
    resolved = urljoin(server_url.strip(), candidate)
    resolved_origin = _origin_key(resolved)
    if resolved_origin is None or resolved_origin != server_origin:
        return None
    return resolved


def extract_server_icons(
    initialize_result: Any,
    server_url: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(icon_url, icon_url_dark)`` from an MCP ``InitializeResult``.

    Prefers ``theme == "light"`` (or unthemed) for ``icon_url`` and ``theme == "dark"``
    for ``icon_url_dark``. Returns ``(None, None)`` when no safe icon is advertised.
    """
    server_info = _attr_or_key(initialize_result, "serverInfo", "server_info")
    raw_icons = _attr_or_key(server_info, "icons")
    if not isinstance(raw_icons, (list, tuple)):
        return (None, None)

    light: str | None = None
    unthemed: str | None = None
    dark: str | None = None

    for item in raw_icons:
        safe_src = sanitize_advertised_icon_src(_attr_or_key(item, "src"), server_url)
        if safe_src is None:
            continue
        raw_theme = _attr_or_key(item, "theme")
        theme = raw_theme.strip().lower() if isinstance(raw_theme, str) else ""
        if theme == "light" and light is None:
            light = safe_src
        elif theme == "dark" and dark is None:
            dark = safe_src
        elif not theme and unthemed is None:
            unthemed = safe_src

    icon_url = light or unthemed or dark
    icon_url_dark = dark if dark and dark != icon_url else None
    return (icon_url, icon_url_dark)
