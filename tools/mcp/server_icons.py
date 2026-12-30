"""Sanitized extraction of MCP ``serverInfo.icons`` from an ``initialize`` or ``discover`` result.

Trust boundary: an MCP server can advertise arbitrary strings in ``serverInfo.icons``.
Clients must never make renderer network requests to attacker-chosen URLs (even a
same-origin HTTPS URL can 302-redirect an ``<img>`` to third-party trackers or
private-network addresses) and must not rely on regex screening of SVG XML.

We admit only small inline raster ``data:image/...;base64,...`` URIs (<= 64 KiB)
whose decoded bytes match the declared image format's magic header.
"""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

MAX_DATA_URI_CHARS = 65536

_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif|x-icon|vnd\.microsoft\.icon);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)


def _matches_raster_magic(subtype: str, data: bytes) -> bool:
    if subtype == "png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if subtype in ("jpeg", "jpg"):
        return data.startswith(b"\xff\xd8\xff")
    if subtype == "gif":
        return data.startswith((b"GIF87a", b"GIF89a"))
    if subtype == "webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if subtype in ("x-icon", "vnd.microsoft.icon"):
        return len(data) >= 4 and data[:4] in (b"\x00\x00\x01\x00", b"\x00\x00\x02\x00")
    return False


def _attr_or_key(obj: Any, *names: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        try:
            val = getattr(obj, name, None)
        except Exception:  # health: allow BLE001 -- defensive read of untrusted SDK metadata
            continue
        if val is not None:
            return val
    return None


def sanitize_advertised_icon_src(src: Any) -> str | None:
    """Return a validated inline raster ``data:image/...;base64,...`` URI, else ``None``.

    Remote URLs (including same-origin ``https://``) and ``image/svg+xml`` are rejected so
    renderer ``<img>`` tags cannot follow redirects off-origin or parse untrusted SVG XML.
    """
    if not isinstance(src, str):
        return None
    candidate = src.strip()
    if not candidate or len(candidate) > MAX_DATA_URI_CHARS:
        return None
    match = _DATA_IMAGE_RE.match(candidate)
    if not match:
        return None
    subtype = match.group(1).lower()
    payload = "".join(match.group(2).split())
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (ValueError, binascii.Error):
        return None
    if not decoded or not _matches_raster_magic(subtype, decoded):
        return None
    return f"data:image/{subtype};base64,{payload}"


def extract_server_icons(
    initialize_result: Any,
) -> tuple[str | None, str | None]:
    """Return ``(icon_url, icon_url_dark)`` from an MCP ``InitializeResult`` or ``DiscoverResult``.

    An ``initialize`` result carries ``serverInfo`` directly; a ``DiscoverResult`` carries it
    under the namespaced ``io.modelcontextprotocol/serverInfo`` key of its ``_meta``. Prefers
    ``theme == "light"`` (or unthemed) for ``icon_url`` and ``theme == "dark"`` for
    ``icon_url_dark``. Returns ``(None, None)`` when no safe icon is advertised. Never raises
    on malformed metadata.
    """
    server_info = _attr_or_key(initialize_result, "serverInfo", "server_info")
    if server_info is None:
        meta = _attr_or_key(initialize_result, "meta", "_meta")
        if isinstance(meta, dict):
            server_info = meta.get("io.modelcontextprotocol/serverInfo")
    raw_icons = _attr_or_key(server_info, "icons")
    if not isinstance(raw_icons, (list, tuple)):
        return (None, None)

    light: str | None = None
    unthemed: str | None = None
    dark: str | None = None

    for item in raw_icons:
        safe_src = sanitize_advertised_icon_src(_attr_or_key(item, "src"))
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
