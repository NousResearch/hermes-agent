"""Operator branding for the dashboard's server-rendered pages (#137507).

``branding.product_name`` replaces the default product name on the sign-in pages and in the dashboard's
browser title, and the Nous Research mark on the sign-in page. ``branding.dashboard.stylesheet`` is a
same-origin path (for example ``/assets/acme.css`` in the served web build) linked after each page's own
styles, behind the same reverse-proxy prefix as the page. Both are empty by default, and then every page is
byte-for-byte what it was.
"""
from __future__ import annotations

import html
import logging

DEFAULT_PRODUCT_NAME = "Hermes Agent"
_SIGN_IN_MARK = '<div class="brand">Nous<span class="dot"></span>Research</div>'

logger = logging.getLogger(__name__)


def _settings() -> dict:
    try:
        from hermes_cli.config import load_config
        branding = (load_config() or {}).get("branding")
    except Exception:  # an unreadable config falls back to the defaults, never breaks a sign-in page
        logger.debug("dashboard-auth.branding: load_config() raised; keeping the default branding", exc_info=True)
        return {}
    return branding if isinstance(branding, dict) else {}


def product_name() -> str:
    """The configured product name, or the default when unset or blank."""
    name = _settings().get("product_name")
    return name.strip() if isinstance(name, str) and name.strip() else DEFAULT_PRODUCT_NAME


def dashboard_stylesheet() -> str:
    """The configured dashboard stylesheet: a same-origin absolute path, or "" (unset, or not a path)."""
    dashboard = _settings().get("dashboard")
    sheet = dashboard.get("stylesheet") if isinstance(dashboard, dict) else None
    sheet = sheet.strip() if isinstance(sheet, str) else ""
    return sheet if _is_same_origin_path(sheet) else ""


def _is_same_origin_path(path: str) -> bool:
    r"""Whether ``path`` stays on the page's own origin, as a browser resolves it.

    A ``/`` right behind the first one makes it protocol-relative (``//host/x.css``), and so does a
    backslash or a tab, CR or LF there: http(s) URLs read ``\`` as ``/`` and drop ASCII tab and
    newline characters anywhere, which turns ``/\host/x.css`` into ``https://host/x.css``.
    """
    return (len(path) > 1 and path[0] == "/" and path[1] != "/"
            and not any(c == "\\" or ord(c) < 0x20 for c in path))


def brand_page(page: str, prefix: str = "") -> str:
    """``page`` with the operator's product name and stylesheet. A no-op when neither is configured.

    The product name replaces the default name wherever the page shows it (titles and copy) and the sign-in
    mark; it is HTML-escaped. The stylesheet link goes last in ``<head>``, so it can restyle the page."""
    name, sheet = product_name(), dashboard_stylesheet()
    if name != DEFAULT_PRODUCT_NAME:
        shown = html.escape(name)
        page = page.replace(DEFAULT_PRODUCT_NAME, shown).replace(_SIGN_IN_MARK, f'<div class="brand">{shown}</div>')
    if sheet:
        href = html.escape(f"{prefix}{sheet}", quote=True)
        page = page.replace("</head>", f'<link rel="stylesheet" href="{href}">\n</head>', 1)
    return page
