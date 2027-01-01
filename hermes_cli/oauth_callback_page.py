"""Shared branded HTML renderer for loopback and web OAuth callback pages.

Every browser-based sign-in callback (provider PKCE/DPoP, Codex/OpenRouter
loopback, MCP OAuth, and remote gateway connections) lands the user on a
short-lived tab. This module renders one self-contained, script-free page
matching the Hermes Agent / Nous Research Portal visual language (light + dark
via ``prefers-color-scheme``) and attaches strict no-referrer / no-store / CSP
headers so callback query parameters (``code`` / ``state``) never leak.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import html
from http.server import BaseHTTPRequestHandler
from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

_VALID_STATUSES = frozenset({"success", "canceled", "error"})

CALLBACK_SECURITY_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'none'; "
        "style-src 'unsafe-inline'; "
        "font-src 'self'; "
        "img-src data:; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}

_FONTS_LINK = (
    "<style>"
    "@font-face { font-family: 'Mona Sans'; font-weight: 200 900; font-display: swap; src: url('/assets/brand-mona-sans.ttf') format('truetype'); }"
    "@font-face { font-family: 'Oswald'; font-weight: 200 700; font-display: swap; src: url('/assets/brand-oswald.woff2') format('woff2'); }"
    "</style>"
)

_STYLESHEET = """\
:root {
  color-scheme: light dark;
  --bg: #fafafa;
  --card: #ffffff;
  --fg: #0b0b24;
  --muted: #565883;
  --accent: #0000f2;
  --border: rgba(11, 11, 36, 0.10);
  --hairline: rgba(11, 11, 36, 0.20);
  --pill-bg: rgba(0, 0, 242, 0.04);
  --top-line: rgba(0, 0, 242, 0.42);
  --shadow: 0 20px 56px rgba(11, 11, 36, 0.08);
  --dot-success: #0f6d4a;
  --dot-canceled: #b45309;
  --dot-error: #c81e1e;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0f0f23;
    --card: #161632;
    --fg: #ffffff;
    --muted: #9ea0c7;
    --accent: #8585ff;
    --border: rgba(133, 133, 255, 0.16);
    --hairline: rgba(133, 133, 255, 0.34);
    --pill-bg: rgba(133, 133, 255, 0.08);
    --top-line: rgba(133, 133, 255, 0.48);
    --shadow: 0 24px 64px rgba(0, 0, 0, 0.48);
    --dot-success: #00f279;
    --dot-canceled: #f59e0b;
    --dot-error: #ff5b6e;
  }
}
*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  min-height: 100%;
  background: var(--bg);
  color: var(--fg);
  font-family: "Mona Sans", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
body {
  min-height: 100vh;
  display: grid;
  place-items: center;
  padding: 24px;
}
.card {
  width: 100%;
  max-width: 440px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 28px 30px 22px;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
  text-align: center;
}
.card::before {
  content: "";
  position: absolute;
  inset: 0 0 auto 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--top-line), transparent);
}
.hero {
  display: flex;
  flex-direction: column;
  align-items: center;
  margin-bottom: 16px;
}
.hero img {
  width: 84px;
  height: 84px;
  object-fit: contain;
  display: block;
  user-select: none;
}
.hero-line {
  width: 120px;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--hairline), transparent);
}
h1 {
  margin: 0;
  font-family: "Oswald", "DIN Condensed", "Arial Narrow", ui-sans-serif, system-ui, sans-serif;
  font-weight: 400;
  font-size: clamp(28px, 4vw, 32px);
  line-height: 1.15;
  letter-spacing: -0.02em;
  color: var(--accent);
}
p.subtitle {
  margin: 10px auto 0;
  max-width: 340px;
  font-weight: 500;
  font-size: 14px;
  line-height: 1.5;
  color: var(--muted);
  text-wrap: balance;
}
.pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin-top: 16px;
  padding: 5px 12px;
  border-radius: 999px;
  background: var(--pill-bg);
  border: 1px solid var(--border);
  font-size: 12px;
  font-weight: 500;
  color: var(--fg);
}
.dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  flex: none;
}
.status-success .dot { background: var(--dot-success); }
.status-canceled .dot { background: var(--dot-canceled); }
.status-error .dot { background: var(--dot-error); }
.foot {
  margin-top: 20px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  color: var(--muted);
}
.foot .brand {
  font-family: "Oswald", "DIN Condensed", "Arial Narrow", ui-sans-serif, system-ui, sans-serif;
  font-size: 13.5px;
  letter-spacing: 0.02em;
  color: var(--fg);
}
@media (max-width: 420px) {
  .card { padding: 24px 20px 18px; }
}"""


@lru_cache(maxsize=1)
def _load_brand_data_uris() -> tuple[str | None, str | None]:
    """Return ``(light_png_data_uri, dark_png_data_uri)`` from packaged assets."""
    uris: list[str | None] = []
    for filename in ("nous-girl-black.png", "nous-girl-white.png"):
        asset_path = _ASSETS_DIR / filename
        try:
            raw = asset_path.read_bytes()
        except OSError:
            uris.append(None)
        else:
            encoded = base64.b64encode(raw).decode("ascii")
            uris.append(f"data:image/png;base64,{encoded}")
    return uris[0], uris[1]


def _render_brand_mark() -> str:
    light_uri, dark_uri = _load_brand_data_uris()
    if not light_uri and not dark_uri:
        return ""
    fallback = light_uri or dark_uri or ""
    dark_source = (
        f'<source media="(prefers-color-scheme: dark)" srcset="{dark_uri}">'
        if dark_uri
        else ""
    )
    return (
        '<div class="hero">'
        f'<picture>{dark_source}'
        f'<img src="{fallback}" alt="Nous Research" width="84" height="84" draggable="false">'
        "</picture>"
        '<span class="hero-line" aria-hidden="true"></span>'
        "</div>"
    )


def _normalize_status(status: str) -> str:
    return status if status in _VALID_STATUSES else "error"


def render_oauth_callback_page(
    *,
    heading: str,
    subtitle: str = "You can close this tab and return to Hermes Agent.",
    status: str = "success",
    pill: str | None = None,
    title: str | None = None,
    prefix: str = "",
) -> str:
    """Render the shared Nous Girl Portal Card HTML for an OAuth callback."""
    safe_status = _normalize_status(status)
    safe_heading = html.escape(heading, quote=True)
    safe_subtitle = html.escape(subtitle, quote=True)
    safe_title = html.escape(title or f"{heading.rstrip('.')} — Hermes Agent", quote=True)
    pill_html = ""
    if pill and pill.strip():
        safe_pill = html.escape(pill.strip(), quote=True)
        pill_html = (
            '<div class="pill">'
            '<span class="dot" aria-hidden="true"></span>'
            f"<span>{safe_pill}</span>"
            "</div>"
        )
    mark_html = _render_brand_mark()
    fonts = _FONTS_LINK
    if prefix:
        for name in ("brand-mona-sans.ttf", "brand-oswald.woff2"):
            fonts = fonts.replace(f"url('/assets/{name}')", f"url('{prefix}/assets/{name}')")
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        '<meta name="referrer" content="no-referrer">\n'
        f"<title>{safe_title}</title>\n"
        f"{fonts}\n"
        f"<style>{_STYLESHEET}</style>\n"
        "</head>\n"
        "<body>\n"
        f'<main class="card status-{safe_status}" role="status" aria-live="polite">\n'
        f"{mark_html}\n"
        f"<h1>{safe_heading}</h1>\n"
        f'<p class="subtitle">{safe_subtitle}</p>\n'
        f"{pill_html}\n"
        '<footer class="foot">'
        '<span class="brand">Hermes Agent</span>'
        "<span>Nous Research</span>"
        "</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def render_provider_callback_page(
    display_name: str,
    *,
    error: str | None = None,
    title_override: str | None = None,
) -> str:
    """Render a provider loopback callback page (success / canceled / error)."""
    label = (display_name or "Provider").strip() or "Provider"
    if error == "access_denied":
        return render_oauth_callback_page(
            heading="Sign-in canceled.",
            subtitle="You can close this tab and try again from Hermes Agent.",
            status="canceled",
            pill=label,
            title=title_override or f"{label} sign-in canceled — Hermes Agent",
        )
    if error:
        return render_oauth_callback_page(
            heading="Sign-in did not complete.",
            subtitle="Return to Hermes Agent for details and try again.",
            status="error",
            pill=label,
            title=title_override or f"{label} authorization failed — Hermes Agent",
        )
    return render_oauth_callback_page(
        heading="Authorization received.",
        subtitle="Return to Hermes Agent to confirm sign-in completed. You can close this tab.",
        status="success",
        pill=label,
        title=title_override or f"{label} authorization received — Hermes Agent",
    )


def send_callback_html(
    handler: BaseHTTPRequestHandler,
    body: str,
    *,
    status: int = 200,
) -> None:
    """Write a complete UTF-8 HTML callback response with standard security headers."""
    payload = body.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(payload)))
    for key, value in CALLBACK_SECURITY_HEADERS.items():
        handler.send_header(key, value)
    handler.end_headers()
    handler.wfile.write(payload)
