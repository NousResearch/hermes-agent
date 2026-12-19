"""Static asset lookups the SPA catch-all must not answer with ``index.html``.

The dashboard loads its bundled fonts (the terminal face) from ``/fonts/`` and
``/fonts-terminal/``. Those files ship in the dashboard's ``web/public`` tree, which the dashboard
build copies into its own dist, but the Webapp serves ``apps/desktop/dist-webapp`` and has no
``fonts/`` dir. A font missing
from the served dist is read from the packaged dashboard dist (``HERMES_WEB_DIST`` / ``web_dist``,
which is all a Nix or wheel install ships, since those exclude ``web/``), then from a source
checkout's ``web/public``.
"""
from __future__ import annotations

from pathlib import Path
from hermes_cli._startup_fast import project_root_str

# Requests under these prefixes are files, never client-side routes, so a miss is a 404 rather
# than the SPA shell (a font answered with HTML renders in a fallback face, silently).
STATIC_ASSET_PREFIXES: tuple[str, ...] = ("assets/", "ds-assets/", "fonts/", "fonts-terminal/", "icons/")
# Root files that answer without sign-in (the page icons and the Webapp's notification worker), so
# a missing (or out-of-dist) one must be a 404, not the SPA shell served anonymously.
STATIC_ASSET_FILES: frozenset[str] = frozenset({"apple-touch-icon.png", "favicon.ico", "notification-worker.js", "manifest.json"})
# Root files that must never sit behind a proxy/HTTP cache across updates (e.g. the notification
# service worker, which the browser refetches on update checks without cookies).
NO_STORE_STATIC_FILES: frozenset[str] = frozenset({"notification-worker.js"})
_PUBLIC_FONT_DIRS: tuple[str, ...] = ("fonts", "fonts-terminal")
_WEB_PUBLIC = Path(project_root_str()) / "web" / "public"


def is_static_asset_path(full_path: str) -> bool:
    return full_path in STATIC_ASSET_FILES or full_path.startswith(STATIC_ASSET_PREFIXES)


def public_font_file(dist: Path, dashboard_dist: Path, full_path: str) -> Path | None:
    """The served dist's copy of ``fonts/<name>`` (or ``fonts-terminal/<name>``), else the packaged
    dashboard dist's, else the ``web/public`` copy the dashboard build takes it from; ``None`` when
    none has it."""
    folder, _, name = full_path.partition("/")
    if folder not in _PUBLIC_FONT_DIRS or not name:
        return None
    for root in (dist / folder, dashboard_dist / folder, _WEB_PUBLIC / folder):
        candidate = root / name
        if candidate.is_file() and candidate.resolve().is_relative_to(root.resolve()):
            return candidate
    return None
