"""Static asset lookups the SPA catch-all must not answer with ``index.html``.

The dashboard loads its bundled fonts (the terminal face) from ``/fonts/`` and
``/fonts-terminal/``. Those files ship in the dashboard's ``web/public`` tree, which the dashboard
build copies into its own dist, but the Webapp serves ``apps/desktop/dist-webapp`` and has no
``fonts/`` dir. A font missing
from the served dist is read from the packaged dashboard dist (``HERMES_WEB_DIST`` / ``web_dist``,
which is all a Nix or wheel install ships, since those exclude ``web/``), then from a source
checkout's ``web/public``.

The builders also write a Brotli and a gzip copy beside each compressible file (``precompress`` in
``scripts/build/frontend-common.mjs``). :func:`precompressed_response` serves the one the browser accepts,
so a bundle travels compressed without being compressed again for every request.
"""
from __future__ import annotations

from collections.abc import Mapping
from mimetypes import guess_type
import os
from pathlib import Path
import re
import stat

from starlette.datastructures import Headers
from starlette.responses import FileResponse
from starlette.staticfiles import NotModifiedResponse, StaticFiles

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
# Content coding -> the suffix its copy carries, best first. Browsers offer ``br`` only over HTTPS or on
# loopback, so a phone on plain http across the LAN takes the gzip copy.
_PRECOMPRESSED: tuple[tuple[str, str], ...] = (("br", ".br"), ("gzip", ".gz"))
_CODING_RE = re.compile(r"([\w-]+)(?:\s*;\s*q=(0(?:\.\d{0,3})?|1(?:\.0{0,3})?))?", re.IGNORECASE)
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


def offers_coding(accept_encoding: str, coding: str) -> bool:
    """True iff Accept-Encoding names *coding* (or its ``x-`` alias) with q > 0 (RFC 9110 §12.5.3)."""
    for item in accept_encoding.split(","):
        match = _CODING_RE.fullmatch(item.strip())
        if match and match.group(1).lower().removeprefix("x-") == coding and float(match.group(2) or 1) > 0:
            return True
    return False


def precompressed_response(
    path: str | os.PathLike[str], request_headers: Headers, headers: Mapping[str, str] | None = None
) -> FileResponse | None:
    """The copy of *path* in the best coding the client accepts, or None to serve *path* itself: no copy
    (a bundle built before copies existed), none accepted, or a byte range, which addresses the plain file."""
    if "range" in request_headers:
        return None
    accepted = request_headers.get("accept-encoding", "")
    for coding, suffix in _PRECOMPRESSED:
        if not offers_coding(accepted, coding):
            continue
        copy = f"{os.fspath(path)}{suffix}"
        try:
            stat_result = os.stat(copy)
        except OSError:
            continue
        if stat.S_ISREG(stat_result.st_mode):
            return FileResponse(
                copy, stat_result=stat_result, media_type=guess_type(path)[0] or "application/octet-stream",
                headers={**(headers or {}), "Content-Encoding": coding, "Vary": "Accept-Encoding"})
    return None


class BundleAssetFiles(StaticFiles):
    """StaticFiles for hashed bundle assets: the precompressed copy when the browser accepts one, and
    *cache_control* on every hit so reloads skip revalidation."""

    def __init__(self, *, cache_control: str, **kwargs):
        super().__init__(**kwargs)
        self._cache_control = cache_control

    def file_response(self, full_path, stat_result, scope, status_code=200):
        request_headers = Headers(scope=scope)
        response = precompressed_response(full_path, request_headers)
        if response is None:
            response = super().file_response(full_path, stat_result, scope, status_code)
        elif self.is_not_modified(response.headers, request_headers):
            response = NotModifiedResponse(response.headers)
        # The plain file varies too: a shared cache must not hand it to a client that takes the copy.
        response.headers["Vary"] = "Accept-Encoding"
        if response.status_code == 200:
            response.headers["Cache-Control"] = self._cache_control
        return response
