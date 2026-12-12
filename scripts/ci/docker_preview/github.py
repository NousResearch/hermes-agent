"""GitHub API reads and writes for the preview workflow.

``Fetch`` is the one seam: ``(method, path, json body) -> (HTTP status, parsed JSON)``, so tests
answer from canned data and never reach the network. ``http_fetch`` is the real transport: it
never follows a redirect (``urllib``'s default handler would re-send ``Authorization`` to the
redirect target), never leaves the host of its base URL, waits at most 30 seconds and accepts
only JSON bodies.
"""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

# (method, path under the base URL, json body) -> (http status, parsed json)
Fetch = Callable[[str, str, dict | None], tuple[int, Any]]

TIMEOUT_SECONDS = 30
API_VERSION = "2022-11-28"


class FetchError(RuntimeError):
    """The request got no usable answer: redirect, timeout, connection error, a broken or truncated
    HTTP answer, or a body that is not JSON."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def no_redirect_opener() -> urllib.request.OpenerDirector:
    """An opener on which every 3xx surfaces as ``HTTPError``; the ``Location`` is never requested."""
    return urllib.request.build_opener(_NoRedirect)


def http_fetch(base: str, token: str | None = None, *, opener: urllib.request.OpenerDirector | None = None) -> Fetch:
    """``Fetch`` to ``base`` (the GitHub API). An HTTP 4xx/5xx answers its status with no body;
    callers decide what a status means. A redirect, a path that would leave ``base``'s host, a
    timeout or connection error, a broken or truncated HTTP answer and a body that is not JSON
    raise ``FetchError``."""
    origin = urlsplit(base).netloc
    transport = opener or no_redirect_opener()

    def fetch(method: str, path: str, body: dict | None) -> tuple[int, Any]:
        url = f"{base}{path}"
        if not path.startswith("/") or urlsplit(url).netloc != origin:
            raise FetchError(f"{method} {path!r}: not a path under {base}")
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "hermes-docker-preview",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, method=method, data=data, headers=headers)
        try:
            with transport.open(request, timeout=TIMEOUT_SECONDS) as response:
                status, payload = response.status, response.read()
        except urllib.error.HTTPError as error:
            if 300 <= error.code < 400:
                raise FetchError(f"{method} {path}: HTTP {error.code} redirect refused") from None
            return error.code, None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
            raise FetchError(f"{method} {path}: {type(error).__name__}") from None
        if not payload:
            return status, None
        try:
            return status, json.loads(payload)
        except ValueError:
            raise FetchError(f"{method} {path}: HTTP {status} body is not JSON") from None

    return fetch


def get(fetch: Fetch, path: str) -> Any:
    """The JSON at ``path``; anything but HTTP 200 raises, so an unreadable answer stops the job."""
    status, data = fetch("GET", path, None)
    if status != 200:
        raise RuntimeError(f"GET {path}: HTTP {status}")
    return data


_PER_PAGE = 100


def pages(fetch: Fetch, path: str, key: str | None = None) -> list:
    """Every item of a list endpoint, page by page until a short page. ``key`` names the list in
    an object answer (``{"total_count": …, "artifacts": […]}``); without it the answer is the list."""
    items: list = []
    page = 1
    while True:
        data = get(fetch, f"{path}{'&' if '?' in path else '?'}per_page={_PER_PAGE}&page={page}")
        batch = data[key] if key is not None else data
        items.extend(batch)
        if len(batch) < _PER_PAGE:
            return items
        page += 1
