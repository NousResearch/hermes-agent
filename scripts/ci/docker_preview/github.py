"""GitHub API and Docker Hub reads for the trusted preview publish.

``Fetch`` is the one seam: ``(method, path, json body) -> (HTTP status, parsed JSON)``, so tests
answer from canned data and never reach the network.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

# (method, path under the base URL, json body) -> (http status, parsed json)
Fetch = Callable[[str, str, dict | None], tuple[int, Any]]

TIMEOUT_SECONDS = 30


class FetchError(RuntimeError):
    """The request got no usable answer: redirect, timeout, connection error or a body that is not JSON."""


def no_redirect_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener()


def http_fetch(base: str, token: str | None = None, *, opener: urllib.request.OpenerDirector | None = None) -> Fetch:
    """``Fetch`` over HTTPS to ``base`` (the GitHub API, or Docker Hub without a token). An HTTP
    error answers its status with no body; callers decide what a status means."""
    def fetch(method: str, path: str, body: dict | None) -> tuple[int, Any]:
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "hermes-docker-preview"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(f"{base}{path}", method=method, data=data, headers=headers)
        try:
            with (opener or no_redirect_opener()).open(request, timeout=TIMEOUT_SECONDS) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, None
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
