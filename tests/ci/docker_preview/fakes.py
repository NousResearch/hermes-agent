"""Canned answers for the preview package tests. Nothing here reaches the network: an
unexpected request fails the test."""
from __future__ import annotations

import copy
from pathlib import Path


class Canned:
    """A ``github.Fetch`` answering from ``routes`` (``(method, path) -> (status, json)`` or a
    callable ``(method, path, body) -> (status, json)``, the path with its query) and recording
    every call. A request with no route fails the test."""

    def __init__(self, routes: dict | None = None):
        self.routes = dict(routes or {})
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method, path, body):
        self.calls.append((method, path, copy.deepcopy(body)))
        answer = self.routes.get((method, path))
        if answer is None:
            raise AssertionError(f"unexpected request {method} {path}")
        if callable(answer):
            return answer(method, path, body)
        if isinstance(answer, BaseException):
            raise answer
        status, data = answer
        return status, copy.deepcopy(data)


class CannedRegistry:
    """A ``registry.Transport`` answering ``routes[(method, url)]`` with a ``registry.Response``
    (or raising an exception instance), recording ``(method, url, headers)``. A request with no
    route fails the test, so nothing reaches another host or plain http."""

    def __init__(self, routes: dict):
        self.routes = dict(routes)
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, method, url, headers, max_bytes):
        self.calls.append((method, url, dict(headers)))
        answer = self.routes.get((method, url))
        if answer is None:
            raise AssertionError(f"unexpected registry request {method} {url}")
        if isinstance(answer, BaseException):
            raise answer
        if callable(answer):
            return answer(method, url, headers, max_bytes)
        return answer


def read_outputs(path: Path) -> dict[str, str]:
    """``key=value`` lines a step appended to ``$GITHUB_OUTPUT``."""
    if not path.exists():
        return {}
    pairs = [line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {key: value for key, value in pairs}
