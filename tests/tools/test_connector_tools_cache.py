"""The hosted connector tool-listing cache (``tools.connectors.portal.tools_cache``)."""

from __future__ import annotations

import base64
import errno
import json
from pathlib import Path

import pytest

from tools.connectors.gateway.errors import GatewayUnavailable
from tools.connectors.portal import tools_cache
from tools.connectors.portal.wire import ConnectorToolsListing


def _token(subject: str) -> str:
    claims = base64.urlsafe_b64encode(json.dumps({"sub": subject}).encode()).decode().rstrip("=")
    return f"header.{claims}.signature"


class _Portal:
    def __init__(self, facet: str):
        self.facet = facet
        self.calls = 0

    def origin(self) -> str:
        return "https://portal.example"

    def authorization_token(self) -> str:
        return _token("member-1")

    def tools(self, slug, *, if_none_match=None):
        self.calls += 1
        tool = {"slug": "GMAIL_FETCH_EMAILS", "name": "Fetch", "description": "", "facet": self.facet,
                "hints": [], "categories": [], "noAuth": False, "deprecated": False}
        return ConnectorToolsListing.model_validate(
            {"connector": slug, "toolkitVersion": "1", "etag": f'"{self.facet}"', "tools": [tool]})


def test_a_failed_cache_write_returns_the_fresh_listing_and_never_serves_the_old_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_cache, "get_hermes_home", lambda: tmp_path)
    clock = iter([0.0, 10.0, 20.0])
    portal = _Portal("read")
    tools_cache.read_tools("gmail", client=portal, now=lambda: next(clock))

    def disk_full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tools_cache, "atomic_json_write", disk_full)
    portal.facet = "write"
    fresh = tools_cache.read_tools("gmail", client=portal, refresh=True, now=lambda: next(clock))
    assert (fresh.source, fresh.stale, fresh.tools[0].facet) == ("network", False, "write")

    # Within the TTL, a plain read must not fall back to the copy the failed write left behind.
    later = tools_cache.read_tools("gmail", client=portal, now=lambda: next(clock))
    assert (later.source, later.tools[0].facet, portal.calls) == ("network", "write", 3)


def test_a_listing_error_survives_a_cached_copy_that_cannot_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(tools_cache, "get_hermes_home", lambda: tmp_path)
    portal = _Portal("read")
    tools_cache.read_tools("gmail", client=portal)

    def gone(_slug, *, if_none_match=None):
        raise GatewayUnavailable("no such connector", code="connector_not_found", status=404)

    refused: list[Path] = []

    def read_only_directory(path, missing_ok=False):
        refused.append(path)
        raise PermissionError(errno.EACCES, "Permission denied", str(path))

    monkeypatch.setattr(portal, "tools", gone)
    monkeypatch.setattr(Path, "unlink", read_only_directory)
    with pytest.raises(GatewayUnavailable):
        tools_cache.read_tools("gmail", client=portal, refresh=True)
    assert len(refused) == 1
