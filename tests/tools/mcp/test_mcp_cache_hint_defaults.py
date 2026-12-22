"""Unit tests for tools.mcp.cache_hints."""

from __future__ import annotations

import asyncio
import logging

from tools.mcp import cache_hints


class _FakeDispatcher:
    def __init__(self, payload):
        self._payload = payload

    async def send_raw_request(self, method: str, *args, **kwargs):
        return dict(self._payload) if isinstance(self._payload, dict) else self._payload


class _FakeSession:
    def __init__(self, payload, protocol_version: str | None = "2026-07-28"):
        self.protocol_version = protocol_version
        self._dispatcher = _FakeDispatcher(payload)


def test_modern_session_defaults_missing_hints(caplog):
    cache_hints._WARNED.clear()
    session = _FakeSession({"tools": []}, protocol_version="2026-07-28")
    cache_hints.install_cache_hint_defaults(session, "srv-modern")

    with caplog.at_level(logging.WARNING, logger="tools.mcp.cache_hints"):
        res = asyncio.run(session._dispatcher.send_raw_request("tools/list"))

    assert res == {"tools": [], "ttlMs": 0, "cacheScope": "private"}
    assert any("ttlMs, cacheScope" in r.message for r in caplog.records)


def test_pre_2026_session_skipped_without_warning(caplog):
    cache_hints._WARNED.clear()
    session = _FakeSession({"tools": []}, protocol_version="2025-11-25")
    cache_hints.install_cache_hint_defaults(session, "srv-legacy")

    with caplog.at_level(logging.WARNING, logger="tools.mcp.cache_hints"):
        res = asyncio.run(session._dispatcher.send_raw_request("tools/list"))

    assert res == {"tools": []}
    assert not caplog.records


def test_existing_hints_are_preserved():
    cache_hints._WARNED.clear()
    session = _FakeSession(
        {"tools": [], "ttlMs": 5000, "cacheScope": "public"},
        protocol_version="2026-07-28",
    )
    cache_hints.install_cache_hint_defaults(session, "srv-explicit")

    res = asyncio.run(session._dispatcher.send_raw_request("tools/list"))
    assert res == {"tools": [], "ttlMs": 5000, "cacheScope": "public"}


def test_install_is_idempotent():
    session = _FakeSession({"tools": []}, protocol_version="2026-07-28")
    cache_hints.install_cache_hint_defaults(session, "srv-idem")
    first = session._dispatcher.send_raw_request
    cache_hints.install_cache_hint_defaults(session, "srv-idem")
    assert session._dispatcher.send_raw_request is first
