"""``GET /metrics`` on the A2A listener needs the configured token; a listener without one stays open."""

from __future__ import annotations

import asyncio
import json
import urllib.error

import pytest

from tests.plugins.test_a2a_plugin import _get_json, _make_live_adapter


@pytest.mark.parametrize("tokens, headers, status", [
    ({"A2A_BEARER_TOKEN": "secret"}, {}, 401),
    ({"A2A_BEARER_TOKEN": "secret"}, {"Authorization": "Bearer wrong"}, 401),
    ({"A2A_BEARER_TOKEN": "secret"}, {"Authorization": "Bearer secret"}, 200),
    ({"A2A_PEER_TOKENS": "alice:tok-a"}, {}, 401),
    ({"A2A_PEER_TOKENS": "alice:tok-a"}, {"Authorization": "Bearer tok-a"}, 200),
    ({}, {}, 200),  # no token configured: the loopback-only listener stays open
])
def test_metrics_need_the_configured_token(monkeypatch, tokens, headers, status):
    for name in ("A2A_BEARER_TOKEN", "A2A_PEER_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in tokens.items():
        monkeypatch.setenv(name, value)
    adapter, base = _make_live_adapter(monkeypatch)

    def fetch():
        try:
            return 200, _get_json(base + "/metrics", headers)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    async def run():
        assert await adapter.connect() is True
        try:
            return await asyncio.to_thread(fetch)
        finally:
            await adapter.disconnect()

    got, body = asyncio.run(run())
    assert got == status
    assert ("inbound_total" in body) is (status == 200)
