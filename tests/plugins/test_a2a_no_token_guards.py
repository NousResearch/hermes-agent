"""Edges of the A2A no-token guards: a caller running as another OS user is refused (Linux), malformed
Host values fail closed, a POST without a Content-Type is refused, and a token-authenticated listener
is left unchanged."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
from email.message import Message

import pytest

from plugins.platforms.a2a import security
from tests.plugins.test_a2a_plugin import _get_json, _make_live_adapter, _post_json, _send_body


# Connection owners the stubbed lookup reports, by name: resolved in the test so collection never
# calls os.getuid() on a host without it.
_OWNERS = {"own-user": lambda: os.getuid(), "root": lambda: 0,  # windows-footgun: ok — linux-only tests
           "other-user": lambda: os.getuid() + 1, "owner-unknown": lambda: None}  # windows-footgun: ok — linux-only tests


def _post_as_uid(monkeypatch, owner, headers=None):
    """POST a task to a live listener whose connection-owner lookup answers *owner*; returns
    ``(http_status, response, dispatched_events, lookups)``."""
    uid = _OWNERS[owner]()
    lookups = []

    def fake_lookup(client, server):
        lookups.append((client, server))
        return uid

    monkeypatch.setattr(security, "loopback_peer_uid", fake_lookup, raising=False)
    seen = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: seen.append(event) or "ok")

    def post():
        try:
            return 200, _post_json(base + "/", _send_body("hello"), headers)
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode())

    async def run():
        assert await adapter.connect() is True
        try:
            return await asyncio.to_thread(post)
        finally:
            await adapter.disconnect()

    status, resp = asyncio.run(run())
    return status, resp, seen, lookups


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("owner", ["other-user", "owner-unknown"])
def test_no_token_listener_refuses_a_caller_it_cannot_tie_to_its_own_user(monkeypatch, owner):
    for name in ("A2A_BEARER_TOKEN", "A2A_PEER_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    status, resp, seen, lookups = _post_as_uid(monkeypatch, owner)
    assert status == 403
    assert "A2A_BEARER_TOKEN" in resp["error"]["message"]
    assert seen == []
    assert lookups and lookups[0][0][0] == "127.0.0.1"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("owner", ["own-user", "root"])
def test_no_token_listener_serves_its_own_user_and_root(monkeypatch, owner):
    for name in ("A2A_BEARER_TOKEN", "A2A_PEER_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    status, resp, seen, _ = _post_as_uid(monkeypatch, owner)
    assert status == 200
    assert resp["result"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert len(seen) == 1


@pytest.mark.platforms("linux")
def test_token_listener_serves_a_caller_running_as_another_user(monkeypatch):
    monkeypatch.setenv("A2A_BEARER_TOKEN", "topsecret")
    monkeypatch.setenv("A2A_HOST", "127.0.0.1")
    status, resp, seen, _ = _post_as_uid(monkeypatch, "other-user", {"Authorization": "Bearer topsecret"})
    assert status == 200
    assert resp["result"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert len(seen) == 1


@pytest.mark.parametrize("value", ["", "[::1", "127.0.0.1:notaport", "user@127.0.0.1", "127.0.0.1, rebound.example"])
def test_no_token_host_check_fails_closed_on_malformed_values(value):
    assert security.is_loopback_host_header(value, "https://agent.example.test/") is False


def test_no_token_post_without_content_type_is_refused():
    headers = Message()
    assert security.browser_post_refusal(headers)
    headers["Content-Type"] = "application/json; charset=utf-8"
    assert security.browser_post_refusal(headers) is None


def test_token_listener_keeps_serving_any_host(monkeypatch):
    """The Host and browser guards apply only without a token; an authenticated listener is unchanged."""
    monkeypatch.setenv("A2A_BEARER_TOKEN", "topsecret")
    monkeypatch.setenv("A2A_HOST", "127.0.0.1")
    adapter, base = _make_live_adapter(monkeypatch)

    async def run():
        assert await adapter.connect() is True
        try:
            health = await asyncio.to_thread(_get_json, base + "/health", {"Host": "rebound.example"})
            resp = await asyncio.to_thread(
                _post_json, base + "/", _send_body("hello"),
                {"Host": "rebound.example", "Authorization": "Bearer topsecret"})
            return health, resp
        finally:
            await adapter.disconnect()

    health, resp = asyncio.run(run())
    assert health["status"] == "ok"
    assert resp["result"]["status"]["state"] == "TASK_STATE_COMPLETED"
