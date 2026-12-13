"""Edges of the A2A no-token browser and Host guards: malformed Host values fail closed, a POST
without a Content-Type is refused, and a token-authenticated listener is left unchanged."""

from __future__ import annotations

import asyncio
from email.message import Message

import pytest

from plugins.platforms.a2a import security
from tests.plugins.test_a2a_plugin import _get_json, _make_live_adapter, _post_json, _send_body

#: Every A2A env var a live adapter reads, so a test that pins the security context is not steered
#: by the developer's shell (a leaked A2A_TRUSTED_PEERS turns the shared-bearer POST into a 403).
_LEAKY_ENV = (
    "A2A_BEARER_TOKEN", "A2A_PEER_TOKENS", "A2A_TRUSTED_PEERS", "A2A_ALLOW_ALL_USERS",
    "A2A_PEER_GRANTS", "A2A_DEFAULT_GRANTS", "A2A_PUBLIC_URL", "A2A_AGENT_NAME",
    "A2A_AGENT_DESCRIPTION", "A2A_ADVERTISED_TOOLSETS", "A2A_RATE_LIMIT", "A2A_REPLY_TIMEOUT",
)


@pytest.mark.parametrize("value", ["", "[::1", "127.0.0.1:notaport", "user@127.0.0.1", "127.0.0.1, rebound.example"])
def test_no_token_host_check_fails_closed_on_malformed_values(value):
    assert security.is_loopback_host_header(value, "https://agent.example.test/") is False


def test_no_token_post_without_content_type_is_refused():
    headers = Message()
    assert security.browser_post_refusal(headers)
    headers["Content-Type"] = "application/json; charset=utf-8"
    assert security.browser_post_refusal(headers) is None


def test_token_listener_keeps_serving_any_host(monkeypatch):
    """The Host and browser guards apply only without a token; an authenticated listener is unchanged.

    Hermetic on purpose: a leaked ``A2A_TRUSTED_PEERS`` makes the shared-bearer identity
    (``ip:127.0.0.1``) untrusted and the POST a 403, and a leaked grant or peer-token table changes
    which route the token reaches. Nothing here may read the developer's shell.
    """
    for name in _LEAKY_ENV:
        monkeypatch.delenv(name, raising=False)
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


def test_grants_are_not_evaluated_without_a_token(monkeypatch):
    """ADR-002 load rule 5, through the real server: with no token the socket is the credential.

    The config below grants this very identity NOTHING — ``default_grants: []`` plus an explicit
    empty grant for ``ip:127.0.0.1`` — yet every route must stay reachable, because grants are not
    consulted at all on a localhost-only listener.
    """
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    adapter, base = _make_live_adapter(monkeypatch, extra={
        "agents": {"dev": {"profile": "default"}},
        "default_grants": [],
        "peers": {"ip:127.0.0.1": {"agents": []}},
    })

    async def run():
        assert await adapter.connect() is True
        try:
            listed = await asyncio.to_thread(_get_json, base + "/", None)
            card = await asyncio.to_thread(_get_json, base + "/dev/.well-known/agent-card.json", None)
            resp = await asyncio.to_thread(_post_json, base + "/dev/", _send_body("hello"), None)
            return listed, card, resp
        finally:
            await adapter.disconnect()

    listed, card, resp = asyncio.run(run())
    assert {agent["slug"] for agent in listed["served_agents"]} == {"default", "dev"}
    assert card["name"]  # the route's own card, not a 404 and not the root card
    assert resp["result"]["status"]["state"] == "TASK_STATE_COMPLETED"
    assert adapter._grants.describe().endswith("localhost_only=True")
