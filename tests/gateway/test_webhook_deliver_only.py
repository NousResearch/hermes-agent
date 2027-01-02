"""Tests for the webhook adapter's ``deliver_only`` route mode.

``deliver_only`` lets external services (Supabase webhooks, monitoring
alerts, background jobs, other agents) push plain-text notifications to
a user's chat via the webhook adapter WITHOUT invoking the agent.  The
rendered prompt template becomes the literal message body.

Covers:
- Agent is NOT invoked (``handle_message`` never called)
- Rendered content is delivered to the target platform adapter
- HTTP returns 200 OK on success, 502 on delivery failure
- HMAC auth, rate limiting, and idempotency still apply
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH
from gateway.platforms.webhook_groups import MessageGroups


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_adapter(routes, **extra_kw) -> WebhookAdapter:
    extra = {"host": "127.0.0.1", "port": 0, "routes": routes}
    extra.update(extra_kw)
    config = PlatformConfig(enabled=True, extra=extra)
    return WebhookAdapter(config)


def _create_app(adapter: WebhookAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/health", adapter._handle_health)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


def _wire_mock_target(adapter: WebhookAdapter, platform_name: str = "telegram"):
    """Attach a gateway_runner with a mocked target adapter."""
    mock_target = AsyncMock()
    mock_target.send = AsyncMock(return_value=SendResult(success=True))

    mock_runner = MagicMock()
    mock_runner.adapters = {Platform(platform_name): mock_target}
    mock_runner._authorization_adapter = lambda platform, profile=None: mock_runner.adapters.get(platform)
    mock_runner.config.get_home_channel.return_value = None

    adapter.gateway_runner = mock_runner
    return mock_target


# ===================================================================
# Core behaviour: agent bypass
# ===================================================================

class TestDeliverOnlyBypassesAgent:
    """The whole point of the feature — handle_message must not be called."""

    @pytest.mark.asyncio
    async def test_post_delivers_directly_without_agent(self):
        routes = {
            "match-alert": {
                "secret": _INSECURE_NO_AUTH,
                "deliver": "telegram",
                "deliver_only": True,
                "deliver_extra": {"chat_id": "12345"},
                "prompt": "{payload.user} matched with {payload.other}!",
            }
        }
        adapter = _make_adapter(routes)
        mock_target = _wire_mock_target(adapter)

        # Guard: handle_message must NOT be called in deliver_only mode
        handle_message_calls: list[MessageEvent] = []

        async def _capture(event):
            handle_message_calls.append(event)

        adapter.handle_message = _capture

        app = _create_app(adapter)
        body = json.dumps(
            {"payload": {"user": "alice", "other": "bob"}}
        ).encode()

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/match-alert",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "X-GitHub-Delivery": "delivery-1",
                },
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["status"] == "delivered"
            assert data["route"] == "match-alert"
            assert data["target"] == "telegram"

        # Let any background tasks settle before asserting no agent call
        await asyncio.sleep(0.05)

        # Agent was NOT invoked
        assert handle_message_calls == []

        # Target adapter.send() WAS called with the rendered template
        mock_target.send.assert_awaited_once()
        call_args = mock_target.send.await_args
        chat_id_arg, content_arg = call_args.args[0], call_args.args[1]
        assert chat_id_arg == "12345"
        assert content_arg == "alice matched with bob!"


# ===================================================================
# HTTP status codes
# ===================================================================

class TestDeliverOnlyStatusCodes:

    @pytest.mark.asyncio
    async def test_delivery_failure_returns_502(self):
        """If the target adapter returns SendResult(success=False), 502."""
        routes = {
            "r": {
                "secret": _INSECURE_NO_AUTH,
                "deliver": "telegram",
                "deliver_only": True,
                "deliver_extra": {"chat_id": "c-1"},
                "prompt": "hi",
            }
        }
        adapter = _make_adapter(routes)
        mock_target = _wire_mock_target(adapter)
        mock_target.send = AsyncMock(
            return_value=SendResult(success=False, error="rate limited by tg")
        )

        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/r",
                json={},
                headers={"X-GitHub-Delivery": "d-fail-1"},
            )
            assert resp.status == 502
            data = await resp.json()
            # Generic error — no adapter-level detail leaks
            assert "rate limited" not in json.dumps(data)


# ===================================================================
# group: related deliveries share one chat message
# ===================================================================

@pytest.mark.asyncio
async def test_grouped_delivery_restarts_the_group_when_its_root_cannot_be_edited():
    """A root the platform no longer edits (deleted, too old) starts a new group instead of failing
    the delivery; an event whose key does not resolve posts ungrouped, never into a shared group."""
    routes = {"incidents": {"secret": _INSECURE_NO_AUTH, "deliver": "telegram", "deliver_only": True,
                            "deliver_extra": {"chat_id": "7"}, "prompt": "{incident.status}",
                            "group": {"key": "incident.id", "action": "update_message"}}}
    adapter = _make_adapter(routes)
    target = _wire_mock_target(adapter)
    ids = iter(range(100, 200))
    target.send = AsyncMock(side_effect=lambda *a, **k: SendResult(success=True, message_id=str(next(ids))))
    target.edit_message = AsyncMock(side_effect=[SendResult(success=False, error="message can't be edited"),
                                                 SendResult(success=True, message_id="101")])
    async with TestClient(TestServer(_create_app(adapter))) as cli:
        for n, incident in enumerate(({"id": 1, "status": "triggered"}, {"id": 1, "status": "acked"},
                                      {"id": 1, "status": "resolved"}, {"status": "no id"},
                                      {"id": None, "status": "null id"}, {"id": "", "status": "empty id"},
                                      {"id": None, "status": "null id again"})):
            resp = await cli.post("/webhooks/incidents", json={"incident": incident},
                                  headers={"X-GitHub-Delivery": f"d{n}"})
            assert resp.status == 200
    assert [c.args[1] for c in target.send.await_args_list] == [
        "triggered", "acked", "no id", "null id", "empty id", "null id again"]
    assert [c.args[1:3] for c in target.edit_message.await_args_list] == [("100", "acked"), ("101", "resolved")]


@pytest.mark.asyncio
async def test_incidents_firing_together_each_keep_their_own_message(tmp_path, monkeypatch):
    """Every incident's update edits its own first message, in the Discord thread that message was posted to."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    names = [f"i{n}" for n in range(8)]
    groups, posted, edits, all_posted = MessageGroups(), [], [], asyncio.Event()

    async def send(chat_id, content, reply_to=None, metadata=None):
        posted.append(content)
        if len(posted) == len(names):
            all_posted.set()
        await asyncio.wait_for(all_posted.wait(), timeout=10)
        return SendResult(success=True, message_id=f"root-{content.split()[0]}")

    async def edit_message(chat_id, message_id, content, *, finalize=False):
        edits.append((chat_id, message_id, content))
        return SendResult(success=True, message_id=message_id)

    target = SimpleNamespace(platform=Platform.DISCORD, send=send, edit_message=edit_message)
    for status in ("triggered", "resolved"):
        await asyncio.gather(*(groups.deliver(
            target, "parent", f"{name} {status}", group_key=name, action="update_message",
            metadata={"thread_id": "thread"}) for name in names))
    assert sorted(posted) == [f"{name} triggered" for name in names]
    assert sorted(edits) == [("thread", f"root-{name}", f"{name} resolved") for name in names]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["update_message", "reply_in_thread"])
async def test_updates_stay_in_the_forum_post_the_first_message_opened(tmp_path, monkeypatch, action):
    """A Discord forum opens a post per message: updates go into it, also after a gateway restart."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    target = SimpleNamespace(
        platform=Platform.DISCORD, edit_message=AsyncMock(return_value=SendResult(success=True, message_id="m1")),
        send=AsyncMock(return_value=SendResult(success=True, message_id="m1", raw_response={"thread_id": "post"})))
    for status in ("triggered", "resolved"):
        await MessageGroups().deliver(target, "forum", status, group_key="i", action=action)
    if action == "update_message":
        target.send.assert_awaited_once()
        assert target.edit_message.await_args.args == ("post", "m1", "resolved")
    else:
        assert target.send.await_args.kwargs == {"reply_to": "m1", "metadata": {"thread_id": "post"}}
