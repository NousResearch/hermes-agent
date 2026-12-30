"""Integration tests for the generic webhook platform adapter.

These tests exercise end-to-end flows through the webhook adapter:
1. GitHub PR webhook → agent MessageEvent created
2. Cross-platform delivery routes to a mock Telegram adapter
"""

import asyncio
import hashlib
import hmac
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import (
    GatewayConfig,
    Platform,
    PlatformConfig,
)
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.platforms.webhook import WebhookAdapter, _INSECURE_NO_AUTH


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_adapter(routes, **extra_kw) -> WebhookAdapter:
    """Create a WebhookAdapter with the given routes."""
    extra = {"host": "0.0.0.0", "port": 0, "routes": routes}
    extra.update(extra_kw)
    config = PlatformConfig(enabled=True, extra=extra)
    return WebhookAdapter(config)


def _create_app(adapter: WebhookAdapter) -> web.Application:
    """Build the aiohttp Application from the adapter."""
    app = web.Application()
    from tests.gateway.fixtures.webhook_route_authority import mount_authority
    mount_authority(app, adapter)
    app.router.add_get("/health", adapter._handle_health)
    app.router.add_post("/webhooks/{route_name}", adapter._handle_webhook)
    return app


def _github_signature(body: bytes, secret: str) -> str:
    """Compute X-Hub-Signature-256 for *body* using *secret*."""
    return "sha256=" + hmac.new(
        secret.encode(), body, hashlib.sha256
    ).hexdigest()


# A realistic GitHub pull_request event payload (trimmed)
GITHUB_PR_PAYLOAD = {
    "action": "opened",
    "number": 42,
    "pull_request": {
        "title": "Add webhook adapter",
        "body": "This PR adds a generic webhook platform adapter.",
        "html_url": "https://github.com/org/repo/pull/42",
        "user": {"login": "contributor"},
        "head": {"ref": "feature/webhooks"},
        "base": {"ref": "main"},
    },
    "repository": {
        "full_name": "org/repo",
        "html_url": "https://github.com/org/repo",
    },
    "sender": {"login": "contributor"},
}


# ===================================================================
# Test 1: GitHub PR webhook triggers agent
# ===================================================================

class TestGitHubPRWebhook:

    @pytest.mark.asyncio
    async def test_github_pr_webhook_triggers_agent(self):
        """POST with a realistic GitHub PR payload should:
        1. Return 202 Accepted
        2. Call handle_message with a MessageEvent
        3. The event text contains the rendered prompt
        4. The event source has chat_type 'webhook'
        """
        secret = "gh-webhook-test-secret"
        routes = {
            "github-pr": {
                "secret": secret,
                "events": ["pull_request"],
                "prompt": (
                    "Review PR #{number} by {sender.login}: "
                    "{pull_request.title}\n\n{pull_request.body}"
                ),
                "deliver": "log",
            }
        }
        adapter = _make_adapter(routes)

        captured_events: list[MessageEvent] = []

        async def _capture(event: MessageEvent):
            captured_events.append(event)

        adapter.handle_message = _capture

        app = _create_app(adapter)
        body = json.dumps(GITHUB_PR_PAYLOAD).encode()
        sig = _github_signature(body, secret)

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/github-pr",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "X-GitHub-Event": "pull_request",
                    "X-Hub-Signature-256": sig,
                    "X-GitHub-Delivery": "gh-delivery-001",
                },
            )
            assert resp.status == 202
            data = await resp.json()
            assert data["status"] == "accepted"
            assert data["route"] == "github-pr"
            assert data["event"] == "pull_request"
            # The id header is not signed; the delivery is identified by the signed body.
            assert data["delivery_id"] == "sha256:" + hashlib.sha256(body).hexdigest()

        # Let the asyncio.create_task fire
        await asyncio.sleep(0.05)

        assert len(captured_events) == 1
        event = captured_events[0]
        assert "Review PR #42 by contributor" in event.text
        assert "Add webhook adapter" in event.text
        assert event.source.chat_type == "webhook"
        assert event.source.platform == Platform.WEBHOOK
        assert event.source.user_id == "webhook:github-pr"
        assert event.source.chat_id in adapter._delivery_info
        assert event.message_id == "sha256:" + hashlib.sha256(body).hexdigest()


# ===================================================================
# Test 3: Cross-platform delivery (webhook → Telegram)
# ===================================================================

class TestCrossPlatformDelivery:

    @pytest.mark.asyncio
    async def test_cross_platform_delivery(self):
        """When deliver='telegram', the response is routed to the
        Telegram adapter via gateway_runner.adapters."""
        routes = {
            "alerts": {
                "secret": _INSECURE_NO_AUTH,
                "prompt": "Alert: {message}",
                "deliver": "telegram",
                "deliver_extra": {"chat_id": "12345"},
            }
        }
        adapter = _make_adapter(routes)
        adapter.handle_message = AsyncMock()

        # Set up a mock gateway runner with a mock Telegram adapter
        mock_tg_adapter = AsyncMock()
        mock_tg_adapter.send = AsyncMock(return_value=SendResult(success=True))

        mock_runner = MagicMock()
        mock_runner._profile_name_for_source.return_value = None
        mock_runner.adapters = {Platform.TELEGRAM: mock_tg_adapter}
        mock_runner._authorization_adapter = lambda platform, profile=None: mock_runner.adapters.get(platform)
        mock_runner.config = GatewayConfig(
            platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")}
        )
        adapter.gateway_runner = mock_runner

        # First, simulate a webhook POST to set up delivery_info
        app = _create_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/alerts",
                json={"message": "Server is on fire!"},
                headers={"X-GitHub-Delivery": "alert-001"},
            )
            assert resp.status == 202
            runner = adapter._message_handler.__self__
            runner.adapters[Platform.TELEGRAM] = mock_tg_adapter
            adapter.gateway_runner = runner
            # The adapter stored delivery info under the event's opaque session identity.
            assert len(adapter._delivery_info) == 1
            chat_id = next(iter(adapter._delivery_info))
            result = await adapter.send(chat_id, "I've acknowledged the alert.")

        assert result.success is True
        mock_tg_adapter.send.assert_awaited_once_with(
            "12345", "I've acknowledged the alert.", metadata=None
        )
        # Delivery info is retained after send() so interim status messages
        # don't strand the final response (TTL-based cleanup happens on POST).
        assert chat_id in adapter._delivery_info


# ===================================================================
# Todoist: X-Todoist-Hmac-SHA256 is a base64 HMAC-SHA256 of the raw body,
# keyed with the app's client secret (developer.todoist.com, "Webhooks").
# ===================================================================

from tests.waiting import async_wait_until


def _todoist_signature(body: bytes, secret: str) -> str:
    """Compute X-Todoist-Hmac-SHA256 for *body* using *secret* (base64, not hex)."""
    import base64
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


TODOIST_NOTE_PAYLOAD = {
    "event_name": "note:added",
    "user_id": "2671355",
    "event_data": {"id": "6XR4GqQQCW6Gv9h4", "item_id": "6XR4H993xv8H5qCR", "content": "A"},
    "initiator": {"id": "2671355", "email": "me@example.com"},
}


class TestTodoistSignature:

    @pytest.mark.asyncio
    async def test_todoist_signed_post_is_accepted(self):
        secret = "todoist-client-secret"
        routes = {
            "todoist": {
                "secret": secret,
                "prompt": "Todoist {event_name}: {event_data.content}",
                "deliver": "log",
            }
        }
        adapter = _make_adapter(routes)
        captured_events: list[MessageEvent] = []

        async def _capture(event: MessageEvent):
            captured_events.append(event)

        adapter.handle_message = _capture
        app = _create_app(adapter)
        body = json.dumps(TODOIST_NOTE_PAYLOAD).encode()

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/todoist",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "Todoist-Webhooks",
                    "X-Todoist-Hmac-SHA256": _todoist_signature(body, secret),
                },
            )
            assert resp.status == 202
            data = await resp.json()
            assert data["status"] == "accepted"
            assert data["route"] == "todoist"

        await async_wait_until(lambda: len(captured_events) == 1, timeout=2)
        assert "Todoist note:added: A" in captured_events[0].text

    @pytest.mark.asyncio
    async def test_todoist_bad_signature_is_rejected(self):
        secret = "todoist-client-secret"
        routes = {"todoist": {"secret": secret, "prompt": "x", "deliver": "log"}}
        adapter = _make_adapter(routes)
        adapter.handle_message = AsyncMock()
        app = _create_app(adapter)
        body = json.dumps(TODOIST_NOTE_PAYLOAD).encode()

        async with TestClient(TestServer(app)) as cli:
            resp = await cli.post(
                "/webhooks/todoist",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Todoist-Hmac-SHA256": _todoist_signature(body, "wrong-secret"),
                },
            )
            assert resp.status == 404  # same as an unknown route, so route names cannot be enumerated
        adapter.handle_message.assert_not_called()

    @pytest.mark.asyncio
    async def test_todoist_signature_honours_the_route_pin(self):
        secret = "todoist-client-secret"
        body = json.dumps(TODOIST_NOTE_PAYLOAD).encode()
        headers = {"Content-Type": "application/json", "X-Todoist-Hmac-SHA256": _todoist_signature(body, secret)}
        for pin, status in (("todoist", 202), ("github", 404)):
            routes = {"todoist": {"secret": secret, "prompt": "x", "deliver": "log", "signature": pin}}
            adapter = _make_adapter(routes)
            adapter.handle_message = AsyncMock()
            async with TestClient(TestServer(_create_app(adapter))) as cli:
                resp = await cli.post("/webhooks/todoist", data=body, headers=headers)
                assert resp.status == status, pin
