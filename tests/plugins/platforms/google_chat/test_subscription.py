"""A missing Pub/Sub subscription is permanent even after startup (regression for #173943)."""

from unittest.mock import AsyncMock

import pytest

from plugins.platforms.google_chat import adapter as google_chat

pytest_plugins = ("tests.gateway.test_google_chat",)  # Google shims and adapter fixture


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_at", ["subscribe", "result"])
async def test_deleted_subscription_stops_supervisor(adapter, monkeypatch, failure_at):
    adapter._mark_connected()
    subscribe = adapter._subscriber.subscribe
    # StreamingPullFuture.result() can report deletion after subscribe() succeeds.
    target = subscribe if failure_at == "subscribe" else subscribe.return_value.result
    target.side_effect = google_chat.gax_exceptions.NotFound("deleted")
    monkeypatch.setattr(google_chat.asyncio, "sleep", AsyncMock(side_effect=AssertionError("unexpected retry")))

    await adapter._run_supervisor()

    subscribe.assert_called_once()
    assert adapter.fatal_error_code == "subscription_not_found"
    assert adapter.fatal_error_message == "Pub/Sub subscription not found at configured path"
    assert not adapter.fatal_error_retryable
    assert not adapter.is_connected
