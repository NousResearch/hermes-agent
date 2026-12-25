"""Lifecycle pushes must stay out of the mobile connector's delivery history."""
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.platforms.base import SendResult
from gateway.run import GatewayRunner


class PluginPlatform(Enum):
    PUSH = "push"


@pytest.fixture
def push_target(monkeypatch):
    runner = object.__new__(GatewayRunner)
    home = SimpleNamespace(chat_id="device", thread_id=None)
    adapter = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True)))
    transport = SimpleNamespace(
        is_relay=False, adapter=adapter, send=AsyncMock(return_value=SendResult(success=True)),
    )
    cfg = SimpleNamespace(gateway_restart_notification=True)
    target = ("default", PluginPlatform.PUSH, cfg, home, transport)
    monkeypatch.setattr(runner, "_served_home_channel_transports", lambda: [target])
    monkeypatch.setattr(runner, "_thread_metadata_for_target", lambda *args, **kwargs: None)
    return runner, home, transport


@pytest.mark.asyncio
async def test_online_push_is_system_but_ordinary_home_delivery_is_unchanged(push_target):
    runner, home, transport = push_target
    await runner._send_home_channel_startup_notifications()
    transport.send.assert_awaited_once()
    assert transport.send.await_args.kwargs["metadata"]["kind"] == "system"
    await runner._send_home_channel_message(PluginPlatform.PUSH, home, transport, "日报", "%s %s %s")
    transport.adapter.send.assert_awaited_once_with("device", "日报")


@pytest.mark.asyncio
async def test_shutdown_push_preserves_routing(push_target):
    runner, home, transport = push_target
    metadata = {"scope_id": "scope"}
    await runner._send_shutdown_notice(
        transport.adapter, home.chat_id, "网关正在重启", "home channel", "push", metadata=metadata,
    )
    sent = transport.adapter.send.await_args.kwargs["metadata"]
    assert sent["kind"] == "system"
    assert sent["scope_id"] == "scope"
    assert metadata == {"scope_id": "scope"}


@pytest.mark.asyncio
async def test_restart_confirmation_is_system_push(push_target, monkeypatch):
    runner, home, transport = push_target
    runner.config = SimpleNamespace(platforms={})
    monkeypatch.setattr("gateway.run_notifications_restart.Platform", PluginPlatform)
    monkeypatch.setattr("gateway.delivery.resolve_delivery_transport", lambda *args: transport)
    monkeypatch.setattr(runner, "_adapters_for_profile", lambda profile: {})
    monkeypatch.setattr(runner, "_pending_marker_metadata", lambda *args: {"thread_id": "topic"})
    await runner._deliver_restart_notification({"platform": "push", "chat_id": home.chat_id})
    assert transport.send.await_args.kwargs["metadata"] == {"thread_id": "topic", "kind": "system"}
