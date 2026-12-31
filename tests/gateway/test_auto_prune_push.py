"""Low-disk prompts are system notices even when the relay has no devices (#180269)."""
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.run import GatewayRunner
from gateway.run_housekeeping_disk import _post
from hermes_cli.prune_advisor import Advice, DiskSnapshot


class Platform(Enum):
    PUSH = "push"
    TELEGRAM = "telegram"


@pytest.mark.asyncio
@pytest.mark.parametrize("relay", [False, True])
async def test_auto_prune_push_is_system_on_retries_and_recovery(monkeypatch, tmp_path, relay):
    runner = object.__new__(GatewayRunner)
    home = SimpleNamespace(chat_id="device", thread_id=None, user_id="owner", scope_id="scope")
    adapter = SimpleNamespace(send=AsyncMock())
    failed = SimpleNamespace(success=False, error="HTTP 404: no devices registered for this install")
    ok = SimpleNamespace(success=True)
    adapter.send.side_effect = [failed, failed, ok]
    transport = SimpleNamespace(adapter=adapter, is_relay=relay, send=AsyncMock(side_effect=[failed, failed, ok]))
    route = {"thread_id": "topic"} if relay else None
    monkeypatch.setattr(runner, "_thread_metadata_for_target", lambda *args, **kwargs: route)
    monkeypatch.setattr(runner, "_served_home_channel_transports",
                        lambda: [(None, Platform.PUSH, None, home, transport)])
    monkeypatch.setattr("gateway.warning_notifications.effective_user_config", lambda: {})
    advice = Advice(DiskSnapshot(db_bytes=500, free_bytes=1, total_bytes=1000), 30, 0, 0, 0)

    for success in (False, False, True):
        assert await _post(runner, None, tmp_path, advice) is success

    expected = {"kind": "system"}
    if relay:
        expected.update(thread_id="topic", user_id="owner", scope_id="scope")
    assert [call.kwargs["metadata"] for call in transport.send.await_args_list] == [expected] * 3
    assert route == ({"thread_id": "topic"} if relay else None)
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,system_notice", [(Platform.PUSH, False), (Platform.TELEGRAM, True)])
async def test_ordinary_push_and_other_platforms_keep_existing_delivery(monkeypatch, platform, system_notice):
    runner = object.__new__(GatewayRunner)
    home = SimpleNamespace(chat_id="device", thread_id=None)
    adapter = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(success=True)))
    transport = SimpleNamespace(adapter=adapter, is_relay=False)
    monkeypatch.setattr(runner, "_thread_metadata_for_target", lambda *args, **kwargs: None)

    assert await runner._send_home_channel_message(
        platform, home, transport, "message", "%s %s %s", system_notice=system_notice)
    adapter.send.assert_awaited_once_with("device", "message")
