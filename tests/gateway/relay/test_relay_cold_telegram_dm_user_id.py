"""A relay send to a Telegram private chat carries ``user_id`` even when nothing warmed the cache.

The connector resolves a guild-less Telegram DM to a tenant only from ``metadata.user_id``. The
RelayAdapter learns it from inbound events, and that cache is empty after every restart or wake. A
cron job created outside Telegram (Desktop, dashboard) with ``deliver: telegram:<dm id>`` has no
origin user to fall back on, so its first fire after a wake left with no discriminator and was
declined ("target is not an approved destination for this connection"). A Telegram private chat's id
is its user's id, so an explicit-platform send can always name the user.
"""

from __future__ import annotations

import asyncio

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor

from tests.gateway.relay.stub_connector import StubConnector

DM_ID = "861704526"


def _desc(platform: str = "telegram") -> CapabilityDescriptor:
    return CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform=platform, label=platform.title(),
        max_message_length=4096, supports_draft_streaming=False, supports_edit=True,
        supports_threads=True, markdown_dialect="markdown_v2", len_unit="utf16",
        supported_ops=("send", "edit", "typing", "get_chat_info", "send_media"),
    )


class _MediaClient:
    enabled = True

    async def upload_with_error(self, file_path, *, mime=None, filename=None):
        return "https://conn.example/relay/media/aa11", ""


def _cold_adapter(platform: str = "telegram") -> tuple[RelayAdapter, StubConnector]:
    stub = StubConnector(_desc(platform))
    adapter = RelayAdapter(PlatformConfig(), _desc(platform), transport=stub)
    adapter._media_client = _MediaClient()
    return adapter, stub


@pytest.mark.asyncio
async def test_cron_fire_from_a_non_telegram_origin_reaches_the_wire_with_user_id(monkeypatch, tmp_path):
    """The reported shape, end to end: Desktop-created job, explicit DM target, home without a
    stored user, cold adapter. Both the text and the attachment frame must name the user."""
    adapter, stub = _cold_adapter()
    image = tmp_path / "chart.png"
    image.write_bytes(b"png")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (image.parent,))
    config = GatewayConfig(platforms={
        Platform.RELAY: PlatformConfig(enabled=True),
        Platform.TELEGRAM: PlatformConfig(enabled=False, home_channel=HomeChannel(
            platform=Platform.TELEGRAM, chat_id=DM_ID, name="Home")),
    })
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: config)
    monkeypatch.setattr("cron.scheduler.load_config", lambda: {"cron": {"wrap_response": False}})
    job = {"id": "brief", "deliver": f"telegram:{DM_ID}",
           "origin": {"platform": "desktop", "chat_id": "session-1"}}

    error = await asyncio.to_thread(
        _deliver_result, job, f"Morning brief\nMEDIA:{image.as_posix()}",
        adapters={Platform.RELAY: adapter}, loop=asyncio.get_running_loop())

    assert error is None
    assert [a["op"] for a in stub.sent] == ["send", "send_media"]
    assert [a["metadata"].get("user_id") for a in stub.sent] == [DM_ID, DM_ID]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform, chat_id", [
    ("telegram", "-1001234567890"),  # a group or channel id is not a user
    ("discord", DM_ID),  # only Telegram equates a positive chat id with its user
])
async def test_no_user_id_is_invented_for_other_chats(platform, chat_id):
    adapter, stub = _cold_adapter(platform)
    result = await adapter.send_for_platform(platform, chat_id, "hi")
    assert result.success
    assert "user_id" not in stub.sent[-1]["metadata"]


@pytest.mark.asyncio
async def test_a_known_user_wins_over_the_chat_id():
    adapter, stub = _cold_adapter()
    await adapter.send_for_platform("telegram", DM_ID, "hi", metadata={"user_id": "42"})
    assert stub.sent[-1]["metadata"]["user_id"] == "42"
