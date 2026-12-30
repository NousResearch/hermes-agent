"""Telegram's native Stop button on drafts (Bot API 10.3, opt-in ``rich_draft_stop``).

Real python-telegram-bot against the local Bot API stand-in. The polling path and the interrupted turn
are covered by ``tests/e2e/core/platforms/test_telegram_draft_stop_button.py``.
"""

import httpx
import pytest
import pytest_asyncio

pytest.importorskip("telegram.ext")
pytest.importorskip("tornado")

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.fakes.platforms.telegram_standin import TelegramStandin
from tests.loopback_ports import listen_port

pytestmark = pytest.mark.platforms("posix")
CHAT = "111"


@pytest_asyncio.fixture
async def rig(request, monkeypatch):
    rich = request.param
    standin = TelegramStandin().start()
    port = listen_port()
    for name, value in {"URL": "https://example.test/telegram", "SECRET": "s3cret", "HOST": "127.0.0.1",
                        "PORT": str(port)}.items():
        monkeypatch.setenv(f"TELEGRAM_WEBHOOK_{name}", value)
    monkeypatch.setenv("HERMES_TELEGRAM_DISABLE_FALLBACK_IPS", "1")
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token=standin.token, extra={
        "base_url": standin.api_base, "base_file_url": standin.file_base,
        "rich_draft_stop": True, "rich_messages": rich, "rich_drafts": rich}))
    ran = []

    async def message_handler(event):
        ran.append((event.text, event.source.chat_id, event.source.user_id, event.source.thread_id))

    adapter.set_message_handler(message_handler)
    try:
        assert await adapter.connect()
        yield standin, adapter, ran, f"http://127.0.0.1:{port}/telegram"
    finally:
        await adapter.disconnect()
        standin.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("rig", [False, True], ids=["sendMessageDraft", "sendRichMessageDraft"], indirect=True)
async def test_webhook_tap_stops_only_the_topic_whose_draft_is_live(rig):
    standin, adapter, ran, url = rig

    async def tap(draft_id):
        update = standin.tap_stop(draft_id)
        assert "stopped_message_generation" in standin.allowed_updates
        async with httpx.AsyncClient(trust_env=False) as client:
            (await client.post(url, json=update, headers={
                "X-Telegram-Bot-Api-Secret-Token": "s3cret"})).raise_for_status()
        await adapter._app.settle_fetched_updates()
        await adapter.cancel_background_tasks()

    await adapter.send_draft(CHAT, 7, "text", {"thread_id": "42"})
    await adapter.send_draft(CHAT, 8, "text", {"thread_id": "43"})
    adapter.end_drafts([7])  # topic 42's reply finished
    await tap(7)
    assert ran == []
    await tap(8)
    assert ran == [("/stop", CHAT, CHAT, "43")]


@pytest.mark.asyncio
@pytest.mark.parametrize("rig", [True], indirect=True)
async def test_server_refusing_the_stop_fields_still_streams_drafts(rig):
    standin, adapter, _ran, _url = rig
    for method in ("sendMessageDraft", "sendRichMessageDraft"):
        standin.fail(method, {"ok": False, "error_code": 400, "description": "Bad Request: unknown parameter"},
                     status=400, times=99, match=lambda p: "can_stop" in p)
    assert (await adapter.send_draft(CHAT, 7, "one")).success
    before = len(standin.calls)
    assert (await adapter.send_draft(CHAT, 7, "one two")).success
    assert [(c.method, c.faulted) for c in standin.calls[before:]] == [("sendRichMessageDraft", False)]
