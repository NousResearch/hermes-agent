"""Exercise the real Telegram presentation paths without sending to a service."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.error import BadRequest

from gateway.config import PlatformConfig
from gateway.kanban_watchers_notifier import _KanbanNotification
from plugins.platforms.telegram.adapter import TelegramAdapter

CARD = "t_0123abcd"
PRIVATE = f"https://work.example.invalid/cards/{CARD}"
PUBLIC = "https://example.invalid/tickets/123"
RULES = [
    r"\[[^\]\n]*\]\(https?://work\.example\.invalid/[^)\s]*\)",
    r"https?://work\.example\.invalid/[^\s<>\])]+",
    r"(?<![\w-])t\\?_[0-9a-f]{8}(?![\w-])",
]


def adapter(monkeypatch, *, rules=RULES):
    extra = {"outbound_redact_patterns": rules}
    target = TelegramAdapter(PlatformConfig(enabled=True, token="synthetic", extra=extra))
    target._bot = SimpleNamespace(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id=55)),
        edit_message_text=AsyncMock(return_value=True),
        send_message_draft=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(target, "_chat_outbound_slot_remaining", lambda _chat: 0)
    return target


def assert_clean(kwargs):
    text = kwargs["text"].replace("\\", "")  # disregard Telegram MarkdownV2 escapes
    assert CARD not in text
    assert "work.example.invalid" not in text
    assert "Synthetic" in text


@pytest.mark.asyncio
async def test_notifier_and_editable_status_redact_before_telegram_send(monkeypatch):
    target = adapter(monkeypatch)
    sub = {"task_id": CARD, "platform": "telegram", "delivery_mode": "notify", "chat_id": "4242"}
    notify = _KanbanNotification(None, {"sub": sub, "task": None}, platform_cls=None, sub_fail_counts={})
    notify.adapter = target
    event = SimpleNamespace(kind="blocked", payload={"kind": "needs_input", "reason": f"Synthetic: {PRIVATE}"})
    assert await notify._send_event(event, notify.format_event(event))
    assert (await target.send_or_update_status("4242", "progress", f"Synthetic: {CARD}")).success
    assert (await target.send_or_update_status("4242", "progress", f"Synthetic: [progress]({PRIVATE})")).success
    assert target._bot.send_message.await_count == 2
    for call in target._bot.send_message.await_args_list:
        assert call.kwargs["chat_id"] == 4242
        assert_clean(call.kwargs)
    target._bot.edit_message_text.assert_awaited_once()
    edited = target._bot.edit_message_text.await_args.kwargs
    assert edited["chat_id"] == 4242 and edited["message_id"] == 55
    assert_clean(edited)


@pytest.mark.asyncio
async def test_reply_draft_and_edits_redact_before_the_bot_api(monkeypatch):
    target = adapter(monkeypatch)
    text = f"Synthetic 😀 `{CARD}` [private]({PRIVATE}) [ticket]({PUBLIC})"
    assert (await target._send_with_retry("4242", text, reply_to="27", metadata={"thread_id": "99"})).success
    assert (await target.send_draft("4242", 7, text)).success
    assert (await target.edit_message("4242", "55", text, finalize=False)).success
    target._bot.edit_message_text.side_effect = [BadRequest("Can't parse entities"), True]
    assert (await target.edit_message("4242", "55", text, finalize=True)).success
    for method, expected_count in ((target._bot.send_message, 1), (target._bot.send_message_draft, 1),
                                   (target._bot.edit_message_text, 3)):
        assert method.await_count == expected_count
        for call in method.await_args_list:
            assert_clean(call.kwargs)
            assert PUBLIC in call.kwargs["text"].replace("\\", "")
    sent = target._bot.send_message.await_args.kwargs
    assert sent["reply_to_message_id"] == 27 and sent["message_thread_id"] == 99


@pytest.mark.asyncio
async def test_plain_fallback_masks_before_clipping(monkeypatch):
    target = adapter(monkeypatch)
    text = "Synthetic " + "a" * 3480 + " " + CARD
    assert text[:3500].endswith("t_0123abc")
    assert (await target._send_plain_fallback("4242", text, reply_to=None, metadata=None)).success
    target._bot.send_message.assert_awaited_once()
    sent = target._bot.send_message.await_args.kwargs["text"].replace("\\", "")
    assert "t_0123" not in sent
    assert "Synthetic" in sent


@pytest.mark.asyncio
async def test_an_oversized_reply_redacts_the_exported_markdown(monkeypatch):
    target = adapter(monkeypatch)
    delivered = []

    async def upload(_chat, path, **_kwargs):
        from gateway.platforms.base import SendResult
        delivered.append(Path(path).read_text(encoding="utf-8"))
        return SendResult(success=True, message_id="42")

    monkeypatch.setattr(target, "send_reply_document", upload)
    prose = "Synthetic filler. " * 2400
    assert (await target._send_with_retry("4242", f"{prose}\n{PRIVATE}")).success
    assert len(delivered) == 1 and prose in delivered[0]
    assert_clean({"text": delivered[0]})
    target._bot.send_message.assert_not_awaited()


def test_media_caption_masks_before_the_1024_cap(monkeypatch):
    target = adapter(monkeypatch)
    caption = "a" * 1020 + f" {CARD} Synthetic"
    masked = target._outbound_caption(caption)
    assert CARD not in masked and "t_0123" not in masked
    assert masked.startswith("a" * 1020 + " RED") and len(masked) == 1024
    assert TelegramAdapter._caption_1024(caption) == caption[:1024]


@pytest.mark.asyncio
async def test_unconfigured_adapter_preserves_text(monkeypatch):
    target = adapter(monkeypatch, rules=[])
    assert (await target.send("4242", f"Synthetic {CARD}")).success
    assert CARD in target._bot.send_message.await_args.kwargs["text"].replace("\\", "")


@pytest.mark.parametrize("before_final", [True, False])
@pytest.mark.asyncio
async def test_rich_reply_and_draft_mask_the_markdown_payload(monkeypatch, before_final):
    target = adapter(monkeypatch)
    target._rich_messages_enabled = target._rich_drafts_enabled = True
    target._bot.do_api_request = AsyncMock(return_value={"message_id": 55})
    text = f"Synthetic {CARD} {PRIVATE}\n\n| A | B |\n|---|---|\n| 1 | 2 |"
    if before_final:
        assert (await target.send_draft("4242", 7, text)).success
    else:
        assert (await target.send("4242", text)).success
    target._bot.do_api_request.assert_awaited_once()
    call = target._bot.do_api_request.await_args
    assert call.args == (("sendRichMessageDraft" if before_final else "sendRichMessage"),)
    assert_clean({"text": call.kwargs["api_kwargs"]["rich_message"]["markdown"]})


@pytest.mark.asyncio
async def test_standalone_send_filters_before_formatting(monkeypatch):
    from plugins.platforms.telegram import standalone

    target = adapter(monkeypatch)
    monkeypatch.setattr(standalone, "_telegram_bot", lambda _token, _extra: target._bot)
    text = f"Synthetic <b>update</b> <a href='{PRIVATE}'>label</a> {CARD}"
    result = await standalone.standalone_send(target.config, "4242", text, thread_id="37")
    assert result["success"]
    target._bot.send_message.assert_awaited_once()
    kwargs = target._bot.send_message.await_args.kwargs
    assert kwargs["message_thread_id"] == 37
    assert_clean(kwargs)


@pytest.mark.parametrize("configured", [True, False])
def test_turn_and_proxy_buffer_only_when_a_policy_needs_whole_text(monkeypatch, configured):
    import gateway.run as gateway_run
    from gateway.config import GatewayConfig, Platform, StreamingConfig
    from gateway.run_turn import GatewayTurnMixin
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.stream_consumer import StreamConsumerConfig

    target = adapter(monkeypatch, rules=RULES if configured else [])
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="4242", chat_type="dm")
    runner = SimpleNamespace(
        config=GatewayConfig(streaming=StreamingConfig(enabled=True)),
        _delivery_adapter_for=lambda _source: target,
        _build_stream_consumer_config=lambda *_args, **_kw: (StreamConsumerConfig(), None),
    )
    ctx = SimpleNamespace(
        mute_notification_reply=False, streaming_tts_consumer_holder=[None], user_config={},
        resolve_display_setting=lambda *_args: None, scheduled_heartbeat=False,
        interim_assistant_messages_enabled=True, source=source, _status_thread_metadata=None,
        progress_queue=None, event_message_id=None, _run_still_current=lambda: True,
        stream_consumer_holder=[None],
    )
    monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
    consumer, delta, _, interim = TurnRunner(runner, ctx)._setup_stream_consumer("telegram")
    assert (consumer is None, delta is None, not interim) == (configured,) * 3
    proxy = GatewayTurnMixin._proxy_stream_consumer(runner, source, None, None, lambda: True)
    assert (proxy is None) is configured


def test_invalid_configuration_does_not_open_an_unfiltered_adapter(monkeypatch):
    with pytest.raises(ValueError, match="invalid regex"):
        adapter(monkeypatch, rules=["["])


def test_telegram_extra_loads_the_policy_from_the_profile_config():
    import json

    from gateway.config import Platform, load_gateway_config
    from hermes_constants import get_hermes_home

    config = {"platforms": {"telegram": {"enabled": True, "token": "synthetic-token",
                                         "extra": {"outbound_redact_patterns": RULES}}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    target = TelegramAdapter(load_gateway_config(strict=True).platforms[Platform.TELEGRAM])
    assert_clean({"text": target.prepare_outbound_text(f"Synthetic {CARD} {PRIVATE}")})
