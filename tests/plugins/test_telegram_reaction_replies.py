"""Offline PTB dispatch: only transport and the final agent call are replaced."""
import asyncio
import time
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("telegram")
from telegram import Message, Update

from plugins.platforms.telegram.adapter import _apply_yaml_config
from tests.plugins.test_telegram_update_admission import connected, update

CHAT = {"id": -42, "type": "supergroup", "is_forum": True}


def reaction(bot, uid, mid=42, emoji="😘", old=(), user=88, chat=CHAT):
    def icons(values):
        return [{"type": "emoji", "emoji": value} for value in values]

    return Update.de_json({"update_id": uid, "message_reaction": {
        "chat": chat, "message_id": mid, "date": 1800000001,
        "user": {"id": user, "first_name": "Reader", "is_bot": user == bot.id},
        "old_reaction": icons(old), "new_reaction": icons([emoji] if emoji else []),
    }}, bot)


def sent(bot, mid, topic=37, chat=CHAT, **fields):
    return Message.de_json({"message_id": mid, "date": 1800000000, "chat": chat, "from": bot.bot.to_dict(),
                            "is_topic_message": bool(topic), "message_thread_id": topic, **fields}, bot)


@pytest.mark.asyncio
async def test_reaction_reply_dispatch(monkeypatch):
    extra = _apply_yaml_config({}, {"reaction_triggers": True}) or {}
    extra.update(allowed_topics=["37"], require_mention=True)
    async with connected(monkeypatch, extra=extra) as (adapter, app, delivered):
        bot = app.bot
        monkeypatch.setattr(type(bot), "send_message", AsyncMock(side_effect=[sent(bot, 42), sent(bot, 43)]))
        await adapter._send_chunks("-42", ["first", "last"], [], None, {"thread_id": "37"}, adapter._telegram_error_types())
        for uid, mid in enumerate((42, 43), 10):
            update = reaction(bot, uid, mid, old=["👍"])
            await app.process_update(update)
            await app.process_update(update)  # redelivery
            await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [(e.text, e.source.thread_id, e.reply_to_message_id, e.reply_to_text) for e in delivered] == [
            ("😘", "37", "42", "first"), ("😘", "37", "43", "last")]
        assert all(e.source.user_id == "88" and not e.message_id for e in delivered)
        for uid, kwargs in enumerate(({"mid": 999}, {"user": 89}, {"user": bot.id}, {"emoji": None}, {"old": ["😘"]}), 20):
            await app.process_update(reaction(bot, uid, **kwargs))
        for uid, setting in enumerate((False, [], ["👍"], [""], "false"), 30):
            adapter.config.extra["reaction_triggers"] = setting
            await app.process_update(reaction(bot, uid))
        adapter.config.extra.update(reaction_triggers=True, allowed_topics=["38"])
        await app.process_update(reaction(bot, 40))
        assert not adapter._pending_text_batches and len(delivered) == 2
        adapter.config.extra.update(reaction_triggers=["❤️"], allowed_topics=["37"])
        await app.process_update(reaction(bot, 41, emoji="❤"))
        await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert delivered[-1].text == "❤"
        adapter.config.extra["reaction_triggers"] = ["❤"]
        await app.process_update(reaction(bot, 42, emoji="❤️", old=["❤"]))
        assert not adapter._pending_text_batches
        await app.process_update(reaction(bot, 43, emoji="❤️"))
        await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert delivered[-1].text == "❤️"


@pytest.mark.asyncio
async def test_reaction_media_and_batching(monkeypatch):
    async with connected(monkeypatch, extra={"reaction_triggers": ["😘", "👍"]}) as (adapter, app, delivered):
        bot = app.bot
        kinds = ["voice", "photo", "photo", "document", "video", "audio", "animation"]
        for mid, kind in enumerate(kinds, 50):
            msg = sent(bot, mid, topic=None if mid == 52 else 37, caption="sunset" if mid == 51 else None)
            await adapter._send_media(AsyncMock(return_value=msg), "-42", None, None, kind, **{kind: "offline"})
            await app.process_update(reaction(bot, mid, mid))
            if mid == 50:
                await app.process_update(reaction(bot, 60, mid, emoji="👍"))
            await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [(e.source.thread_id, e.reply_to_text) for e in delivered] == [
            ("37", "a voice message"), ("37", "sunset"), ("1", "a photo"), ("37", "a document"),
            ("37", "a video"), ("37", "an audio file"), ("37", "an animation")]
        # A non-forum receipt doesn't prove General if the chat later becomes a forum.
        unknown = sent(bot, 57, topic=None, chat={**CHAT, "is_forum": False})
        await adapter._send_media(AsyncMock(return_value=unknown), "-42", None, None, "photo", photo="offline")
        await app.process_update(reaction(bot, 57, 57))
        assert not adapter._pending_text_batches
        assert delivered[0].text.split() == ["😘", "👍"]


@pytest.mark.asyncio
async def test_dm_rich_reply_uses_final_edit_and_expires(monkeypatch):
    from gateway import rich_sent_store

    chat = {"id": 88, "type": "private"}
    async with connected(monkeypatch, extra={"reaction_triggers": True}) as (adapter, app, delivered):
        bot = app.bot
        monkeypatch.setattr(type(bot), "do_api_request", AsyncMock(return_value={"chat": chat, "message_id": 42}))
        assert (await adapter._try_send_rich("88", "draft", None, None)).success
        await adapter._after_legacy_edit("88", "42", "Good night", "Good night", True, False)
        await app.process_update(reaction(bot, 101, chat=chat))
        await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [(e.text, e.reply_to_text, e.source.thread_id) for e in delivered] == [("😘", "Good night", None)]
        for uid, marker in enumerate(("111:0:1", f"222:0:{int(time.time())}"), 102):
            rich_sent_store.record_marker(88, [42], "telegram_reaction_target", marker)
            await app.process_update(reaction(bot, uid, chat=chat))
        assert not adapter._pending_text_batches


@pytest.mark.asyncio
async def test_reaction_actor_and_chat_gates(monkeypatch):
    async with connected(monkeypatch, extra={"reaction_triggers": True}) as (adapter, app, delivered):
        bot = app.bot
        await adapter._send_media(AsyncMock(return_value=sent(bot, 42)), "-42", None, None, "photo", photo="offline")
        adapter.config.extra["allowed_chats"] = ["-99"]
        await app.process_update(reaction(bot, 91))
        adapter.config.extra["allowed_chats"] = ["-42"]
        data = reaction(bot, 92).to_dict()
        del data["message_reaction"]["user"]
        data["message_reaction"]["actor_chat"] = {"type": "channel", "id": -72, "title": "Channel"}
        await app.process_update(Update.de_json(data, bot))
        assert not adapter._pending_text_batches and not delivered
        adapter.set_authorization_check(lambda uid, kind, cid, **kw: uid == "-72" and kw.get("thread_id") == "37")
        data["update_id"] = 93
        await app.process_update(Update.de_json(data, bot))
        await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [e.source.user_id for e in delivered] == ["-72"]


@pytest.mark.asyncio
async def test_album_replies_default_off_and_observer_preserved(monkeypatch):
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: name == "gateway_platform_event")
    async with connected(monkeypatch) as (adapter, app, delivered):
        observer = adapter._platform_event_handler = AsyncMock()
        items = [sent(app.bot, 81), sent(app.bot, 82, caption="second")]
        adapter.config.extra["reaction_triggers"] = True
        await adapter._send_media(AsyncMock(return_value=items), "-42", None, None, "media group", media=[])
        del adapter.config.extra["reaction_triggers"]
        await app.process_update(reaction(app.bot, 80, 81))
        assert not adapter._pending_text_batches
        adapter.config.extra["reaction_triggers"] = ["😘"]
        for mid in (81, 82):
            await app.process_update(reaction(app.bot, mid, mid))
            await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [e.reply_to_text for e in delivered] == ["a photo", "second"]
        assert observer.await_count == 3


@pytest.mark.asyncio
async def test_typed_and_reaction_sender_parity(monkeypatch):
    async with connected(monkeypatch, extra={"reaction_triggers": True}) as (adapter, app, delivered):
        bot = app.bot
        await adapter._send_media(AsyncMock(return_value=sent(bot, 42)), "-42", None, None, "photo", photo="offline")
        for user in (89, 88):
            typed = update(bot, uid=user, group=True, chat=-42, user=user, text="👍").to_dict()
            typed["message"].update(chat=CHAT, message_thread_id=37, is_topic_message=True,
                                    reply_to_message=sent(bot, 42, text="a photo").to_dict())
            for item in (Update.de_json(typed, bot), reaction(bot, user + 100, user=user)):
                await app.process_update(item)
                await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        assert [(e.source.user_id, e.text) for e in delivered] == [("88", "👍"), ("88", "😘")]


@pytest.mark.asyncio
@pytest.mark.parametrize("emoji", ["👍", "👎"])
async def test_reaction_never_answers_unrelated_pending_approval(monkeypatch, emoji):
    from approval.gate import _gateway_queues
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import has_required_approval
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner

    async with connected(monkeypatch, extra={"reaction_triggers": True}) as (adapter, app, delivered):
        draft = sent(app.bot, 42, caption="An earlier draft")
        await adapter._send_media(AsyncMock(return_value=draft), "-42", None, None, "photo", photo="offline")
        runner = GatewayRunner(config=GatewayConfig())
        runner._handle_approve_command = AsyncMock(return_value=None)
        runner._handle_deny_command = AsyncMock(return_value=None)
        await app.process_update(reaction(app.bot, 110, emoji=emoji))
        await asyncio.gather(*adapter._pending_text_batch_tasks.values())
        event, = delivered
        key = adapter._event_session_key(event)
        monkeypatch.setitem(_gateway_queues, key, [_ApprovalEntry({"command": "inert test request"})])
        assert has_required_approval(key) and event.reply_to_text == "An earlier draft"
        assert not await runner._route_plaintext_approval_while_busy(event, key)
        runner._handle_approve_command.assert_not_awaited()
        runner._handle_deny_command.assert_not_awaited()
        assert event.text == emoji and not event.allow_gateway_control and has_required_approval(key)
