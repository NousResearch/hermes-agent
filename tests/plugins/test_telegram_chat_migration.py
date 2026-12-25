"""A group that became a supergroup: one conversation, and settings under either id apply to it."""

from types import SimpleNamespace

import pytest

pytest.importorskip("telegram.ext", reason="python-telegram-bot required")

from telegram import Update

from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageType
from gateway.profile_routing import match_profile_route, parse_profile_routes
from gateway.run import GatewayRunner, _get_channel_override
from gateway.session import SessionSource
from gateway.session_ingress_context import _runtime_profile
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_chat_migration import apply_chat_migration
from plugins.platforms.telegram.telegram_clarify_binding import ClarifyPrompt, tap_matches_prompt

OLD, NEW, STRANGER = -4012345678, -1002012345678, -1002099999999


def _update(chat_id, *, tap=False, **fields):
    message = {"message_id": 7, "date": 1800000000, "chat": {"id": chat_id, "type": "supergroup"}, **fields}
    body = {"callback_query": {"id": "q", "from": {"id": 5, "is_bot": False, "first_name": "H"},
                               "chat_instance": "c", "data": "cl:x:0", "message": message}} if tap else {"message": message}
    return Update.de_json({"update_id": 1, **body}, None)


def _adapter(**extra):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra=extra))
    apply_chat_migration(adapter, _update(OLD, migrate_to_chat_id=NEW))
    return adapter


def _inbound(adapter, chat_id, **fields):
    update = _update(chat_id, text="hi", **fields)
    apply_chat_migration(adapter, update)
    return update.message


@pytest.mark.parametrize("listed", [OLD, NEW])
@pytest.mark.parametrize("configured", [OLD, NEW])
def test_settings_under_either_id_apply_and_admit_only_this_group(listed, configured):
    adapter = _adapter(
        require_mention=True, allowed_chats=[str(listed)], free_response_topics=[f"{configured}:12"],
        group_topics=[{"chat_id": configured, "topics": [{"name": "Ops", "thread_id": 12, "skill": "ops"}]}],
        channel_prompts={str(configured): "be brief"})
    forum = {"id": NEW, "type": "supergroup", "is_forum": True}
    topic = _inbound(adapter, NEW, chat=forum, message_thread_id=12, is_topic_message=True)
    assert topic.chat.id == OLD  # still the conversation it was
    assert adapter._should_process_message(topic)
    event = adapter._build_message_event(topic, MessageType.TEXT)
    assert (event.source.chat_topic, event.auto_skill, event.channel_prompt) == ("Ops", "ops", "be brief")
    # The other topics keep the mention rule, and no other chat gains anything.
    assert not adapter._should_process_message(
        _inbound(adapter, NEW, chat=forum, message_thread_id=13, is_topic_message=True))
    stranger = {"id": STRANGER, "type": "supergroup", "is_forum": True}
    assert not adapter._should_process_message(
        _inbound(adapter, STRANGER, chat=stranger, message_thread_id=12, is_topic_message=True))


def test_a_conversation_already_running_under_the_new_id_goes_on_there():
    adapter = _adapter(allowed_chats=[str(OLD)])
    origin = SimpleNamespace(platform=Platform.TELEGRAM, chat_id=str(NEW))
    adapter._session_store = SimpleNamespace(list_sessions=lambda: [SimpleNamespace(origin=origin)])
    message = _inbound(adapter, NEW)
    assert message.chat.id == NEW and str(NEW) in adapter._telegram_allowed_chats()


@pytest.mark.parametrize("configured", [OLD, NEW])
def test_gateway_lookups_accept_either_id(configured, monkeypatch):
    _adapter()
    monkeypatch.setenv("TELEGRAM_GROUP_ALLOWED_CHATS", str(configured))
    override = ChannelOverride(model="group/model")
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(channel_overrides={str(configured): override})})
    routes = parse_profile_routes([{"platform": "telegram", "chat_id": configured, "profile": "work"}])
    runner = GatewayRunner.__new__(GatewayRunner)
    for chat_id, applies in ((str(OLD), True), (str(NEW), True), (str(STRANGER), False)):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="group", user_id="5")
        assert (_get_channel_override(config, Platform.TELEGRAM, chat_id) is override) is applies
        assert (match_profile_route(routes, "telegram", chat_id=chat_id) is not None) is applies
        assert runner._chat_scoped_grant(source, None, True, False) is applies


def test_a_route_written_again_under_the_new_id_replaces_the_old_one():
    """Both match equally well; ingress refuses a tie, so the group would fall silent."""
    _adapter()
    routes = parse_profile_routes([
        {"platform": "telegram", "chat_id": OLD, "profile": "before"},
        {"platform": "telegram", "chat_id": NEW, "profile": "after"},
        {"platform": "telegram", "chat_id": OLD, "thread_id": 12, "profile": "topic"}])
    runner = SimpleNamespace(config=SimpleNamespace(profile_routes=routes))
    for thread, profile in ((None, "after"), ("12", "topic")):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=str(OLD), chat_type="group", thread_id=thread)
        assert match_profile_route(routes, "telegram", chat_id=str(OLD), thread_id=thread).profile == profile
        assert _runtime_profile(runner, source, None, "default", {}, False) == profile


@pytest.mark.asyncio
async def test_a_tap_on_a_prompt_sent_through_the_old_id_is_accepted():
    sent = SimpleNamespace(chat_id=NEW, message_id=7)  # Telegram answers with the chat's real id
    prompt = ClarifyPrompt.from_sent("session", sent, str(OLD))
    tap = _update(NEW, tap=True)
    apply_chat_migration(_adapter(), tap)
    assert await tap_matches_prompt(tap.callback_query, "x", prompt, "denied")
