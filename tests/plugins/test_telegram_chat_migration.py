"""A group that became a supergroup: one conversation, and settings under either id apply to it."""

import asyncio
import contextlib
import json
import subprocess
import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest

pytest.importorskip("telegram.ext", reason="python-telegram-bot required")

from telegram import Bot, Update
from telegram.error import TelegramError
from telegram.request import HTTPXRequest

from approval import clarify_gateway
from gateway import mirror
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import resolve_channel_prompt
from gateway.platforms.event import MessageType
from gateway.profile_routing import match_profile_route, parse_profile_routes
from gateway.run import GatewayRunner, _get_channel_override
from gateway.session import SessionSource, build_session_key
from gateway.session_ingress_context import _runtime_profile
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from gateway.telegram_identity import conversation_key, migrated_chats
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_chat_migration import learn_chat_migration
from plugins.platforms.telegram.telegram_clarify_binding import ClarifyPrompt, tap_matches_prompt
from plugins.platforms.telegram.telegram_network import build_ptb_requests
from tests.fakes.platforms.telegram_moving_group import NEW, OLD, STRANGER, SUPERGROUP, MovingGroupStandin
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.waiting import async_wait_until


def _update(chat_id, *, tap=False, **fields):
    message = {"message_id": 7, "date": 1800000000, "chat": {"id": chat_id, "type": "supergroup"}, **fields}
    body = {"callback_query": {"id": "q", "from": {"id": 5, "is_bot": False, "first_name": "H"},
                               "chat_instance": "c", "data": "cl:x:0", "message": message}} if tap else {"message": message}
    return Update.de_json({"update_id": 1, **body}, None)


def _adapter(**extra):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="1:t", extra=extra))
    learn_chat_migration(_update(OLD, migrate_to_chat_id=NEW))
    return adapter


def _inbound(chat_id, **fields):
    return _update(chat_id, text="hi", **fields).message


@pytest.mark.parametrize("listed", [OLD, NEW])
@pytest.mark.parametrize("configured", [OLD, NEW])
def test_settings_under_either_id_apply_and_admit_only_this_group(listed, configured):
    adapter = _adapter(
        require_mention=True, allowed_chats=[str(listed)], free_response_topics=[f"{configured}:12"],
        group_topics=[{"chat_id": configured, "topics": [{"name": "Ops", "thread_id": 12, "skill": "ops"}]}],
        channel_prompts={str(configured): "be brief"})
    forum = {"id": NEW, "type": "supergroup", "is_forum": True}
    topic = _inbound(NEW, chat=forum, message_thread_id=12, is_topic_message=True)
    assert adapter._should_process_message(topic)
    event = adapter._build_message_event(topic, MessageType.TEXT)
    assert (event.source.chat_topic, event.auto_skill, event.channel_prompt) == ("Ops", "ops", "be brief")
    assert event.source.chat_id == str(NEW)  # its message ids are the new chat's ...
    assert f":{OLD}:" in adapter._event_session_key(event)  # ... and the conversation the old one's
    # The other topics keep the mention rule, and no other chat gains anything.
    assert not adapter._should_process_message(
        _inbound(NEW, chat=forum, message_thread_id=13, is_topic_message=True))
    stranger = {"id": STRANGER, "type": "supergroup", "is_forum": True}
    assert not adapter._should_process_message(
        _inbound(STRANGER, chat=stranger, message_thread_id=12, is_topic_message=True))


def test_each_conversation_goes_on_where_it_already_runs():
    """Alice was answered in the new chat before Hermes knew it was the old one; Bob was not."""
    _adapter()

    def key(user, chat_id=NEW):
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=str(chat_id), chat_type="group", user_id=user)
        return conversation_key(source, {build_session_key(replace(source, chat_id=str(NEW), user_id="alice"))},
                                build_session_key)

    assert str(NEW) in key("alice") and key("bob") == key("bob", OLD)
    assert str(STRANGER) in key("bob", STRANGER)
    # Alice's turn in the old conversation asks her something: what she types next is the answer.
    clarify_gateway.register("q1", key("alice", OLD), "Which one?", None)
    try:
        assert key("alice") == key("alice", OLD)
    finally:
        clarify_gateway.clear_session(key("alice", OLD))
    assert str(NEW) in key("alice")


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


def test_resume_knows_the_chat_by_both_ids():
    _adapter()
    old, new, other = (SessionSource(platform=Platform.TELEGRAM, chat_id=str(c), chat_type="group", user_id="5")
                       for c in (OLD, NEW, STRANGER))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    assert runner._same_origin_chat(new, old) and not runner._same_origin_chat(other, old)


@pytest.mark.parametrize("target", [OLD, NEW])
@pytest.mark.parametrize("in_index", [False, True])
def test_a_sent_message_is_saved_in_its_own_members_conversation(target, in_index, monkeypatch, tmp_path):
    """Alice still talks under the old id, Bob is alone under the new one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _adapter()
    index = tmp_path / "sessions.json"
    monkeypatch.setattr(mirror, "_SESSIONS_INDEX", index)
    rows = [("alice", OLD), ("bob", NEW)]
    if in_index:
        index.write_text(json.dumps({user: {"session_id": user, "origin": {
            "platform": "telegram", "chat_id": str(chat), "user_id": user}} for user, chat in rows}), encoding="utf-8")
    else:
        for user, chat in rows:
            seed_session(storage_handle(tmp_path / "home"), user, "telegram", user_id=user,
                         session_key=f"agent:main:telegram:group:{chat}:{user}", chat_id=str(chat), chat_type="group")
    find = partial(mirror._find_session_id, "telegram", str(target))
    assert (find(user_id="alice"), find(user_id="bob")) == ("alice", "bob")
    # Two members and no match: refused, as in a chat with one id.
    assert find(user_id="carol") is None and find() is None


@contextlib.asynccontextmanager
async def _connected():
    """An adapter on a real PTB bot whose group can move."""
    st = MovingGroupStandin()
    st.start()
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token=st.token, extra={}))
    request, _updates = build_ptb_requests(HTTPXRequest, fallback_ips=[], proxy_url=None)
    adapter._bot = Bot(st.token, base_url=st.api_base, request=request)
    await adapter._bot.initialize()
    try:
        yield st, adapter
    finally:
        await adapter._bot.shutdown()
        st.stop()


@pytest.mark.asyncio
async def test_a_code_card_left_in_the_old_chat_still_takes_its_code():
    """Telegram shows a reply to a message from before the move as one to another chat, without an id."""
    async with _connected() as (st, adapter):
        got = []
        await adapter.send_vault_code_prompt(str(OLD), "login.example.com", "", user_id="5",
                                             submit=lambda code: not got.append(code), timeout_s=60)
        st.upgrade()
        learn_chat_migration(_update(OLD, migrate_to_chat_id=NEW))

        def reply(user, text):
            return Update.de_json({"update_id": 2, "message": {
                "message_id": 9, "date": 1800000000, "chat": SUPERGROUP, "text": text,
                "from": {"id": user, "is_bot": False, "first_name": "H"},
                "external_reply": {"origin": {"type": "user", "date": 1800000000, "sender_user": st._bot_user()}}}}, None).message

        assert not await adapter.consume_vault_code_reply(reply(6, "not mine"))
        assert await adapter.consume_vault_code_reply(reply(5, "954145")) and got == ["954145"]
        assert not st.touched_posts()


@pytest.mark.asyncio
@pytest.mark.parametrize("known_first", [True, False])
async def test_a_message_id_is_only_used_in_the_chat_it_came_from(known_first):
    """The new chat has another member's post under the number of our old message."""
    async with _connected() as (st, adapter):
        before = await adapter.send(str(OLD), "bubble")
        st.upgrade()
        if known_first:
            learn_chat_migration(_update(OLD, migrate_to_chat_id=NEW))
        assert not (await adapter.edit_message(str(OLD), before.message_id, "changed", finalize=True)).success
        assert not await adapter.delete_message(str(OLD), before.message_id)
        assert not await adapter._set_reaction(str(OLD), before.message_id, "x")
        for call in (adapter._bot.copy_message, adapter._bot.forward_message):
            with pytest.raises(TelegramError):
                await call(chat_id=OLD, from_chat_id=OLD, message_id=int(before.message_id))
        with pytest.raises(TelegramError):
            await adapter._bot.pin_chat_message(chat_id=OLD, message_id=int(before.message_id))
        answer = await adapter.send(str(OLD), "answer", reply_to=before.message_id)
        assert answer.success and [v.text for v in st.visible(NEW)] == ["member post 1", "answer"]
        # Callers copy ids with str() and still name the old chat: our own new message stays reachable.
        assert (await adapter.edit_message(str(OLD), str(answer.message_id), "answer, done", finalize=True)).success
        assert [v.text for v in st.visible(NEW)] == ["member post 1", "answer, done"]
        assert await adapter.delete_message(str(OLD), str(answer.message_id))
        assert [v.text for v in st.visible(NEW)] == ["member post 1"] and not st.touched_posts()


@pytest.mark.asyncio
async def test_a_long_final_reply_keeps_its_beginning_when_the_preview_stayed_behind():
    """Rich messages raise the stream's length limit, so a final that cannot go out as one is split by the edit."""
    async with _connected() as (st, adapter):
        adapter._rich_messages_enabled = True
        consumer = GatewayStreamConsumer(adapter, str(OLD), StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1))
        run = asyncio.create_task(consumer.run())
        consumer.on_delta("the beginning ")
        await async_wait_until(lambda: st.visible(OLD), what="the preview")
        consumer.cfg.edit_interval, consumer.cfg.buffer_threshold = 600, 10**6  # the next edit is the final one
        st.upgrade()
        rest = "and more words " * 400 + "the end"
        consumer.on_delta(rest)
        consumer.finish()
        await run
        shown = "".join(v.text for v in st.visible(NEW)).replace("member post 1", "")
        assert "".join(shown.split()) == "".join(f"the beginning {rest}".split())
        assert not st.touched_posts()


def test_two_processes_saving_different_groups_keep_both():
    code = ("import sys; from gateway.telegram_identity import remember_migration\n"
            "print('ready', flush=True); sys.stdin.readline()\n"
            "for n in range(40): remember_migration(-int(sys.argv[1]) - n, -1002000000000 - int(sys.argv[1]) - n)")
    procs = [subprocess.Popen([sys.executable, "-c", code, start], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True) for start in ("1000", "2000")]
    for proc in procs:
        assert proc.stdout.readline() == "ready\n"
    for proc in procs:
        proc.stdin.write("go\n")
        proc.stdin.flush()
    for proc in procs:
        proc.communicate()
    assert len(migrated_chats()) == 80


def test_channel_prompt_keeps_its_published_keywords():
    extra = {"channel_prompts": {"parent": "from parent"}}
    assert resolve_channel_prompt(extra, channel_id="thread", parent_id="parent") == "from parent"


@pytest.mark.asyncio
async def test_a_tap_on_a_prompt_sent_through_the_old_id_is_accepted():
    prompt = ClarifyPrompt.from_sent("session", SimpleNamespace(chat_id=NEW, message_id=7))
    assert await tap_matches_prompt(_update(NEW, tap=True).callback_query, "x", prompt, "denied")
