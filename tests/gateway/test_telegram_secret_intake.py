"""A Telegram turn hands a Portal secret intake to its author through Portal's Mini App.

Private chat: one ``web_app`` button opening the intent link (``surface=telegram``) inside Telegram; no
chat message carries the secret and nothing uses ``ForceReply``. Group: never a ``web_app`` button or a
link in the group; the author gets the card by DM, or (if Telegram forbids the DM) through an author-only
``/start si_<id>`` handoff. Portal's page stores the value itself; Hermes learns the outcome from
Portal's status read. Canary checks: the value never crosses the bot, the token never reaches a group or
a log line.
"""
import asyncio
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run  # import-time probes run before the per-test home I/O guard
from gateway import session_portal_secret_intake as intake
from gateway.config import Platform, PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.gateway._portal_intake_fake import FakePortal, trust_portal
from tests.waiting import wait_until

AUTHOR, OTHER, GROUP = 111, 222, -100777
VALUE = "sk-tg-CANARY-82b7f1"


@pytest.fixture(autouse=True)
def _keyboard_types(monkeypatch):
    """Record-only stand-ins for PTB's keyboard types when the gateway conftest mocks ``telegram``
    (the real classes expose the same ``inline_keyboard`` / ``url`` / ``web_app.url`` fields)."""
    import sys
    tg = sys.modules.get("telegram")
    if tg is None or hasattr(tg, "__file__"):
        return

    class WebAppInfo:
        def __init__(self, url):
            self.url = url

    class InlineKeyboardButton:
        def __init__(self, text, url=None, web_app=None, callback_data=None):
            self.text, self.url, self.web_app, self.callback_data = text, url, web_app, callback_data

        def __repr__(self):
            return f"InlineKeyboardButton({self.text!r}, url={self.url!r}, web_app={getattr(self.web_app, 'url', None)!r})"

    class InlineKeyboardMarkup:
        def __init__(self, inline_keyboard):
            self.inline_keyboard = inline_keyboard

        def __repr__(self):
            return f"InlineKeyboardMarkup({self.inline_keyboard!r})"

    for name, value in (("WebAppInfo", WebAppInfo), ("InlineKeyboardButton", InlineKeyboardButton),
                        ("InlineKeyboardMarkup", InlineKeyboardMarkup)):
        monkeypatch.setattr(tg, name, value)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.fixture
def portal(monkeypatch):
    monkeypatch.setattr(intake, "STATUS_POLL_S", 0.2)
    p = FakePortal()
    trust_portal(monkeypatch, p)
    yield p
    p.close()


def _adapter(dm_forbidden=False):
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="t", extra={"allow_from": [str(AUTHOR), str(OTHER)]}))
    counter = iter(range(700, 800))
    forbid = {"dm": dm_forbidden}  # flips once the author starts the bot (their /start)

    async def send_message(**kwargs):
        if forbid["dm"] and kwargs.get("chat_id") == AUTHOR:
            raise RuntimeError("Forbidden: bot can't initiate conversation with a user")
        return SimpleNamespace(message_id=next(counter), chat_id=kwargs.get("chat_id"), message_thread_id=None)

    adapter._bot = MagicMock(send_message=AsyncMock(side_effect=send_message), edit_message_text=AsyncMock(),
                             delete_message=AsyncMock(), username="HermesBot",
                             allow_dm=lambda: forbid.update(dm=False))
    adapter._message_handler = AsyncMock()
    return adapter


def _turn(loop, adapter, chat_id):
    ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform.TELEGRAM, user_id=str(AUTHOR)), _status_adapter=adapter,
                          _status_chat_id=str(chat_id), _status_thread_metadata={}, session_key=f"telegram:{chat_id}")
    return SimpleNamespace(_ctx=ctx, _approval_owner=None,
                           _schedule=lambda coro, _msg: asyncio.run_coroutine_threadsafe(coro, loop))


def _start(loop, adapter, chat_id, payload, out, agent=None):
    def run():
        with intake.portal_secret_intake_scope(_turn(loop, adapter, chat_id), agent or SimpleNamespace(_interrupt_requested=False)):
            out.update(intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY", purpose="Model access"))
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker


def _sends(adapter):
    return [call.kwargs for call in adapter._bot.send_message.await_args_list]


def _web_app_url(kwargs):
    markup = kwargs.get("reply_markup")
    if markup is None:
        return None
    button = markup.inline_keyboard[0][0]
    return button.web_app.url if button.web_app is not None else None


def _edits(adapter):
    return [call.kwargs for call in adapter._bot.edit_message_text.await_args_list]


def _open_card(adapter, intent_id):
    wait_until(lambda: adapter._secret_intake_open_cards().get(intent_id), what="tracked mini app card")
    (card,) = adapter._secret_intake_open_cards()[intent_id]
    return card


def _assert_retired_now(adapter, card, chat_id, notice):
    """The card lost its web_app button as soon as the wait settled, not when the 180 s timer fires."""
    wait_until(lambda: adapter._bot.edit_message_text.await_count, what="card retired on settlement")
    (edit,) = _edits(adapter)
    assert (int(edit["chat_id"]), edit["message_id"]) == (chat_id, card.message_id)
    assert notice in edit["text"] and "reply_markup" not in edit
    assert card.fallback.cancelled() and not adapter._secret_intake_open_cards()


def _assert_no_web_app_or_token_in_groups(adapter, token):
    for kwargs in _sends(adapter):
        if int(kwargs["chat_id"]) < 0:
            assert _web_app_url(kwargs) is None
            assert token not in repr(kwargs) and "#intake=" not in repr(kwargs)


def test_private_chat_opens_the_mini_app_and_the_value_never_crosses_the_bot(loop, portal, caplog):
    caplog.set_level(logging.DEBUG)
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    out = {}
    worker = _start(loop, adapter, AUTHOR, payload, out)
    wait_until(lambda: adapter._bot.send_message.await_count, what="mini app card")
    (card,) = _sends(adapter)
    assert int(card["chat_id"]) == AUTHOR
    assert _web_app_url(card) == payload["url"] and "?surface=telegram" in payload["url"]
    assert "ForceReply" not in repr(card) and "OPENAI_API_KEY" in card["text"] and intent.token not in card["text"]
    # PTB logs Bot API parameters at DEBUG: the link's token must not reach agent.log.
    logging.getLogger("telegram.Bot").debug("Calling Bot API endpoint `sendMessage` with parameters `%s`", card)
    open_card = _open_card(adapter, intent.intent_id)
    assert intake.INTAKE_TIMEOUT_S == 180 and not open_card.fallback.cancelled()
    portal.store_out_of_band(intent, VALUE)  # what Portal's Mini App does; Hermes never sees the value
    worker.join(10)
    assert out["status"] == "stored" and out["stored_version"] == intent.stored_version
    _assert_retired_now(adapter, open_card, AUTHOR, f"Stored securely (v{intent.stored_version})")
    assert VALUE not in repr(adapter._bot.mock_calls) and VALUE not in caplog.text
    assert intent.token not in caplog.text and intent.token not in repr(out)


def test_group_turn_dms_the_author_and_tells_the_group_only_that(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    out = {}
    worker = _start(loop, adapter, GROUP, payload, out)
    wait_until(lambda: adapter._bot.send_message.await_count >= 2, what="dm + group notice")
    dm, notice = _sends(adapter)[:2]
    assert int(dm["chat_id"]) == AUTHOR and _web_app_url(dm) == payload["url"]
    assert int(notice["chat_id"]) == GROUP and "private message" in notice["text"]
    _assert_no_web_app_or_token_in_groups(adapter, intent.token)
    open_card = _open_card(adapter, intent.intent_id)
    portal.store_out_of_band(intent, VALUE)
    worker.join(10)
    assert out["stored"] is True
    _assert_retired_now(adapter, open_card, AUTHOR, f"Stored securely (v{intent.stored_version})")  # the DM, not the group


def test_group_without_a_dm_hands_off_through_an_author_only_start(loop, portal):
    adapter = _adapter(dm_forbidden=True)
    intent, payload = portal.mint(surface="telegram")
    out = {}
    worker = _start(loop, adapter, GROUP, payload, out)
    wait_until(lambda: any(int(k["chat_id"]) == GROUP for k in _sends(adapter)), what="group handoff")
    group = next(k for k in _sends(adapter) if int(k["chat_id"]) == GROUP)
    button = group["reply_markup"].inline_keyboard[0][0]
    assert button.web_app is None and button.url.startswith("https://t.me/hermesbot?start=si_")
    correlation = button.url.rsplit("si_", 1)[1]
    assert correlation not in (intent.token, intent.intent_id)
    _assert_no_web_app_or_token_in_groups(adapter, intent.token)

    def start(user, chat_type="private", chat=None):
        msg = SimpleNamespace(text=f"/start si_{correlation}", chat_id=chat or user,
                              chat=SimpleNamespace(type=chat_type), from_user=SimpleNamespace(id=user), message_id=5)
        return asyncio.run_coroutine_threadsafe(adapter.consume_secret_intake_start(msg), loop).result(5)

    before = adapter._bot.send_message.await_count
    assert start(OTHER) is True  # someone else's /start: refused, and still never a turn
    refused = _sends(adapter)[before]
    assert int(refused["chat_id"]) == OTHER and _web_app_url(refused) is None and "Only the person" in refused["text"]
    assert start(AUTHOR, chat_type="group", chat=GROUP) is True  # not in the group either
    assert all(_web_app_url(k) is None for k in _sends(adapter)[before:])
    adapter._bot.allow_dm()  # the author's own /start opens the private chat
    assert start(AUTHOR) is True
    card = _sends(adapter)[-1]
    assert int(card["chat_id"]) == AUTHOR and _web_app_url(card) == payload["url"]
    assert start(AUTHOR) is True and _web_app_url(_sends(adapter)[-1]) is None  # replay: ended
    open_card = _open_card(adapter, intent.intent_id)
    portal.store_out_of_band(intent, VALUE)
    worker.join(10)
    assert out["stored"] is True and adapter._message_handler.await_count == 0
    _assert_retired_now(adapter, open_card, AUTHOR, f"Stored securely (v{intent.stored_version})")


def test_stop_retires_the_card_and_ends_the_start_handoff_at_once(loop, portal):
    adapter = _adapter(dm_forbidden=True)
    _intent, payload = portal.mint(surface="telegram")
    agent = SimpleNamespace(_interrupt_requested=False)
    out = {}
    worker = _start(loop, adapter, GROUP, payload, out, agent)
    wait_until(lambda: any(int(k["chat_id"]) == GROUP for k in _sends(adapter)), what="group handoff")
    button = next(k for k in _sends(adapter) if int(k["chat_id"]) == GROUP)["reply_markup"].inline_keyboard[0][0]
    agent._interrupt_requested = True  # /stop
    worker.join(10)
    assert out["status"] == "cancelled"
    wait_until(lambda: not adapter._secret_intake_starts(), what="handoff ended on settlement")
    msg = SimpleNamespace(text=f"/start {button.url.rsplit('start=', 1)[1]}", chat_id=AUTHOR,
                          chat=SimpleNamespace(type="private"), from_user=SimpleNamespace(id=AUTHOR), message_id=6)
    assert asyncio.run_coroutine_threadsafe(adapter.consume_secret_intake_start(msg), loop).result(5) is True
    assert _web_app_url(_sends(adapter)[-1]) is None and "ended" in _sends(adapter)[-1]["text"]


def test_stop_in_a_private_chat_retires_the_card_with_ended(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    agent = SimpleNamespace(_interrupt_requested=False)
    out = {}
    worker = _start(loop, adapter, AUTHOR, payload, out, agent)
    open_card = _open_card(adapter, intent.intent_id)
    agent._interrupt_requested = True
    worker.join(10)
    assert out["status"] == "cancelled"
    _assert_retired_now(adapter, open_card, AUTHOR, "This secret request has ended")


def test_a_card_sent_after_settlement_retires_right_away(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    request = intake.IntakeRequest(link=intake.parse_portal_intake_url(payload["url"]), env_name="OPENAI_API_KEY")
    asyncio.run_coroutine_threadsafe(adapter.settle_portal_secret_intake(
        request, {"status": "stored", "stored_version": 9}), loop).result(5)
    asyncio.run_coroutine_threadsafe(adapter._send_intake_web_app(str(AUTHOR), request, 180, metadata=None),
                                     loop).result(5)
    assert "Stored securely (v9)" in _edits(adapter)[-1]["text"] and not adapter._secret_intake_open_cards()
    assert intent.intent_id in adapter._secret_intake_settled()


def test_start_handoff_is_never_a_turn_through_the_command_handler(loop):
    adapter = _adapter()
    msg = SimpleNamespace(message_id=9, text="/start si_unknownxx", caption=None, entities=[], caption_entities=[],
                          message_thread_id=None, is_topic_message=False, chat_id=AUTHOR,
                          chat=SimpleNamespace(id=AUTHOR, type="private", title=None, is_forum=False),
                          from_user=SimpleNamespace(id=AUTHOR, full_name="u", first_name="u", is_bot=False),
                          reply_to_message=None, date=None, media_group_id=None)
    update = SimpleNamespace(update_id=9, message=msg, effective_message=msg)
    asyncio.run_coroutine_threadsafe(adapter._handle_command(update, None), loop).result(5)
    adapter._message_handler.assert_not_awaited()
    assert "ended" in _sends(adapter)[-1]["text"]


def test_a_browser_link_on_telegram_is_refused_with_the_right_surface(loop, portal):
    adapter = _adapter()
    _intent, payload = portal.mint(surface="browser")
    out = {}
    _start(loop, adapter, AUTHOR, payload, out).join(10)
    assert out["status"] == "surface_mismatch" and out["expected_surface"] == "telegram"
    adapter._bot.send_message.assert_not_awaited()


def test_the_lifetime_fallback_still_closes_an_unsettled_card(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    request = intake.IntakeRequest(link=intake.parse_portal_intake_url(payload["url"]), env_name="OPENAI_API_KEY")
    asyncio.run_coroutine_threadsafe(adapter._send_intake_web_app(str(AUTHOR), request, 0.2, metadata=None),
                                     loop).result(5)
    portal.store_out_of_band(intent, VALUE)
    wait_until(lambda: adapter._bot.edit_message_text.await_count, what="fallback close")
    assert f"Stored securely (v{intent.stored_version})" in _edits(adapter)[-1]["text"]
    assert not adapter._secret_intake_open_cards()


def test_the_card_closes_with_portals_outcome(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="telegram")
    request = intake.IntakeRequest(link=intake.parse_portal_intake_url(payload["url"]), env_name="OPENAI_API_KEY")
    portal.store_out_of_band(intent, VALUE)
    asyncio.run_coroutine_threadsafe(adapter._close_intake_card(str(AUTHOR), 700, "card", request), loop).result(5)
    text = adapter._bot.edit_message_text.call_args.kwargs["text"]
    assert f"Stored securely (v{intent.stored_version})" in text and "reply_markup" not in adapter._bot.edit_message_text.call_args.kwargs
