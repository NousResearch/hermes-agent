"""A card's link on a chat platform: a button where there is one, and the plain message whenever the button fails."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from tests.gateway.test_slack_clarify_buttons import _make_adapter as slack_adapter
from tests.gateway.test_telegram_clarify_buttons import _make_adapter as telegram_adapter

URL = "https://portal.test/grants/gr_1"
TEXT = f"Let this agent use your Gmail?\nReview: {URL}"


async def _send(adapter):
    return await adapter.send_card_link("12345", TEXT, label="Review", url=URL, metadata={"is_approval_prompt": True})


@pytest.mark.asyncio
async def test_telegram_puts_the_link_on_a_button_that_still_rings(monkeypatch):
    module = "plugins.platforms.telegram.adapter"
    monkeypatch.setattr(f"{module}.InlineKeyboardButton", lambda text, *, url: SimpleNamespace(text=text, url=url))
    monkeypatch.setattr(f"{module}.InlineKeyboardMarkup", lambda rows: SimpleNamespace(inline_keyboard=rows))
    adapter = telegram_adapter({"notifications": "important"})
    adapter._bot.send_message = AsyncMock(return_value=MagicMock(message_id=1, chat_id=12345, message_thread_id=None))
    assert (await _send(adapter)).success
    sent = adapter._bot.send_message.await_args.kwargs
    assert "portal" in sent["text"] and not sent.get("disable_notification")
    ((button,),) = sent["reply_markup"].inline_keyboard
    assert (button.text, button.url) == ("Review", URL)


@pytest.mark.asyncio
async def test_slack_puts_the_link_on_a_button_and_acknowledges_its_press():
    adapter = slack_adapter()
    client = adapter._team_clients["T1"]
    client.chat_postMessage = AsyncMock(return_value={"ts": "1.1"})
    adapter._get_client = lambda *_args, **_kwargs: client
    assert (await _send(adapter)).success
    section, actions = client.chat_postMessage.await_args.kwargs["blocks"]
    assert URL in section["text"]["text"]
    assert (actions["elements"][0]["url"], actions["elements"][0]["text"]["text"]) == (URL, "Review")
    ack = AsyncMock()
    await adapter._handle_link_opened(ack, {}, actions["elements"][0])
    ack.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_button_the_platform_refuses_leaves_the_message_with_its_link():
    class BadRequest(Exception):
        """What python-telegram-bot raises for it, known by its name."""

    adapter = telegram_adapter()
    adapter._bot.send_message = AsyncMock(side_effect=BadRequest("BUTTON_URL_INVALID"))
    adapter.send = AsyncMock(return_value=SimpleNamespace(success=True))
    assert (await _send(adapter)).success
    adapter.send.assert_awaited_once_with(chat_id="12345", content=TEXT, metadata={"is_approval_prompt": True})


class _Flood(Exception):
    retry_after = 0


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["Message thread not found", "Retry after 0"])
async def test_telegram_retries_a_link_in_its_topic_like_any_message(monkeypatch, problem):
    from tests.gateway.test_telegram_thread_fallback import FakeBadRequest, FakeNetworkError, FakeTimedOut

    adapter = telegram_adapter()
    monkeypatch.setattr(adapter, "_telegram_error_types", lambda: (FakeNetworkError, FakeBadRequest, FakeTimedOut))
    error = _Flood(problem) if problem.startswith("Retry") else FakeBadRequest(problem)
    adapter._bot.send_message = AsyncMock(side_effect=[error, MagicMock(message_id=1, chat_id=-100123, message_thread_id=42)])
    sent = await adapter.send_card_link("-100123", TEXT, label="Review", url=URL, metadata={"thread_id": "42"})
    assert sent.success
    calls = [call.kwargs for call in adapter._bot.send_message.await_args_list]
    assert [call["message_thread_id"] for call in calls] == [42, 42]
    assert all(call.get("reply_markup") is not None for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("make, method", [(telegram_adapter, "send_message"), (slack_adapter, "chat_postMessage")])
async def test_a_message_that_may_have_arrived_is_not_sent_twice(make, method):
    adapter = make()
    client = adapter._bot if method == "send_message" else adapter._team_clients["T1"]
    setattr(client, method, AsyncMock(side_effect=TimeoutError("no response")))
    adapter._get_client = lambda *_args, **_kwargs: client
    adapter.send = AsyncMock()
    assert not (await _send(adapter)).success, "the agent is told, and shows the link itself"
    adapter.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_card_for_a_private_slack_command_is_seen_only_by_its_sender():
    from plugins.platforms.slack.adapter_slash_reply import reply_owner_bound

    adapter = slack_adapter()
    client = adapter._team_clients["T1"]
    client.chat_postMessage = AsyncMock(return_value={"ts": "1.1"})
    client.chat_postEphemeral = AsyncMock(return_value={"ok": True})
    adapter._get_client = lambda *_args, **_kwargs: client
    adapter.handle_message = AsyncMock()
    adapter._resolve_channel_name = adapter._resolve_user_name = AsyncMock(return_value="someone")
    await adapter._handle_slash_command({"command": "/queue", "text": "find my invoice", "user_id": "U1", "channel_id": "C1",
                                         "team_id": "T1", "response_url": "https://slack.invalid/reply"})
    event = adapter.handle_message.await_args.args[0]
    adapter._SLASH_URL_POSTS = 0  # the reply address is used up; what follows goes out as ephemeral messages
    with reply_owner_bound(event):
        assert (await adapter.send_card_link("C1", TEXT, label="Review", url=URL, metadata={"team_id": "T1"})).success
    client.chat_postMessage.assert_not_awaited()
    assert client.chat_postEphemeral.await_args.kwargs["user"] == "U1"


@pytest.mark.asyncio
async def test_discord_sends_the_link_as_a_button():
    from plugins.platforms.discord import adapter as discord_adapter

    adapter = discord_adapter.DiscordAdapter(PlatformConfig(enabled=True, token="test-token", extra={}))
    adapter._client = MagicMock()
    channel = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id=7)))
    adapter._resolve_channel = AsyncMock(return_value=channel)
    assert (await _send(adapter)).success
    sent = channel.send.await_args.kwargs
    assert URL in sent["content"]
    assert [button.url for button in sent["view"].children] == [URL]
