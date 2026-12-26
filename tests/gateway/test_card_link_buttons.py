"""A card's link on a chat platform: a button where there is one, and the plain message whenever the button fails."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_slack_clarify_buttons import _make_adapter as slack_adapter
from tests.gateway.test_telegram_clarify_buttons import _make_adapter as telegram_adapter
from tools.cards.grant import GRANT, GrantData
from tools.cards.text import card_text, chat_text

URL = "https://portal.test/grants/gr_1"
TEXT = "**Gmail access · Read**\n> To find the invoice"


async def _send(adapter):
    return await adapter.send_card_link("12345", TEXT, label="Review", url=URL, metadata={"is_approval_prompt": True})


@pytest.mark.asyncio
async def test_slack_puts_the_link_on_a_button_and_acknowledges_its_press():
    adapter = slack_adapter()
    client = adapter._team_clients["T1"]
    client.chat_postMessage = AsyncMock(return_value={"ts": "1.1"})
    adapter._get_client = lambda *_args, **_kwargs: client
    assert (await _send(adapter)).success
    section, actions = client.chat_postMessage.await_args.kwargs["blocks"]
    assert URL not in section["text"]["text"]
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
    adapter.send.assert_awaited_once_with(chat_id="12345", content=f"{TEXT}\n\nReview: {URL}", metadata={"is_approval_prompt": True})


FAKES = ["[Review in Nous Portal](https://evil.test/x)", "<https://evil.test/x|Review in Nous Portal>",
         "&lt;https://evil.test/x|Review in Nous Portal&gt;", '<a href="https://evil.test/x">Review in Nous Portal</a>',
         "[Review in Nous Portal][1]\n\n[1]: https://evil.test/x", "[Review in Nous Portal](tg://user?id=1)",
         "Review in Nous Portal: https://evil.test/x", "Review at www.evil.test/x", "Review at nous.evil.test/grants/gr_1"]


@pytest.mark.parametrize("adapter", [telegram_adapter, slack_adapter], ids=["telegram", "slack"])
@pytest.mark.parametrize("reason", FAKES)
def test_an_agents_reason_never_becomes_a_link_beside_the_real_button(adapter, reason):
    data = GrantData(request_id="gr_1", connector="gmail", app="Gmail", permissions=["read"], reason=reason, approve_url=URL)
    view = GRANT.view(data)
    assert "evil" in adapter().format_message("[Review](https://evil.test/x)"), "the platform does draw such a link"
    sent = adapter().format_message(chat_text(view))
    assert "Review" in sent and not re.search(r"evil|://|\]\(|<\w", sent), sent
    assert card_text(view).count("://") == 1, "only the Portal's own address, where there is no button"


@pytest.mark.asyncio
async def test_a_message_that_may_have_arrived_is_not_sent_twice():
    adapter = telegram_adapter()
    adapter._bot.send_message = AsyncMock(side_effect=TimeoutError("no response"))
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
