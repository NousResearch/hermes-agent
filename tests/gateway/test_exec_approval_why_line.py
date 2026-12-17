"""Messaging approval prompts say which policy asked (the gate's ``why`` line), inside the card's budgets.

The line rides as the tail of the flagged reason, so each adapter's reason budget, card cap and markup
escaping apply to it, and a cut takes the line before the reason it explains.
"""

import asyncio
from types import SimpleNamespace

import pytest

from gateway.run_turn_runner import TurnRunner

_FAKE_GHP = "ghp_" + "X" * 36
_WHY = ("Asked because approvals are set to Manual and no saved approval for this chat or profile covers this. "
        "This profile's saved rule `chmod 777 <b>build*` does not match this exact command.")


def test_card_and_text_prompt_carry_the_redacted_why_line_after_the_reason():
    async def exercise():
        for card_success in (True, False):
            sent = []

            class Adapter:
                def pause_typing_for_chat(self, chat_id):
                    pass

                async def send_exec_approval(self, **kwargs):
                    sent.append(kwargs["description"])
                    return SimpleNamespace(success=card_success, error=None)

                async def send(self, chat_id, text, **kwargs):
                    sent.append(text)
                    return SimpleNamespace(success=True)

            ctx = SimpleNamespace(_status_adapter=Adapter(), _status_chat_id="fixture",
                                  _status_thread_metadata=None, session_key="why-fixture",
                                  _loop_for_step=asyncio.get_running_loop(), stream_consumer_holder=[None])
            approval = {"command": "chmod 777 build", "description": "world-writable permissions",
                        "why": _WHY + " token " + _FAKE_GHP}
            await asyncio.to_thread(TurnRunner(SimpleNamespace(), ctx)._approval_notify_sync, approval)
            assert len(sent) == (1 if card_success else 2)
            for text in sent:
                assert _FAKE_GHP not in text
                assert text.index("world-writable permissions") < text.index("Asked because approvals are set to Manual")
            assert approval["why"].endswith(_FAKE_GHP)  # the payload itself is not rewritten

    asyncio.run(exercise())


def _adapter(name):
    if name == "telegram":
        from plugins.platforms.telegram.adapter import TelegramAdapter
        return TelegramAdapter.__new__(TelegramAdapter)
    if name == "discord":
        from plugins.platforms.discord.adapter import DiscordAdapter
        adapter = DiscordAdapter.__new__(DiscordAdapter)
        adapter._approval_mention_content = lambda: ""
        return adapter
    from plugins.platforms.slack.adapter import SlackAdapter
    return SlackAdapter.__new__(SlackAdapter)


@pytest.mark.parametrize("name, cap", [("telegram", 4096), ("discord", 2000), ("slack", 3000)])
@pytest.mark.parametrize("command", ["chmod 777 build", "chmod 777 " + "b" * 6000], ids=["short", "cut"])
def test_why_line_is_escaped_and_gives_way_inside_the_card_cap(name, cap, command):
    from gateway.platforms.base_exec_approval import render_exec_approval

    adapter = _adapter(name)
    description = "world-writable permissions\n" + _WHY * 4  # longer than every adapter's reason budget
    text, _ = render_exec_approval(adapter, command, description, False, True)
    assert adapter.message_len_fn(text) <= cap
    assert "world-writable permissions" in text and "Asked because approvals are set to Manual" in text
    assert "it will NOT run" in text  # the deadline line survives the cut
    assert _WHY * 4 not in text  # the reason budget cut the tail, not the flagged reason
    if name == "telegram":
        assert "<b>build*" not in text and "&lt;b&gt;build*" in text
