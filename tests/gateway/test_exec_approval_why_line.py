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


def test_why_line_is_left_out_of_a_line_prompt_before_it_costs_approve():
    """Real LINE adapter: a command that fits beside every choice stays approvable with a typed yes;
    the optional why line is dropped instead of turning the prompt Deny-only."""
    from approval import gate as approval
    from approval.gateway_wait import _ApprovalEntry
    from gateway.platforms.base_exec_approval import with_why
    from gateway.run_turn_runner_approval_text import _text_prompt
    from tests.gateway.test_exec_approval_cutting_text_prompt import SESSION, _line
    from tests.gateway.test_plaintext_approval_routing import _make_event, _make_runner

    adapter, wire = _line()
    adapter.pause_typing_for_chat = lambda _c: None
    command, reason = "chmod 777 public-build " + "x" * 3660, "world-writable permissions"
    assert not _text_prompt(adapter, "chat", command, reason, "/")[1]  # fits with every choice alone
    assert _text_prompt(adapter, "chat", command, with_why(reason, _WHY), "/")[1]  # not beside the why line
    entry = _ApprovalEntry({"request_id": "r1", "command": command})
    with approval._lock:
        approval._gateway_queues[SESSION] = [entry]
    loop = asyncio.new_event_loop()
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(_status_adapter=adapter, _status_chat_id="chat", session_key=SESSION,
                                _status_thread_metadata=None, _run_still_current=lambda: True)
    turn._schedule = lambda coro, _m: SimpleNamespace(result=lambda timeout=None: loop.run_until_complete(coro))
    turn._close_native_stream_boundary = lambda *_a, **_k: True
    try:
        turn._render_approval_sync({"command": command, "description": reason, "request_id": "r1", "why": _WHY})
        delivered = wire[-1]
        assert command in delivered and "/approve" in delivered and "Asked because" not in delivered
        assert not getattr(entry, "text_deny_only", False)
        runner, _chat = _make_runner()
        runner._session_key_for_source = lambda source: SESSION
        asyncio.run(runner._handle_active_session_busy_message(_make_event("yes"), SESSION))
        assert entry.event.is_set() and entry.result == "once"
    finally:
        loop.close()
        with approval._lock:
            approval._gateway_queues.clear()


def test_command_echo_cannot_mask_a_clipped_policy_line():
    from gateway.platforms.base_exec_approval import card_reason_with_why, with_why

    adapter = _adapter("telegram")
    adapter._EA_REASON_BUDGET = 300
    reason = "x" * 295
    command = with_why(reason, _WHY)
    assert card_reason_with_why(adapter, command, reason, _WHY, False) == reason


@pytest.mark.parametrize("name", ["telegram", "discord", "slack"])
def test_card_keeps_why_only_while_the_whole_command_still_shows(name):
    from gateway.platforms.base_exec_approval import card_reason_with_why, render_exec_approval

    adapter, reason = _adapter(name), "world-writable permissions"
    assert card_reason_with_why(adapter, "chmod 777 build", reason, _WHY, False).endswith(_WHY)
    command = "chmod 777 " + "b" * 400
    while not render_exec_approval(adapter, command + "b", reason, False, True)[1]:
        command += "b"  # longest command the card shows whole without the why line
    assert render_exec_approval(adapter, command, reason + "\n" + _WHY, False, True)[1]
    shown = card_reason_with_why(adapter, command, reason, _WHY, False)
    assert shown == reason and not render_exec_approval(adapter, command, shown, False, True)[1]
