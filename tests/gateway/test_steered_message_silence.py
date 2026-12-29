"""A message steered into a running turn keeps its own claim to a reply: a person's message is never
swallowed by a silent wake, and chatter not addressed to the bot may still be answered with silence."""

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.response_filters import display_kind_for_event, silence_allowed
from gateway.session import SessionSource
from tests.gateway.test_queued_followup_processing_hooks import HookRecordingAdapter, _install_fake_agent, _make_runner

KEY = "agent:main:telegram:group:-100"


def _event(text, *, bot=False, **kwargs):
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="1", is_bot=bot)
    return MessageEvent(text=text, source=source, message_id=text, **kwargs)


@pytest.mark.parametrize(("wake", "steer", "silent"), [
    (True, None, True),
    (True, _event("did it pass?"), False),
    (True, _event("@bot did it pass?", reply_expected=True), False),
    (True, _event("see you at noon", reply_expected=False), True),
    (True, _event("bot chatter", bot=True), True),
    (False, _event("see you at noon", reply_expected=False), False),
], ids=["wake-alone", "person-dm", "person-mention", "unaddressed", "bot-peer", "person-turn"])
def test_a_wake_a_person_joined_may_not_end_in_silence(wake, steer, silent):
    runner = _make_runner(HookRecordingAdapter())
    opener = _event("[build finished]" if wake else "hello", internal=wake)
    runner._session_state(KEY).turn.event = opener
    if steer is not None:
        runner._fold_into_running_turn(None, KEY, steer)
    assert silence_allowed(display_kind_for_event(opener), opener.reply_expected) is silent


@pytest.mark.asyncio
@pytest.mark.parametrize(("flags", "joins", "expected"), [
    ((False,), None, False), ((None,), None, None), ((False, True), None, None),
    ((False,), _event("@bot and you?", reply_expected=True), True),
    ((False,), _event("more chatter", reply_expected=False), False),
], ids=["chatter", "unknown", "one-addressed", "addressed-joins-it", "chatter-joins-it"])
async def test_a_leftover_steer_keeps_whether_it_was_addressed(monkeypatch, tmp_path, flags, joins, expected):
    """The steer outlives the turn as plain text and runs as the next turn (#147041), which *joins* may join."""
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)

    class Agent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **_kw):
            if message.endswith("late words"):
                if joins is not None:
                    runner._fold_into_running_turn(runner._session_state(KEY).turn.agent, KEY, joins)
                return {"final_response": "[SILENT]", "messages": [], "api_calls": 1}
            turn = runner._session_state(KEY).turn
            for flag in flags:
                ctx.absorb_steer(_event("late words", reply_expected=flag), turn.running_event())
            return {"final_response": "ok", "messages": [], "api_calls": 1, "pending_steer": "late words"}

    _install_fake_agent(monkeypatch, tmp_path, Agent)
    ctx = None
    start = runner._run_agent_start_turn_worker

    def capture(turn_ctx, run_sync):
        nonlocal ctx
        ctx = turn_ctx
        return start(turn_ctx, run_sync)

    monkeypatch.setattr(runner, "_run_agent_start_turn_worker", capture)
    result = await runner._run_agent(message="plan please", context_prompt="", history=[],
                                     source=_event("x").source, session_id="s1", session_key=KEY)
    assert result["final_response"] == "[SILENT]"
    assert result["queued_terminal_reply_expected"] is expected
