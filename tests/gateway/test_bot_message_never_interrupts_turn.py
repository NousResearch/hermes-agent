"""A bot's follow-up waits for the running turn; a person's still interrupts it (#155764, defect 2)."""
import asyncio

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from tests.waiting import async_wait_until


class _RunningAgent:
    def __init__(self):
        self.interrupts = []

    def interrupt(self, *args):
        self.interrupts.append(args)

    def get_activity_summary(self):
        return {}


@pytest.mark.asyncio
@pytest.mark.parametrize("is_bot", [True, False])
async def test_only_a_person_interrupts_the_running_turn(tmp_path, monkeypatch, is_bot):
    from plugins.platforms.telegram.adapter import TelegramAdapter
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "111,222")
    monkeypatch.setenv("TELEGRAM_ALLOW_BOTS", "all")
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._busy_input_mode = runner._busy_text_mode = "interrupt"  # the defaults
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="test"))
    adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="busy")
    runner._wire_adapter_handlers(adapter)

    async def send(chat_id, content, **_):
        return SendResult(success=True, message_id="s")

    monkeypatch.setattr(adapter, "send", send)
    source = adapter.build_source(
        chat_id="-100", chat_type="group", user_id="222" if is_bot else "111", is_bot=is_bot)
    agent = _RunningAgent()
    turn = runner._session_state(runner._session_key_for_source(source)).turn
    turn.agent = agent
    turn.event = MessageEvent(text="long job", source=source, message_id="t0")

    def admitted():
        return [row for sid in authority.sessions
                for row in authority.persistence.admissions.list(session_id=sid, pending_only=False)]

    task = asyncio.ensure_future(runner._handle_message(
        MessageEvent(text="@hermes_bot status?", source=source, message_id="m1")))
    try:
        await async_wait_until(admitted, timeout=10, what="the follow-up admitted")
        assert bool(agent.interrupts) is not is_bot
    finally:
        task.cancel()
        runner.session_store.close_all_db_handles()
