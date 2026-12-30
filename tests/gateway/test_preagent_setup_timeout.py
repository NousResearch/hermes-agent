"""Pre-agent setup bound and PENDING busy-ack (#138358 complementary).

A turn wedged in session-resolve / turn-prepare / agent:start hooks never reaches
the inactivity watchdog. Follow-ups against a PENDING sentinel were queued with
no user-visible notice.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL
from gateway.session import SessionSource


KEY = "agent:main:telegram:dm:138358-preagent"


def _source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="138358",
        chat_type="dm",
        user_id="user-138358",
        user_name="reporter",
    )


def _event(text: str = "hello after cron") -> MessageEvent:
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=_source(), message_id="m1")


def _bare_runner() -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    return runner


@pytest.mark.asyncio
async def test_preagent_timeout_zero_does_not_bound_setup(monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0")
    runner = _bare_runner()
    seen = asyncio.Event()

    async def _quick(*_args, **_kwargs):
        seen.set()

    runner._hmwa_resolve_session = _quick
    result = await GatewayRunner._handle_message_with_agent(
        runner, _event(), _source(), KEY, 1,
    )
    assert seen.is_set()
    assert result is None


@pytest.mark.asyncio
async def test_pending_followup_acks_after_stall_timeout(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "60")
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
    runner = _bare_runner()
    runner._draining = False
    runner._hm_busy_slash_or_photo = AsyncMock(return_value=(False, None))
    runner._effective_busy_input_mode = lambda _source: "interrupt"
    runner._hm_busy_telegram_grace_queue = lambda *_args, **_kwargs: False
    runner._hm_merge_pending_for_source = lambda *_args, **_kwargs: None
    runner._peek_session_state = lambda _key: SimpleNamespace(
        turn=SimpleNamespace(
            agent=_AGENT_PENDING_SENTINEL,
            started_ts=time.time() - 400,
            busy_ack_ts=0.0,
        ),
    )
    runner._session_state = runner._peek_session_state

    result = await GatewayRunner._hm_handle_running_session_message(
        runner, _event("later"), _source(), KEY,
    )
    assert "Still starting this turn" in result
    assert "6 min" in result
    assert "queued" in result.lower()
    # /stop discards the queued follow-ups too (_hm_stop_owner_turn): the ack must say so, like
    # the running-turn ack's "use /stop to cancel everything".
    assert "/stop to cancel it and everything queued" in result


@pytest.mark.asyncio
async def test_fresh_pending_followup_stays_silent(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "300")
    runner = _bare_runner()
    runner._draining = False
    runner._hm_busy_slash_or_photo = AsyncMock(return_value=(False, None))
    runner._effective_busy_input_mode = lambda _source: "interrupt"
    runner._hm_busy_telegram_grace_queue = lambda *_args, **_kwargs: False
    merged = []
    runner._hm_merge_pending_for_source = lambda *_args, **_kwargs: merged.append(True)
    runner._peek_session_state = lambda _key: SimpleNamespace(
        turn=SimpleNamespace(
            agent=_AGENT_PENDING_SENTINEL,
            started_ts=time.time() - 5,
            busy_ack_ts=0.0,
        ),
    )
    runner._session_state = runner._peek_session_state

    result = await GatewayRunner._hm_handle_running_session_message(
        runner, _event("later"), _source(), KEY,
    )
    assert result is None
    assert merged == [True]


@pytest.mark.asyncio
async def test_setup_timeout_sends_no_notice_to_a_bot_peer(monkeypatch):
    """A known bot would read the notice as a new request and restart the exchange."""
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0.05")
    runner = _bare_runner()

    async def _hang(*_args, **_kwargs):
        await asyncio.Event().wait()

    runner._hmwa_resolve_session = _hang
    bot = SessionSource(platform=Platform.TELEGRAM, chat_id="138358", chat_type="dm",
                        user_id="bot-1", user_name="peer", is_bot=True)
    result = await GatewayRunner._handle_message_with_agent(runner, _event(), bot, KEY, 1)
    assert result is None


def _stalled_setup_runner(monkeypatch, tmp_path, display):
    """A runner whose turn has been in setup for 400 s, reading *display* from a real config.yaml."""
    import gateway.run as gateway_run
    import hermes_yaml as yaml

    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "60")
    monkeypatch.delenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", raising=False)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"display": display}))
    runner = _bare_runner()
    turn = SimpleNamespace(agent=_AGENT_PENDING_SENTINEL, started_ts=time.time() - 400, busy_ack_ts=0.0)
    runner._peek_session_state = lambda _key: SimpleNamespace(turn=turn)
    return runner, turn


def _source_on(platform: Platform) -> SessionSource:
    return SessionSource(platform=platform, chat_id="c1", chat_type="dm", user_id="u1")


@pytest.mark.parametrize("display, email_acked, telegram_acked", [
    ({"platforms": {"email": {"busy_ack_enabled": False}}}, False, True),
    ({"busy_ack_enabled": False, "platforms": {"telegram": {"busy_ack_enabled": True}}}, False, True),
    ({"busy_ack_enabled": False}, False, False),
    ({}, True, True),
], ids=["platform_off", "platform_beats_global", "global_off", "default"])
def test_pending_setup_notice_honors_busy_ack_setting(monkeypatch, tmp_path, display, email_acked, telegram_acked):
    """The stalled-setup notice is a busy ack too: ``busy_ack_enabled`` hides it like the running-turn
    acks, and a hidden notice leaves the debounce window unstarted."""
    from gateway.run_turn_setup_guard import pending_setup_busy_notice

    for platform, acked in ((Platform.EMAIL, email_acked), (Platform.TELEGRAM, telegram_acked)):
        runner, turn = _stalled_setup_runner(monkeypatch, tmp_path, display)
        notice = pending_setup_busy_notice(runner, KEY, _source_on(platform))
        assert (notice is not None) is acked, platform
        assert (turn.busy_ack_ts > 0) is acked, platform


@pytest.mark.parametrize("env_value, acked", [("true", True), ("false", False)])
def test_pending_setup_notice_env_override_wins(monkeypatch, tmp_path, env_value, acked):
    from gateway.run_turn_setup_guard import pending_setup_busy_notice

    runner, _turn = _stalled_setup_runner(
        monkeypatch, tmp_path, {"platforms": {"email": {"busy_ack_enabled": not acked}}})
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", env_value)
    notice = pending_setup_busy_notice(runner, KEY, _source_on(Platform.EMAIL))
    assert (notice is not None) is acked


def test_pending_setup_notice_reads_the_source_profiles_config(monkeypatch, tmp_path):
    """Multiplexed: the routed profile's own value decides, not the launch profile's."""
    from gateway.run_turn_setup_guard import pending_setup_busy_notice

    runner, _turn = _stalled_setup_runner(monkeypatch, tmp_path, {})
    routed = tmp_path / "routed"
    routed.mkdir()
    (routed / "config.yaml").write_text("display:\n  platforms:\n    email:\n      busy_ack_enabled: false\n")
    runner.config = SimpleNamespace(multiplex_profiles=True)
    runner._resolve_profile_home_for_source = lambda _source: routed
    assert pending_setup_busy_notice(runner, KEY, _source_on(Platform.EMAIL)) is None
    assert pending_setup_busy_notice(runner, KEY, _source_on(Platform.TELEGRAM)) is not None
