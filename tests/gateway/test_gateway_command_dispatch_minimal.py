from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, build_session_key


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_make_source(),
        message_id="m1",
        internal=True,
    )


def _session_entry() -> SessionEntry:
    return SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
    )


def _make_runner():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    adapter._pending_messages = {}
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = _session_entry()
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = MagicMock()
    runner._session_db.get_session_title.return_value = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._emit_gateway_run_progress = AsyncMock()
    runner._busy_input_mode = "interrupt"
    runner._draining = False
    runner._session_sources = {}
    runner._background_tasks = {}
    runner._background_task_counter = 0
    runner._session_model_overrides = {}
    runner._pending_model_notes = {}
    runner._service_tier = None
    runner._fast_mode_by_session = {}
    runner._goal_state_by_session = {}
    runner._goal_runs_in_progress = set()
    runner._goal_queued_by_session = set()
    runner._is_telegram_topic_root_lobby = lambda _source: False
    runner._should_send_telegram_lobby_reminder = lambda _source: False
    runner._check_slash_access = lambda _source, _command: None
    runner._release_running_agent_state = lambda key, run_generation=None: runner._running_agents.pop(key, None)
    return runner, adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("command_text", ["/queue do this next", "/q do this next"])
async def test_idle_queue_sends_payload_as_next_turn(command_text):
    runner, _adapter = _make_runner()
    captured = {}

    async def fake_handle_message_with_agent(event, source, key, generation):
        captured["text"] = event.text
        captured["command"] = event.get_command()
        captured["source"] = source
        captured["key"] = key
        captured["generation"] = generation
        return {"final_response": "", "messages": []}

    runner._handle_message_with_agent = fake_handle_message_with_agent

    result = await runner._handle_message(_make_event(command_text))

    assert result == {"final_response": "", "messages": []}
    assert captured["text"] == "do this next"
    assert captured["command"] is None
    assert captured["source"] == _make_source()
    assert captured["key"] == build_session_key(_make_source())
    assert captured["generation"] == 1
    assert runner._running_agents == {}


def _hm_new_fake(lobby_calls):
    from types import SimpleNamespace as NS

    def _lobby(source):
        lobby_calls.append(source)
        return True

    return NS(
        _intake_adapter_for=lambda _source: None,
        _is_telegram_topic_root_lobby=_lobby,
        _telegram_topic_root_new_message=lambda: "lobby-new",
        _hm_confirm_destructive=AsyncMock(return_value=(True, "confirm")),
        _handle_reset_command=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("platform, kind", [(Platform.TELEGRAM, "dm"), (Platform.TELEGRAM, "group"), (Platform.DISCORD, "dm")])
async def test_new_lobby_check_is_queued_off_loop_only_for_telegram(monkeypatch, platform, kind):
    """Non-Telegram /new never queues the Telegram topic-mode store read; Telegram still runs it off-loop."""
    import asyncio
    from gateway import run_inbound
    import gateway.run_plugin_injection as injection
    from gateway.run import GatewayRunner

    queued = []
    real_to_thread = asyncio.to_thread

    async def _counting_to_thread(fn, *args, **kwargs):
        queued.append(fn)
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(run_inbound.asyncio, "to_thread", _counting_to_thread)
    monkeypatch.setattr(injection, "person_input_joined_turn", lambda *_a: None)
    lobby_calls = []
    fake = _hm_new_fake(lobby_calls)
    source = SessionSource(platform=platform, user_id="u1", chat_id="c1", chat_type=kind)

    result = await GatewayRunner._hm_cmd_new(fake, _make_event("/new"), source, "k")

    if platform == Platform.TELEGRAM and kind == "dm":
        assert result == (True, "lobby-new")
        assert queued == [fake._is_telegram_topic_root_lobby] and lobby_calls == [source]
    else:
        assert result == (True, "confirm")
        assert queued == [] and lobby_calls == []
