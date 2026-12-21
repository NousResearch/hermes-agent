"""run_turn persistence: server-side turns never invent a client_origin."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource


def _source():
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="-1001",
        chat_type="group",
        user_id="12345",
    )


def _event(*, internal: bool = False):
    return MessageEvent(
        text="hi from telegram",
        source=_source(),
        message_id="msg-42",
        internal=internal,
    )


def _runner(monkeypatch, tmp_path):
    runner = gateway_run.GatewayRunner(GatewayConfig())
    runner.adapters = {}
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._handle_active_session_busy_message = AsyncMock(return_value=False)
    runner._session_db = MagicMock()
    runner._recover_telegram_topic_thread_id = lambda _source: None
    runner._cache_session_source = lambda _key, _source: None
    runner._is_session_run_current = lambda _key, _gen: True
    runner._reply_anchor_for_event = lambda _event: None
    runner._get_guild_id = lambda _event: None
    runner._should_send_voice_reply = lambda *_a, **_kw: False
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()

    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key="agent:main:telegram:group:-1001:12345",
        session_id="sess-origin",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="group",
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "fake"}
    )
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_args, **_kwargs: 100_000,
    )
    return runner


@pytest.mark.asyncio
async def test_nonlocal_platform_turn_persists_no_client_origin(monkeypatch, tmp_path):
    runner = _runner(monkeypatch, tmp_path)
    runner._run_agent = AsyncMock(return_value={"final_response": "ok", "messages": []})

    await runner._handle_message_with_agent(
        _event(), _source(), "agent:main:telegram:group:-1001:12345", 1
    )

    persisted = runner._run_agent.await_args.kwargs["persist_user_display_metadata"]
    assert "client_origin" not in (persisted or {})


@pytest.mark.asyncio
async def test_queued_followup_persists_no_client_origin(monkeypatch, tmp_path):
    runner = _runner(monkeypatch, tmp_path)
    runner._MAX_INTERRUPT_DEPTH = 8
    runner._run_agent = AsyncMock(return_value={"final_response": "ok", "messages": []})
    runner._is_goal_continuation_event = MagicMock(return_value=False)
    runner._session_key_for_source = MagicMock(return_value="agent:main:telegram:group:-1001:12345")
    runner._prepare_profile_scoped_inbound_message_text = AsyncMock(return_value="follow-up")
    runner._delivery_adapter_for = MagicMock(return_value=None)
    runner._refresh_agent_cache_message_count = AsyncMock()
    runner._persist_prompt_pins = AsyncMock()
    runner._pinned_channel_inputs = lambda _key, _prompt, src, **_kw: (None, src)
    runner._reply_is_private = lambda _event: False
    runner._rotate_durable_active_turn = AsyncMock(return_value=True)

    pending_event = _event(internal=False)
    turn_ctx = SimpleNamespace(
        source=_source(),
        session_id="sid",
        session_key="agent:main:telegram:group:-1001:12345",
        run_generation=1,
        _interrupt_depth=0,
        history=[],
        _status_thread_metadata=None,
        context_prompt=None,
        channel_prompt=None,
        result_holder=[None],
    )

    await gateway_run.GatewayRunner._run_agent_queued_followup(
        runner,
        turn_ctx,
        adapter=None,
        pending="hi again",
        pending_event=pending_event,
        response="resp",
        result={"interrupted": True, "messages": []},
        stream_task=None,
    )

    persisted = runner._run_agent.await_args.kwargs["persist_user_display_metadata"]
    assert "client_origin" not in (persisted or {})
