"""Regression tests keeping MessageEvent.channel_context on the API-only model boundary.

Adapter history backfill (Discord channel context, Slack thread context, relay context)
must reach the model on the current turn without polluting memory prefetch/sync, stored
transcripts, session previews, previous_message, or @file reference expansion.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import (
    GatewayRunner,
    _wrap_current_message_with_observed_context,
)
from gateway.run_turn_runner import (
    _observed_turn_persist_message,
    _wrap_current_message_with_channel_context,
)
from gateway.session import SessionEntry, SessionSource
from gateway.turn_context import TurnContext
from run_agent import AIAgent
from tests.fixtures.storage_read import transcript_rows


class _TurnObserved(BaseException):
    """Stop after the real turn prologue before any network request."""


def _make_gateway_runner(tmp_path, entry, source, *, memory_manager=None, base_url="http://127.0.0.1:1/v1"):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(group_sessions_per_user=False)
    runner.adapters = {}
    runner._get_proxy_url = lambda: None
    runner.hooks = SimpleNamespace(emit=AsyncMock())
    runner._hmwa_resolve_session = AsyncMock(return_value=(source, entry, entry.session_key))
    runner._hmwa_open_session = AsyncMock(return_value=(False, True))
    runner._set_session_env = lambda context: {}
    runner._clear_session_env = lambda tokens: None
    runner._pinned_session_context_prompt = lambda *args, **kwargs: ""
    runner._hmwa_acquire_turn_lease = AsyncMock()
    runner._mark_durable_active_turn = AsyncMock()
    runner.session_store = object()
    runner._async_session_store = SimpleNamespace(
        _store=runner.session_store,
        load_transcript=AsyncMock(return_value=[]),
    )
    runner._hmwa_run_session_hygiene = AsyncMock(return_value=[])
    runner._hmwa_first_contact_notes = AsyncMock()
    runner._voice_channel_sidecar_note = lambda *args: None
    runner._consume_pending_native_image_paths = lambda key: []
    runner._adapter_for_source = lambda src: None
    runner._bind_adapter_run_generation = lambda *args: None

    async def propagate_error(exc, *args):
        raise exc

    runner._hmwa_agent_error_reply = propagate_error

    defaults = TurnContext()
    display = SimpleNamespace(**{name: getattr(defaults, name) for name in runner._DISPLAY_TO_TURN_CTX})
    display.platform_key = source.platform.value
    display.resolve_display_setting = lambda *args: False
    runner._run_agent_display_settings = lambda src: display

    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=tmp_path))
    agent = AIAgent(
        persistence=db,
        model="test-model",
        api_key="test-key",
        base_url=base_url,
        platform=source.platform.value,
        session_id=entry.session_id,
        enabled_toolsets=[],
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
    )
    agent.compression_enabled = False
    if memory_manager is not None:
        agent._memory_manager = memory_manager

    def run_without_delivery(ctx, worker, *args):
        worker._native_image_run_message = lambda: ctx.message
        worker._run_conversation_with_approval(
            agent, [], None, ctx.persist_user_message, ctx.persist_user_timestamp,
        )

    runner._run_agent_bind_turn_wiring = run_without_delivery
    runner._run_agent = runner._run_agent_inner
    return runner, agent, db


@pytest.mark.asyncio
async def test_channel_context_reaches_model_without_polluting_memory_or_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)

    backfill = "[Recent channel messages]\n[Bob] The launch budget is 42k\n[Carol] Confirmed"
    question = "What is our Q3 hiring target?"
    source = SessionSource(
        platform=Platform.DISCORD, chat_id="chan-1", chat_type="group", user_id="u-alice", user_name="Alice",
    )
    event = MessageEvent(text=question, source=source, channel_context=backfill)
    entry = SessionEntry(
        session_id="ctx-boundary-1",
        session_key="discord:ctx-boundary-1",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    memory_manager = MagicMock()
    memory_manager.prefetch_all.return_value = ""
    memory_manager.describe_recall.return_value = ""

    runner, agent, db = _make_gateway_runner(tmp_path, entry, source, memory_manager=memory_manager)
    model_inputs = []

    def observe_model(agent, messages):
        model_inputs.append(messages[-1]["content"])
        raise _TurnObserved

    monkeypatch.setattr("agent.conversation_loop.begin_iteration", observe_model)

    try:
        with pytest.raises(_TurnObserved):
            await runner._handle_message_with_agent(event, source, entry.session_key, 1)

        assert len(model_inputs) == 1
        assert model_inputs[0].startswith(f"{backfill}\n\n[New message]\n")
        assert f"[Alice] {question}" in model_inputs[0]

        memory_manager.on_turn_start.assert_called_once()
        turn_start_query = memory_manager.on_turn_start.call_args.args[1]
        assert backfill not in turn_start_query
        assert question in turn_start_query

        memory_manager.prefetch_all.assert_called_once()
        prefetch_query = memory_manager.prefetch_all.call_args.args[0]
        assert backfill not in prefetch_query
        assert question in prefetch_query

        user_rows = [row for row in transcript_rows(db, entry.session_id) if row["role"] == "user"]
        assert len(user_rows) == 1
        assert user_rows[0]["content"] == f"[Alice] {question}"
        assert backfill not in user_rows[0]["content"]
        assert user_rows[0].get("api_content", "").startswith(f"{backfill}\n\n[New message]\n")
    finally:
        agent.close()
        db.close()


@pytest.mark.asyncio
async def test_channel_context_bare_mention_reaches_model_with_clean_persisted_row(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)

    backfill = "[Recent channel messages]\n[Bob] Can someone summarize this thread?"
    source = SessionSource(
        platform=Platform.DISCORD, chat_id="chan-2", chat_type="group", user_id="u-alice", user_name="Alice",
    )
    event = MessageEvent(text="", source=source, channel_context=backfill)
    entry = SessionEntry(
        session_id="ctx-bare-mention",
        session_key="discord:ctx-bare-mention",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    runner, agent, db = _make_gateway_runner(tmp_path, entry, source)
    model_inputs = []

    def observe_model(agent, messages):
        model_inputs.append(messages[-1]["content"])
        raise _TurnObserved

    monkeypatch.setattr("agent.conversation_loop.begin_iteration", observe_model)

    try:
        with pytest.raises(_TurnObserved):
            await runner._handle_message_with_agent(event, source, entry.session_key, 1)

        assert len(model_inputs) == 1
        assert model_inputs[0].startswith(f"{backfill}\n\n[New message]\n")

        user_rows = [row for row in transcript_rows(db, entry.session_id) if row["role"] == "user"]
        assert len(user_rows) == 1
        assert backfill not in user_rows[0]["content"]
        assert user_rows[0].get("api_content", "").startswith(f"{backfill}\n\n[New message]\n")
    finally:
        agent.close()
        db.close()


@pytest.mark.asyncio
async def test_channel_context_never_triggers_at_file_reference_expansion(tmp_path):
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(group_sessions_per_user=False)
    runner.adapters = {}
    runner._consume_pending_native_image_paths = lambda key: []

    source = SessionSource(
        platform=Platform.DISCORD, chat_id="chan-3", chat_type="group", user_id="u-alice", user_name="Alice",
    )
    event = MessageEvent(
        text="hello there",
        source=source,
        channel_context=f"[Recent channel messages]\n[Bob] Please read @file:{secret_file}",
    )

    prepared = await runner._prepare_inbound_message_text(
        event=event, source=source, history=[], session_key="discord:chan-3",
    )
    assert prepared == "[Alice] hello there"
    assert "TOP_SECRET_VALUE" not in prepared
    assert "@file:" not in prepared


def test_channel_context_wrapper_handles_multimodal_and_observed_context():
    context = "[Slack thread context]\nAlice: check the screenshot"
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    multimodal = [{"type": "text", "text": "[Bob] thoughts?"}, image_part]

    wrapped = _wrap_current_message_with_channel_context(multimodal, context)
    assert wrapped[0]["text"] == f"{context}\n\n[New message]\n[Bob] thoughts?"
    assert wrapped[1] == image_part
    assert multimodal[0]["text"] == "[Bob] thoughts?"

    persisted = _observed_turn_persist_message(multimodal, "[Bob] thoughts?", "[Bob] thoughts?")
    assert persisted == multimodal

    image_only = [image_part]
    wrapped_image_only = _wrap_current_message_with_channel_context(image_only, context)
    assert wrapped_image_only[0] == {"type": "text", "text": f"{context}\n\n[New message]"}
    assert wrapped_image_only[1] == image_part

    combined = _wrap_current_message_with_observed_context(
        _wrap_current_message_with_channel_context("[Bob] ping", context),
        "Earlier group chat line",
    )
    assert "Earlier group chat line" in combined
    assert f"{context}\n\n[New message]\n[Bob] ping" in combined
    assert combined.index("Earlier group chat line") < combined.index(context)


@pytest.mark.asyncio
async def test_proxy_mode_receives_wrapped_channel_context():
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._get_proxy_url = lambda: "http://127.0.0.1:9999"
    captured = {}

    async def fake_proxy(**kwargs):
        captured.update(kwargs)
        return {"final_response": "ok", "messages": [], "api_calls": 1, "tools": []}

    runner._run_agent_via_proxy = fake_proxy
    source = SessionSource(platform=Platform.MATRIX, chat_id="!room:example", user_id="@u:example")

    await runner._run_agent_inner(
        message="[Alice] hello",
        context_prompt="",
        history=[],
        source=source,
        session_id="proxy-1",
        channel_context="[Recent channel messages]\n[Bob] prior",
    )
    assert captured["message"] == "[Recent channel messages]\n[Bob] prior\n\n[New message]\n[Alice] hello"


@pytest.mark.asyncio
async def test_channel_context_stays_out_of_memory_sync_all_on_completed_turn(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)

    backfill = "[Recent channel messages]\n[Bob] Unrelated hallway chatter"
    question = "Remember that our release freeze is Friday."
    source = SessionSource(
        platform=Platform.SLACK, chat_id="C123", chat_type="group", user_id="U1", user_name="Alice",
    )
    event = MessageEvent(text=question, source=source, channel_context=backfill)
    entry = SessionEntry(
        session_id="ctx-sync-1",
        session_key="slack:ctx-sync-1",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    from tests.fakes.fake_llm_provider import FakeLLMServer, Text

    memory_manager = MagicMock()
    memory_manager.prefetch_all.return_value = ""
    memory_manager.describe_recall.return_value = ""

    with FakeLLMServer([Text("Got it, noted for Friday.")]) as srv:
        srv.push_aux(Text("Got it, noted for Friday."))
        runner, agent, db = _make_gateway_runner(
            tmp_path, entry, source, memory_manager=memory_manager, base_url=srv.base_url,
        )
        completed = []

        def run_and_capture(ctx, worker, *args):
            worker._native_image_run_message = lambda: ctx.message
            completed.append(
                worker._run_conversation_with_approval(
                    agent, [], None, ctx.persist_user_message, ctx.persist_user_timestamp,
                )
            )
            raise _TurnObserved

        runner._run_agent_bind_turn_wiring = run_and_capture

        try:
            with pytest.raises(_TurnObserved):
                await runner._handle_message_with_agent(event, source, entry.session_key, 1)

            assert len(completed) == 1
            assert completed[0]["final_response"] == "Got it, noted for Friday."

            expected_clean = f"[Alice | Slack user <@U1>] {question}"
            assert len(srv.requests) >= 1
            sent_user = srv.requests[0]["body"]["messages"][-1]["content"]
            assert sent_user == f"{backfill}\n\n[New message]\n{expected_clean}"

            memory_manager.sync_all.assert_called_once()
            synced_user = memory_manager.sync_all.call_args.args[0]
            assert backfill not in synced_user
            assert question in synced_user

            user_rows = [row for row in transcript_rows(db, entry.session_id) if row["role"] == "user"]
            assert len(user_rows) == 1
            assert user_rows[0]["content"] == expected_clean
            assert backfill not in user_rows[0]["content"]
            assert user_rows[0].get("api_content") == f"{backfill}\n\n[New message]\n{expected_clean}"
        finally:
            agent.close()
            db.close()


@pytest.mark.asyncio
async def test_queued_followup_drain_wraps_channel_context_with_clean_persisted_row(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)

    backfill = "[Recent channel messages]\n[Bob] Ship window moved to Thursday"
    followup_question = "Can you update the checklist?"
    source = SessionSource(
        platform=Platform.DISCORD, chat_id="chan-queued", chat_type="group", user_id="u-alice", user_name="Alice",
    )
    pending_event = MessageEvent(text=followup_question, source=source, channel_context=backfill)
    entry = SessionEntry(
        session_id="ctx-queued-1",
        session_key="discord:ctx-queued-1",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 1),
    )

    runner, agent, db = _make_gateway_runner(tmp_path, entry, source)
    runner._MAX_INTERRUPT_DEPTH = 3
    runner._is_goal_continuation_event = lambda ev: False
    runner._session_key_for_source = lambda src: entry.session_key
    runner._reply_anchor_for_event = lambda ev: None
    runner._pinned_channel_inputs = lambda sk, cp, src, internal=False: (cp, src)
    runner._persist_prompt_pins = AsyncMock()
    runner._delivery_adapter_for = lambda src: None
    runner._intake_adapter_for = lambda src: None
    runner._refresh_agent_cache_message_count = AsyncMock()
    from contextlib import nullcontext
    runner._follow_up_turn_scope = lambda *args, **kwargs: nullcontext()
    runner._run_agent_deliver_first_response = AsyncMock()

    turn_ctx = TurnContext(
        source=source,
        session_id=entry.session_id,
        session_key=entry.session_key,
        run_generation=1,
        context_prompt="",
        history=[],
    )
    model_inputs = []

    def observe_model(agent, messages):
        model_inputs.append(messages[-1]["content"])
        raise _TurnObserved

    monkeypatch.setattr("agent.conversation_loop.begin_iteration", observe_model)

    try:
        with pytest.raises(_TurnObserved):
            await runner._run_agent_queued_followup(
                turn_ctx,
                None,
                followup_question,
                pending_event,
                "first reply",
                {"final_response": "first reply", "messages": [], "interrupted": True},
                None,
            )

        assert len(model_inputs) == 1
        assert model_inputs[0].startswith(f"{backfill}\n\n[New message]\n")
        assert f"[Alice] {followup_question}" in model_inputs[0]

        user_rows = [row for row in transcript_rows(db, entry.session_id) if row["role"] == "user"]
        assert len(user_rows) == 1
        assert user_rows[0]["content"] == f"[Alice] {followup_question}"
        assert backfill not in user_rows[0]["content"]
        assert user_rows[0].get("api_content", "").startswith(f"{backfill}\n\n[New message]\n")
    finally:
        agent.close()
        db.close()
