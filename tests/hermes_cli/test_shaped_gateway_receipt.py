"""Classic CLI receipts keep raw error/transform fields after LOCAL response shaping."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rich.console import Console

from gateway.config import GatewayConfig, Platform, StreamingConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor, Submission
from gateway.session_local import create_local_session
from gateway.session_results import admission_result, execution_result
from hermes_cli import plugins
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Text, write_hermes_home
from tests.hermes_cli.test_gateway_agent import frame, make_agent

RAW = "An ordinary streamed answer."
SUFFIX = "\n\nPlugin appendix."


async def _classic_receipt(tmp_path, monkeypatch, *, failed=False):
    """Real admission, agent and shaping; only the provider is a loopback fixture."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-e2e")
    plugins._reset_plugin_managers_for_tests()
    if failed:
        from run_agent import AIAgent
        run = AIAgent.run_conversation

        def empty_failed_result(agent, *args, **kwargs):
            # Exercise the supported empty-failure contract, not the agent's optional error prose.
            result = run(agent, *args, **kwargs)
            assert result['failed'] and result['error']
            result['final_response'] = ''
            return result

        monkeypatch.setattr(AIAgent, 'run_conversation', empty_failed_result)
    scripts = [Error(401, message="fixture invalid API key")] * 8 if failed else [Text(RAW, chunk_chars=4)]
    with FakeLLMServer(scripts) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            "platform_toolsets: {cli: [todo]}\n"
            'tools: {tool_search: {enabled: "off"}}\n'
            "skills: {creation_nudge_interval: 0}\n"
            "memory: {nudge_interval: 0}\n"
        ))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = asyncio.get_running_loop()
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="fixture")
        shaped = []
        shape = runner._hmwa_shape_agent_response

        async def record_shape(*args, **kwargs):
            result = await shape(*args, **kwargs)
            shaped.append(result)
            return result

        monkeypatch.setattr(runner, "_hmwa_shape_agent_response", record_shape)
        try:
            if not failed:
                ctx = plugins.PluginContext(
                    plugins.PluginManifest(name="append-fixture", key="append-fixture", source="user"),
                    plugins.get_plugin_manager(),
                )
                ctx.register_hook("transform_llm_output", lambda response_text, **_: response_text + SUFFIX)
            actor = SessionActor("fixture", authority.profile_id,
                                 frozenset({"session:create", "session:submit", "session:read"}), "fixture")
            ref = create_local_session(authority, actor, {
                "request_id": "create", "source": "cli", "cwd": str(tmp_path), "model": MODEL_ID,
                "toolsets": ["todo"],
            })
            live = authority.sessions[ref.session_id]
            frames = []
            live.event_stream.observers.add(lambda event: frames.append(event["params"]))
            await authority.submit(actor, Submission("prompt", ref, {"text": "Answer the human."}, "queue"))
            await asyncio.wait_for(asyncio.shield(live.task), timeout=30)
            saved, = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            receipt = admission_result(authority.persistence, saved.admission_id)
            assert receipt is not None and shaped and model.main_requests()
            assert len(shaped) == 1 and shaped[0][1] is False
            return receipt["result"], frames
        finally:
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()


def _cli_renderer(agent, monkeypatch):
    """Real render/stream handlers, with terminal and unrelated UI effects captured."""
    import cli as cli_mod

    cli = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli.agent = agent
    cli.provider, cli.model = "custom", MODEL_ID
    cli._voice_continuous, cli._voice_tts = True, False
    cli.show_reasoning, cli.show_timestamps = False, False
    cli.final_response_markdown = "raw"
    cli._reset_stream_state()
    cli._last_turn_interrupted = False
    cli._emit_focus_recovery_line = lambda: None
    cli._sync_program_status = lambda: None
    cli._ring_bell = lambda **_: None
    cli._scrollback_box_width = lambda: 160
    console = Console(record=True, width=160)
    printed = []
    monkeypatch.setattr(cli_mod, "ChatConsole", lambda: console)
    monkeypatch.setattr(cli_mod, "_cprint", printed.append)
    monkeypatch.setattr(cli_mod, "_terminal_width_for_streaming", lambda: 160)
    return cli, console, printed


@pytest.mark.asyncio
async def test_failed_empty_human_receipt_keeps_cli_error_copy_and_stops_voice(tmp_path, monkeypatch, make_agent):  # health: allow F811 -- pytest injects the imported make_agent fixture by parameter name
    from hermes_cli.cli_chat_error_copy import chat_error_response

    receipt, frames = await _classic_receipt(tmp_path, monkeypatch, failed=True)
    complete, = [f["payload"] for f in frames if f["type"] == "message.complete"]
    agent, client = make_agent([frame("message.complete", complete)], result=receipt,
                               provider="custom", model=MODEL_ID)
    out = agent.run_conversation("Answer the human.")
    cli, console, printed = _cli_renderer(agent, monkeypatch)
    turn = SimpleNamespace(result=out, use_streaming_tts=False, box_opened=False)
    response = cli._chat_render_turn(turn, None, None)
    expected = chat_error_response(out["error"], provider="custom", model=MODEL_ID,
                                   failure_reason=out["failure_reason"])
    assert response == expected
    assert cli._voice_continuous is False
    panel = console.export_text()
    assert "custom" in panel and "fixture invalid API key" in panel
    assert printed  # continuous voice's stop notice, not another recording cycle
    assert out["failed"] is True and out["final_response"] == ""
    assert any(method == "prompt.receipt" for method, _ in client.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [False, True], ids=["streamed", "replay-gap"])
async def test_append_transform_keeps_original_and_renders_only_suffix(tmp_path, monkeypatch, make_agent, gap):  # health: allow F811 -- pytest injects the imported make_agent fixture by parameter name
    receipt, frames = await _classic_receipt(tmp_path, monkeypatch)
    complete, = [f["payload"] for f in frames if f["type"] == "message.complete"]
    deltas = [f["payload"] for f in frames if f["type"] == "message.delta"]
    assert "".join(d.get("text") or "" for d in deltas) == RAW
    events = ([frame("session.replay_gap", {}, admission=None)] if gap else
              [frame("message.delta", delta) for delta in deltas] + [frame("message.complete", complete)])
    shown = []
    agent, _ = make_agent(events, result=receipt, stream_delta_callback=shown.append)
    out = agent.run_conversation("Answer the human.")
    cli, _, printed = _cli_renderer(agent, monkeypatch)
    for delta in shown:
        cli._stream_delta(delta)
    cli._flush_stream()
    boundary = len(printed)
    turn = SimpleNamespace(result=out, use_streaming_tts=False, box_opened=False)
    assert cli._chat_render_turn(turn, None, None) == RAW + SUFFIX
    assert printed[boundary:] == [SUFFIX]
    assert out["pre_transform_response"] == RAW and out["response_transformed"] is True
    assert "".join(delta or "" for delta in shown) == RAW


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["shaped", "queued-first"])
@pytest.mark.parametrize("eligible", [False, True], ids=["human", "machinery"])
async def test_receipt_marker_cleanup_is_eligible_only_and_keeps_transform_origin(queued, eligible):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    source = SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u", chat_type="dm")
    kind = "internal_notification" if eligible else None
    original = {"final_response": RAW + "\n[SILENT]", "pre_transform_response": RAW,
                "response_transformed": True, "completed": True}
    delivered = dict(original)
    captured = {"result": original}
    token = execution_result.set(captured)
    try:
        if queued:
            runner._run_agent_stream_confirmed_final_delivery = lambda *a, **k: False
            runner._record_room_silence_decision = AsyncMock()
            runner._deliver_queued_first_response = AsyncMock(return_value=False)
            runner._pop_post_delivery_callback = lambda *a: None
            context = SimpleNamespace(source=source, persist_user_display_kind=kind, persist_user_display_metadata=None,
                                      reply_expected=None,
                                      mute_notification_reply=False, session_key=None,
                                      stream_consumer_holder=[None], _status_thread_metadata={},
                                      event_message_id="m", inbound_message_id="m", run_generation=1)
            await runner._run_agent_deliver_first_response(context, None, delivered, original, None)
        else:
            await runner._hmwa_shape_agent_response(
                delivered, source, [], SimpleNamespace(session_id="s"), None, None, 1, "s", "local", 0,
                persist_user_display_kind=kind,
            )
    finally:
        execution_result.reset(token)
    assert original["silenced"] is False
    assert original["final_response"] == (RAW if eligible else RAW + "\n[SILENT]")
    assert original["pre_transform_response"] == RAW
