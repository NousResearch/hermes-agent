"""Editor replies are text, not messaging silence instructions."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, StreamingConfig
from gateway.platforms.event import MessageEvent
from gateway.response_filters import NOTIFICATION_NO_REPLY_EXIT
from gateway.run import GatewayRunner
from gateway.run_turn import _unexpected_silence_reply
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor, Submission
from gateway.session_local import create_local_session
from gateway.turn_context import TurnContext
from hermes_cli import plugins
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, write_hermes_home
from tests.waiting import async_wait_until


@pytest.fixture
def editor(monkeypatch):
    policy = SimpleNamespace(source="acp")
    monkeypatch.setattr("gateway.session_setting_commands.local_policy", lambda runner, source: policy)
    source = SessionSource(platform=Platform.LOCAL, chat_id="editor", chat_type="dm")
    return GatewayRunner(GatewayConfig()), source, policy


async def _deliver(runner, source, text, kind=None, *, exit_reason=None):
    result = {"final_response": text, "turn_exit_reason": exit_reason}
    entry = SimpleNamespace(session_id="editor")
    response, silent, messages = await runner._hmwa_shape_agent_response(
        result, source, [], entry, None, None, 1, entry.session_id, "local", 0,
        persist_user_display_kind=kind, reply_expected=True,
    )
    return await runner._hmwa_deliver_turn_response(
        MessageEvent(text="review", source=source), source, entry, None, 1,
        result, messages, response, "", silent,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["NO_REPLY", "[SILENT]", "审核", "Done.\nNO_REPLY"])
async def test_editor_gets_literal_reply(editor, text, caplog):
    runner, source, _ = editor
    assert await _deliver(runner, source, text) == text
    assert "silence marker rejected" not in caplog.text


@pytest.mark.asyncio
async def test_empty_editor_notification_exit_still_warns_on_a_human_turn(editor):
    runner, source, _ = editor
    warning = _unexpected_silence_reply()
    assert await _deliver(runner, source, "", exit_reason=NOTIFICATION_NO_REPLY_EXIT) == warning

    runner._deliver_queued_first_response = AsyncMock(return_value=True)
    ctx = TurnContext(source=source, session_key="editor", run_generation=1)
    result = {"final_response": None, "turn_exit_reason": NOTIFICATION_NO_REPLY_EXIT}
    await runner._run_agent_deliver_first_response(ctx, None, result, result, None)
    assert runner._deliver_queued_first_response.await_args_list[0].args[0] == warning


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["internal_notification", "process_complete"])
@pytest.mark.parametrize("text", ["NO_REPLY", "[SILENT]"])
async def test_editor_machinery_stays_silent(editor, kind, text):
    runner, source, _ = editor
    assert await _deliver(runner, source, text, kind) == ""


@pytest.mark.asyncio
async def test_other_local_human_turn_still_warns(editor):
    runner, source, policy = editor
    policy.source = "cli"
    assert await _deliver(runner, source, "NO_REPLY") == _unexpected_silence_reply()


def test_editor_does_not_substitute_a_housekeeping_reply(editor):
    runner, source, _ = editor
    turn = TurnRunner(runner, TurnContext(source=source, message="review", session_key="editor"))
    agent = SimpleNamespace()
    agent.run_conversation = lambda message, **kwargs: (
        agent._silence_marker_needs_reply, kwargs.get("hold_silence_reply", False))
    assert turn._run_conversation_with_approval(agent, [], None, None, None) == (False, False)


@pytest.mark.asyncio
async def test_editor_queued_first_reply_is_literal(editor):
    runner, source, _ = editor
    runner._deliver_queued_first_response = AsyncMock(return_value=True)
    ctx = TurnContext(source=source, session_key="editor", run_generation=1)
    result = {"final_response": "NO_REPLY"}
    await runner._run_agent_deliver_first_response(ctx, None, result, result, None)
    assert runner._deliver_queued_first_response.await_args_list[0].args[0] == "NO_REPLY"


@pytest.mark.asyncio
async def test_streamed_marker_is_shown_once_without_a_warning(editor):
    runner, source, _ = editor
    pytest.importorskip("acp")
    from acp_adapter.gateway_server import GatewayACPAgent
    agent = GatewayACPAgent()  # ty: ignore[abstract-class-instantiation] -- optional ACP protocol methods
    agent._conn = AsyncMock()
    event = {"session_id": "editor", "admission_id": "turn"}
    await agent._project({**event, "type": "message.delta", "payload": {"text": "NO_REPLY"}})
    final = await _deliver(runner, source, "NO_REPLY")
    await agent._project({**event, "type": "message.complete", "payload": {"text": final, "outcome": "completed"}})
    agent._conn.session_update.assert_awaited_once()
    assert agent._conn.session_update.await_args_list[0].kwargs["update"].content.text == "NO_REPLY"


@pytest.mark.asyncio
async def test_new_editor_session_streams_human_text_but_holds_plugin_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-e2e")
    plugins._reset_plugin_managers_for_tests()
    answers = ["NO_REPLY", "NO_REPLY", "Task finished."]
    with FakeLLMServer([Text(text, chunk_chars=3) for text in answers]) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            "plugins: {entries: {fixture: {allow_gateway_injection: true}}}\n"
            'tools: {tool_search: {enabled: "off"}}\n'))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = asyncio.get_running_loop()
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="fixture")
        try:
            caps = frozenset({"session:create", "session:submit", "session:read"})
            actor = SessionActor("fixture", authority.profile_id, caps, "fixture")
            ref = create_local_session(authority, actor, {
                "request_id": "create", "source": "acp", "cwd": str(tmp_path), "model": MODEL_ID, "toolsets": ["todo"],
            })
            live = authority.sessions[ref.session_id]
            frames = []
            live.event_stream.observers.add(lambda frame: frames.append(frame["params"]))
            runner._install_plugin_message_injector()
            plugins.discover_plugins()
            plugin = plugins.PluginContext(
                plugins.PluginManifest(name="fixture", key="fixture", source="user"), plugins.get_plugin_manager())
            for index, expected in enumerate(["NO_REPLY", "", "Task finished."]):
                frames.clear()
                if index == 0:
                    await authority.submit(actor, Submission("prompt", ref, {"text": "Reply literally."}, "queue"))
                else:
                    assert plugin.inject_message(f"Update {index}", session_key=live.route)
                await async_wait_until(lambda: any(f["type"] == "message.complete" for f in frames), timeout=15)
                await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
                final, = [f["payload"] for f in frames if f["type"] == "message.complete"]
                assert final["outcome"] == "completed"
                assert final["text"] == expected
                deltas = [f["payload"]["text"] for f in frames if f["type"] == "message.delta"]
                assert "".join(deltas) == ("NO_REPLY" if index == 0 else "")
        finally:
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()
