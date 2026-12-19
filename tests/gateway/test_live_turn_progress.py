"""Read-only progress through a recording Telegram transport and real loopback turns."""

import asyncio
import os
import queue
import re
import threading
from pathlib import Path

import pytest

import gateway.run as gateway_run
import hermes_yaml as yaml
from agent.subagents import background
from gateway.config import ChannelOverride, GatewayConfig, Platform, StreamingConfig
from gateway.session import AsyncSessionStore, SessionStore
from gateway.session_identity import resolve_identity
from terminal_backends.process_registry import process_registry
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.gateway.test_gateway_delegation_mode import GOAL, _Chat, _first_user_text
from tests.gateway.test_status_command import _make_event, _make_runner, _make_source
from tests.waiting import async_wait_until
from tools import calls


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed, channel_model", [
    pytest.param(["status"], None, id="profile-default"),
    pytest.param(["status", "status-egress"], "channel-model", id="channel-override"),
    pytest.param(["status-egress"], None, id="egress-only"),
])
async def test_first_message_status_is_read_only(monkeypatch, request, allowed, channel_model):
    home = Path(os.environ["HERMES_HOME"])
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "c1")
    monkeypatch.setattr("hermes_cli.status_report.account_usage_status_lines", lambda p: [f"Usage: {p}"])
    monkeypatch.setattr("hermes_cli.status_report.egress_status_lines", lambda: ["Proxy details"])
    monkeypatch.setattr("hermes_cli.proxy_cli.format_status_text", lambda: "Proxy only")
    chat = _Chat(Platform.TELEGRAM)
    chat.config.extra.update(allow_admin_from=["admin"], user_allowed_commands=allowed)
    if channel_model:
        chat.config.channel_overrides = {"c1": ChannelOverride(model=channel_model)}
    with FakeLLMServer() as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        runner = gateway_run.GatewayRunner(GatewayConfig(
            platforms={chat.platform: chat.config}, sessions_dir=home / "sessions"))
        request.addfinalizer(runner.session_store.close_all_db_handles)
        runner.adapters[chat.platform] = chat
        runner._wire_adapter_handlers(chat)
        chat.gateway_runner = runner
        event = _make_event("/status")
        await chat.handle_message(event)
        await async_wait_until(lambda: not chat._background_tasks, timeout=10)

        assert len(chat.sent) == 1
        reply = chat.sent[0]
        if "status" in allowed:
            assert f"**Model:** `{channel_model or MODEL_ID}` (custom)" in reply
            assert "**Connected Platforms:** telegram" in reply
            assert "**Agent Running:** No" in reply
            assert "Usage: custom" in reply
            assert ("Proxy details" in reply) == ("status-egress" in allowed)
            assert not any(label in reply for label in ("Session ID:", "Created:", "Last Activity:"))
        else:
            assert reply == "Proxy only"
        key = runner._session_key_for_source(event.source)
        assert runner.session_store.lookup_by_session_key(key) is None
        assert not runner.persistence.sessions.count_at_least(1)
        assert runner._peek_session_state(key) is None
        assert runner._peek_session_state("*") is None
        assert not srv.requests

        if "status" in allowed:
            entry = runner.session_store.get_or_create_session(event.source)
            updated = entry.updated_at
            existing = await runner._handle_status_command(event)
            assert (channel_model or MODEL_ID) in existing
            assert entry.updated_at == updated
            assert runner._peek_session_state(key) is None
            assert runner._peek_session_state("*") is None
            assert not srv.requests


@pytest.mark.asyncio
async def test_first_status_uses_routed_profile_until_turn_starts(monkeypatch, tmp_path, request):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    secondary = home / "profiles" / "secondary"
    secondary.mkdir(parents=True)
    (secondary / "config.yaml").write_text(
        "model: {default: secondary-model, provider: profile-provider}\n"
        "telegram:\n  channel_overrides:\n    c1: {provider: channel-provider}\n")
    runner = gateway_run.GatewayRunner(GatewayConfig(sessions_dir=home / "sessions", multiplex_profiles=True))
    request.addfinalizer(runner.session_store.close_all_db_handles)
    runner.adapters[Platform.TELEGRAM] = _Chat(Platform.TELEGRAM)
    runner._profile_adapters = {"secondary": {Platform.TELEGRAM: _Chat(Platform.TELEGRAM)}}
    runner.adapters[Platform.DISCORD] = _Chat(Platform.DISCORD)
    event = _make_event("/status")
    event.source.profile = "secondary"
    resolve_identity(event.source, runner=runner, adapter=runner.adapters[Platform.TELEGRAM], primary_home=home)
    monkeypatch.setattr("hermes_cli.status_report.account_usage_status_lines", lambda p: [f"Usage: {p}"])
    monkeypatch.setattr("hermes_cli.status_report.egress_status_lines", lambda: ["Proxy details"])
    reply = await runner._handle_status_command(event)
    assert "**Model:** `secondary-model` (channel-provider)" in reply
    assert "Usage: channel-provider" in reply
    assert "**Connected Platforms:** telegram" in reply and "discord" not in reply

    # A new turn can own the slot before its session row exists. Don't run idle probes then.
    key = runner._session_key_for_source(event.source)
    runner._session_state(key).turn.agent = gateway_run._AGENT_PENDING_SENTINEL
    monkeypatch.setattr(runner, "_status_account_usage_lines", lambda *_: pytest.fail("busy account probe"))
    monkeypatch.setattr(runner, "_status_egress_lines", lambda *_: pytest.fail("busy egress probe"))
    pending = await runner._handle_status_command(event)
    assert "starting" in pending

    async with await asyncio.to_thread(runner._async_profile_scope_for_source, event.source):
        entry = runner.session_store.get_or_create_session(event.source)
    active = await runner._handle_status_command(event)
    assert entry.session_id in active
    assert "**Connected Platforms:** telegram" in active and "discord" not in active


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ordinary", "parallel", "inline", "background"])
async def test_progress_while_tool_blocked(monkeypatch, tmp_path, mode, request):
    monkeypatch.setattr(process_registry, "completion_queue", queue.Queue())
    request.addfinalizer(background._reset_for_tests)
    started = threading.Event()
    searched = threading.Event()
    release = threading.Event()
    original = calls.handle_function_call
    private = tmp_path / "private-tool-argument"
    private.write_text("done")

    def hold(name, *args, **kwargs):
        if name == "read_file":
            started.set()
            assert release.wait(30)
        result = original(name, *args, **kwargs)
        if name == "search_files":
            searched.set()
        return result

    def respond(request):
        if request["body"]["messages"][-1]["role"] == "tool":
            return Text("Child finished" if GOAL in _first_user_text(request) else "Parent finished")
        if mode == "parallel":
            return ToolCall("read_file", {"path": str(private)}, parallel=[
                ("search_files", {"path": str(tmp_path), "pattern": "done"}),
            ])
        if mode == "ordinary" or GOAL in _first_user_text(request):
            return ToolCall("read_file", {"path": str(private)})
        return ToolCall("delegate_task", {"tasks": [{"goal": GOAL}]})

    monkeypatch.setattr(calls, "handle_function_call", hold)
    home = Path(os.environ["HERMES_HOME"])
    config = {
        "tools": {"tool_search": {"enabled": "off"}},
        "platform_toolsets": {"telegram": ["delegation", "file"]},
        "delegation": {"gateway_mode": "background" if mode == "background" else "inline"},
        "display": {"tool_progress": "off"},
    }
    with FakeLLMServer(respond, aux=respond) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW
                          + yaml.safe_dump(config))
        monkeypatch.setattr(gateway_run, "_hermes_home", home)
        monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {
            "api_key": "sk-fake-e2e", "base_url": srv.base_url, "provider": "custom", "api_mode": "chat_completions"})
        chat = _Chat(Platform.TELEGRAM)
        store = SessionStore(sessions_dir=home / "sessions", config=GatewayConfig())
        request.addfinalizer(store.close_all_db_handles)
        entry = store.get_or_create_session(_make_source())
        runner = _make_runner(entry)
        runner.session_store = store
        runner._async_session_store = AsyncSessionStore(store)
        runner._session_db = runner.persistence = store.persistence
        assert runner.persistence is not None
        runner._prefill_messages = []
        runner._ephemeral_system_prompt = ""
        runner.config.streaming = StreamingConfig(enabled=False)
        runner.adapters[chat.platform] = chat
        chat.set_message_handler(runner._handle_message)
        await chat.handle_message(_make_event("Check the file"))
        try:
            assert await asyncio.to_thread(started.wait, 10), chat.sent
            if mode == "parallel":
                assert await asyncio.to_thread(searched.wait, 10), chat.sent
                agent = runner._running_agents[entry.session_key]
                await async_wait_until(lambda: len(agent._tool_worker_threads) == 1, 5)
            if mode == "background":
                await async_wait_until(lambda: "Parent finished" in chat.sent, 5)
            before = len(srv.requests), entry.updated_at, store.load_transcript(entry.session_id)
            replies = []
            for command in ("/status", "/agents"):
                n = len(chat.sent)
                await asyncio.wait_for(chat.handle_message(_make_event(command)), timeout=5)
                await async_wait_until(lambda: len(chat.sent) > n, 5)
                replies.append(chat.sent[-1])
            for reply in replies:
                assert re.search(r"`read_file` · \d+s · active \d+s ago", reply), replies
                assert reply.count("child 1") == int(mode in ("inline", "background"))
                assert "search_files" not in reply
                assert ("`delegate_task`" in reply) == (mode == "inline")
                assert GOAL not in reply and private.name not in reply
            assert "**Agent Running:** Yes" in replies[0]
            assert f"**Active agents:** {2 if mode == 'inline' else 1}" in replies[1]
            assert runner._queue_depth(entry.session_key, adapter=chat) == 0
            assert before == (len(srv.requests), entry.updated_at, store.load_transcript(entry.session_id))
        finally:
            release.set()
            await async_wait_until(lambda: not chat._active_sessions and not background.active_count(), 20)
        assert "Parent finished" in chat.sent
        # The model resumes on exactly the same prefix, not a queue receipt or injected status message.
        parent = [r["body"] for r in srv.requests if r["kind"] == "main" and GOAL not in _first_user_text(r)]
        assert len(parent) == 2
        assert parent[0]["tools"] == parent[1]["tools"]
        assert parent[0]["messages"] == parent[1]["messages"][:len(parent[0]["messages"])]
        assert parent[1]["messages"][-1]["role"] == "tool"
        if mode == "background":
            await async_wait_until(lambda: not process_registry.completion_queue.empty(), 5)
        for command in ("/status", "/agents"):
            idle = await runner._handle_message(_make_event(command))
            assert "read_file" not in idle and "child 1" not in idle
