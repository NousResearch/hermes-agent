"""Gateway status, progress, heartbeat and busy-ack sends are flagged so Matrix sends them as ``m.notice``.

The Matrix adapter turns ``metadata["non_conversational"]`` into a silent ``m.notice`` (see
``tests/plugins/platforms/matrix/test_notices.py``); these tests pin the gateway side: every
lifecycle emitter marks Matrix sends, answers are never marked, and other platforms are untouched.
The update-prompt and drain tests run the gateway path into a real ``MatrixAdapter`` and assert the
msgtype at its ``send_message_event`` boundary: anything the user must act on stays ``m.text``.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.run as gateway_run
from agent.i18n import t
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext

SESSION_KEY = "agent:main:matrix:dm:!room:example.org"
FLAGGED = [Platform.MATRIX, Platform.DISCORD]
UNFLAGGED = [Platform.TELEGRAM, Platform.SLACK]


def _flag(metadata):
    return (metadata or {}).get("non_conversational")


@pytest.mark.parametrize("platform", FLAGGED)
def test_helper_flags_matrix_and_discord_without_mutating_input(platform):
    original = {"thread_id": "$root"}

    marked = gateway_run._non_conversational_metadata(original, platform=platform)

    assert marked == {"thread_id": "$root", "non_conversational": True}
    assert original == {"thread_id": "$root"}
    assert _flag(gateway_run._non_conversational_metadata(None, platform=platform))


@pytest.mark.parametrize("platform", UNFLAGGED)
def test_helper_leaves_other_platforms_alone(platform):
    metadata = {"thread_id": "t1"}

    assert gateway_run._non_conversational_metadata(metadata, platform=platform) is metadata
    assert gateway_run._non_conversational_metadata(None, platform=platform) is None


# --- status callback (memory recall line, fallback notices, ...) ---------------------------------

def _status_metadata(platform):
    """Run the production status callback; return the metadata its send carried."""
    seen = []

    class Transport:
        async def send(self, chat_id, text, metadata=None):
            seen.append(metadata)

    async def exercise():
        loop = asyncio.get_running_loop()
        source = SessionSource(platform=platform, chat_id="!room:example.org", chat_type="dm", user_id="u")
        ctx = TurnContext(source=source, user_config={}, _run_still_current=lambda: True, _loop_for_step=loop)
        ctx._status_adapter, ctx._status_chat_id = Transport(), source.chat_id
        ctx._status_thread_metadata = {"thread_id": "$root"}
        runner = TurnRunner(None, ctx)

        def emit():
            runner._status_callback_sync("lifecycle", "🧠 recalled 3 memories")
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=5)

        await asyncio.to_thread(emit)

    asyncio.run(exercise())
    assert len(seen) == 1, "the status line must be delivered"
    return seen[0]


def test_status_line_is_flagged_on_matrix_and_keeps_its_thread():
    metadata = _status_metadata(Platform.MATRIX)

    assert _flag(metadata)
    assert metadata["thread_id"] == "$root"


def test_status_line_is_not_flagged_on_telegram():
    assert not _flag(_status_metadata(Platform.TELEGRAM))


# --- tool progress ---------------------------------------------------------------------------------

class _CaptureAdapter(BasePlatformAdapter):
    def __init__(self, platform):
        super().__init__(PlatformConfig(enabled=True, token="***"), platform)
        self.sent = []
        self.first_send = threading.Event()

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append({"content": content, "metadata": metadata})
        self.first_send.set()
        return SendResult(success=True, message_id="progress-1")

    async def edit_message(self, chat_id, message_id, content, **kw) -> SendResult:
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


class _ToolCallingAgent:
    first_send: threading.Event  # set by the test: the adapter's first progress send

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        self.tool_progress_callback("tool.started", "terminal", "pwd", {})
        self.first_send.wait(timeout=10)  # the turn ends only after the first bubble was delivered
        return {"final_response": "done", "messages": [], "api_calls": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(("platform", "flagged"), [(Platform.MATRIX, True), (Platform.TELEGRAM, False)])
async def test_tool_progress_sends_are_flagged_only_for_matrix(platform, flagged, monkeypatch, tmp_path):
    import hermes_yaml as yaml

    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "all")
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"display": {"platforms": {platform.value: {"tool_progress": "all"}}}}), encoding="utf-8")
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
    fake_run_agent = types.ModuleType("run_agent")
    fake_run_agent.AIAgent = _ToolCallingAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_run_agent)
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})

    adapter = _CaptureAdapter(platform)
    _ToolCallingAgent.first_send = adapter.first_send
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {platform: adapter}
    runner._voice_mode, runner._prefill_messages, runner._ephemeral_system_prompt = {}, [], ""
    runner._reasoning_config, runner._provider_routing, runner._fallback_model = None, {}, None
    runner._session_db, runner._running_agents = None, {}
    runner.session_store = SimpleNamespace(_entries={}, _save=lambda: None)
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner.config = SimpleNamespace(thread_sessions_per_user=False, group_sessions_per_user=False, stt_enabled=False)
    source = SessionSource(platform=platform, chat_id="!room:example.org", chat_type="dm", thread_id="$root")

    result = await runner._run_agent(
        message="what is the cwd", context_prompt="", history=[], source=source,
        session_id="sess-progress", session_key=f"agent:main:{platform.value}:dm:!room:example.org:$root",
        event_message_id="$user-msg")

    assert result["final_response"] == "done"
    assert adapter.sent, "expected at least one progress send"
    for call in adapter.sent:
        assert bool(_flag(call["metadata"])) is flagged, call
        assert call["metadata"]["thread_id"] == "$root", call


# --- "⏳ Working" heartbeat ------------------------------------------------------------------------

class _HeartbeatAdapter:
    def __init__(self, runner):
        self.runner, self.sent, self.edits = runner, [], []

    async def send(self, chat_id, text, **kw):
        self.sent.append(kw.get("metadata"))
        return SendResult(success=True, message_id="$heartbeat")

    async def edit_message(self, chat_id, message_id, text, **kw):
        self.edits.append(message_id)
        self.runner._restart_requested = True  # two ticks are enough: one send, one edit
        return SendResult(success=True, message_id=message_id)


def _run_heartbeat(platform, monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
    runner = object.__new__(gateway_run.GatewayRunner)
    runner._draining = runner._restart_requested = False
    runner._agent_activity_summary = staticmethod(lambda agent: None)
    adapter = _HeartbeatAdapter(runner)
    runner.adapters = {platform: adapter}
    runner.config = runner.hooks = None
    agent = object()
    runner._running_agents = {SESSION_KEY: agent}
    source = SessionSource(platform=platform, chat_id="!room:example.org", chat_type="dm", user_id="u")
    ctx = TurnContext(source=source, session_key=SESSION_KEY, user_config={},
                      _status_thread_metadata={"thread_id": "$root"})
    ctx.agent_holder[0] = agent
    disp = SimpleNamespace(_display_surface_mode=lambda *a, **k: "on",
                           resolve_display_setting=lambda *a, **k: False, user_config={}, platform_key=platform.value)

    asyncio.run(asyncio.wait_for(runner._run_agent_notify_long_running(disp, ctx, [None]), 5))
    return adapter


def test_heartbeat_send_is_flagged_on_matrix_and_its_edit_reuses_the_bubble(monkeypatch):
    adapter = _run_heartbeat(Platform.MATRIX, monkeypatch)

    assert [_flag(m) for m in adapter.sent] == [True]
    assert adapter.sent[0]["thread_id"] == "$root"
    # The adapter keeps an edit of that event an m.notice (tests/plugins/platforms/matrix).
    assert adapter.edits == ["$heartbeat"]


def test_heartbeat_is_not_flagged_on_telegram(monkeypatch):
    adapter = _run_heartbeat(Platform.TELEGRAM, monkeypatch)

    assert [_flag(m) for m in adapter.sent] == [None]


# --- busy acknowledgements ---------------------------------------------------------------------

def _busy_runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner._thread_metadata_for_source = lambda source, anchor=None: {"thread_id": "$root"}
    runner._reply_anchor_for_event = lambda event: event.message_id
    return runner


def _busy_event(platform):
    source = SessionSource(platform=platform, chat_id="!room:example.org", chat_type="dm", user_id="u")
    return MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="$user-msg")


async def _busy_metadata(platform, sender):
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()
    runner = _busy_runner()
    await getattr(runner, sender)(_busy_event(platform), adapter, "⚡ Interrupting current task")
    adapter._send_with_retry.assert_awaited_once()
    return adapter._send_with_retry.await_args.kwargs["metadata"]


@pytest.mark.asyncio
async def test_busy_ack_is_flagged_on_matrix_and_keeps_its_thread():
    metadata = await _busy_metadata(Platform.MATRIX, "_send_busy_ack_reply")

    assert _flag(metadata)
    assert metadata["thread_id"] == "$root"


@pytest.mark.asyncio
async def test_busy_ack_is_not_flagged_on_telegram():
    assert not _flag(await _busy_metadata(Platform.TELEGRAM, "_send_busy_ack_reply"))


@pytest.mark.asyncio
async def test_busy_drain_and_queued_acks_are_flagged_on_matrix():
    runner = _busy_runner()
    runner._delivery_adapter_for = lambda source: adapter
    runner._queue_during_drain_enabled = lambda mode: True
    runner._queue_or_replace_pending_event = lambda key, event: None
    runner._status_action_gerund = lambda: "restarting"
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()
    event = _busy_event(Platform.MATRIX)

    await runner._send_busy_drain_notice(event, SESSION_KEY, "interrupt")
    runner._send_after_commit(adapter, event, "Queued for the next turn")
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert [_flag(c.kwargs["metadata"]) for c in adapter._send_with_retry.await_args_list] == [True, True]


@pytest.mark.asyncio
async def test_busy_answer_replies_stay_conversational_on_matrix():
    """A command's answer sent through the busy path (approval result, skill reply) must still notify."""
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()

    await _busy_runner()._send_busy_reply(_busy_event(Platform.MATRIX), adapter, "✅ Approved")

    assert not _flag(adapter._send_with_retry.await_args.kwargs["metadata"])


# --- real Matrix adapter: what the user must act on still notifies -----------------------------------

def _matrix_adapter():
    """A real ``MatrixAdapter`` whose transport records every outbound ``m.room.message`` content."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"}))
    event_ids = iter(f"$evt{n}" for n in range(1, 100))
    adapter._client = MagicMock()
    adapter._client.send_message_event = AsyncMock(side_effect=lambda *a, **k: next(event_ids))
    return adapter


def _msgtypes(adapter):
    return [call.args[2]["msgtype"] for call in adapter._client.send_message_event.await_args_list]


def _update_target(adapter):
    return gateway_run.GatewayRunner._UpdateTarget(
        pinned_adapter=adapter, chat_id="!room:example.org", session_key=SESSION_KEY,
        metadata={"thread_id": "$root"}, platform=Platform.MATRIX)


@pytest.mark.asyncio
async def test_update_text_prompt_notifies_while_update_output_is_a_notice():
    """Matrix has no update buttons: the typed-answer prompt falls back to text and must notify."""
    adapter = _matrix_adapter()
    runner = object.__new__(gateway_run.GatewayRunner)
    state = SimpleNamespace(persistent=SimpleNamespace(update_prompt_pending=False))
    runner._session_state = lambda key: state
    target = _update_target(adapter)

    await runner._send_update_output(target, "Pulling latest changes...")
    await runner._forward_update_prompt(target, "Overwrite local config?", "n")

    assert _msgtypes(adapter) == ["m.notice", "m.text"]
    prompt = adapter._client.send_message_event.await_args_list[1].args[2]
    assert "Overwrite local config?" in prompt["body"]
    assert prompt["m.relates_to"]["event_id"] == "$root"  # still in the update's thread
    assert state.persistent.update_prompt_pending is True


def _drain_runner(adapter, *, queue: bool):
    runner = _busy_runner()
    runner._draining = True
    runner._delivery_adapter_for = lambda source: adapter
    runner._queue_during_drain_enabled = lambda mode: queue
    runner._status_action_gerund = lambda: "restarting"
    runner.queued = []
    runner._queue_or_replace_pending_event = lambda key, event: runner.queued.append(key)
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize(("queue", "msgtype"), [(True, "m.notice"), (False, "m.text")])
async def test_busy_drain_notice_is_silent_only_when_the_turn_was_queued(queue, msgtype):
    """A rejected turn is dropped: the user has to see it and retry, so it notifies."""
    adapter = _matrix_adapter()
    runner = _drain_runner(adapter, queue=queue)

    await runner._send_busy_drain_notice(_busy_event(Platform.MATRIX), SESSION_KEY, "interrupt")

    assert _msgtypes(adapter) == [msgtype]
    assert runner.queued == ([SESSION_KEY] if queue else [])


async def _running_session_drain(adapter, *, queue: bool, event=None):
    """Drive the runner-level busy path (``_hm_handle_running_session_message``) during a drain."""
    runner = _drain_runner(adapter, queue=queue)
    runner._hm_busy_slash_or_photo = AsyncMock(return_value=(False, None))
    runner._busy_skill_turn = AsyncMock(return_value=(False, None))
    runner._clarify_takeover = lambda event, key: False
    runner._effective_busy_input_mode = lambda source: "interrupt"
    runner._hm_busy_telegram_grace_queue = lambda *a, **k: False
    runner._peek_session_state = lambda key: SimpleNamespace(turn=SimpleNamespace(agent=object()))
    event = event or _busy_event(Platform.MATRIX)
    result = await gateway_run.GatewayRunner._hm_handle_running_session_message(
        runner, event, event.source, SESSION_KEY)
    return runner, result


def _room_messages(adapter):
    """Contents of the ``m.room.message`` events the transport received (reactions etc. excluded)."""
    return [call.args[2] for call in adapter._client.send_message_event.await_args_list
            if call.args[1] == "m.room.message"]


@pytest.mark.asyncio
async def test_running_session_drain_queued_ack_is_a_notice():
    adapter = _matrix_adapter()

    runner, result = await _running_session_drain(adapter, queue=True)

    assert result is None, "the queued ack is sent directly, not as the turn's reply"
    assert _msgtypes(adapter) == ["m.notice"]
    assert runner.queued == [SESSION_KEY]


@pytest.mark.asyncio
async def test_running_session_drain_rejection_reaches_matrix_as_one_text_event():
    """End to end: the handler's rejection goes through the adapter's real reply path to the transport."""
    adapter = _matrix_adapter()
    runner = None

    async def handler(event):
        nonlocal runner
        runner, result = await _running_session_drain(adapter, queue=False, event=event)
        return result

    adapter.set_message_handler(handler)
    with patch.object(adapter, "_keep_typing", new=AsyncMock()):
        await adapter._process_message_background(_busy_event(Platform.MATRIX), SESSION_KEY)

    rejection = t("gateway.busy.drain_rejected", action="restarting")
    sent = _room_messages(adapter)
    assert len(sent) == 1, sent
    assert sent[0]["msgtype"] == "m.text"
    assert rejection in sent[0]["body"]
    assert runner.queued == [], "a rejected turn is never queued"


# --- runner-level queued drain ack on other platforms (behaviour change disclosed in the PR) ----------

@pytest.mark.asyncio
async def test_running_session_drain_queued_ack_on_telegram_is_sent_unflagged_without_notify():
    """Off Matrix/Discord the ack carries neither flag: it is sent like the adapter-level drain ack."""
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()
    event = _busy_event(Platform.TELEGRAM)

    runner, result = await _running_session_drain(adapter, queue=True, event=event)

    assert result is None
    assert runner.queued == [SESSION_KEY]
    adapter._send_with_retry.assert_awaited_once()
    kwargs = adapter._send_with_retry.await_args.kwargs
    assert kwargs["content"] == t("gateway.busy.drain_queued", action="restarting")
    assert kwargs["chat_id"] == event.source.chat_id
    assert kwargs["reply_to"] == event.message_id
    assert not _flag(kwargs["metadata"])
    assert not (kwargs["metadata"] or {}).get("notify")


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.MATRIX, Platform.TELEGRAM])
async def test_running_session_drain_queued_ack_is_not_sent_to_a_bot_peer(platform):
    """#137027: a known bot would read the ack as a new request. The turn is still queued."""
    adapter = MagicMock()
    adapter._send_with_retry = AsyncMock()
    source = SessionSource(platform=platform, chat_id="!room:example.org", chat_type="dm", user_id="bot",
                           is_bot=True)
    event = MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="$bot-msg")

    runner, result = await _running_session_drain(adapter, queue=True, event=event)

    assert result is None
    assert runner.queued == [SESSION_KEY]
    adapter._send_with_retry.assert_not_awaited()
