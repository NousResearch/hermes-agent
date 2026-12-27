"""A prompt raised after the platform adapter was rebuilt goes through the live replacement.

The reconnect watcher replaces a platform's adapter instance while a turn (or an update watch)
is still running. The retired instance has no bot: an approval card, clarify question or update
prompt sent through the adapter captured when the turn started fails "Not connected", and the
gated command waits out its whole approval timeout with no card in the chat (#138133).
"""

from __future__ import annotations

import asyncio
import json
import queue
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

# Module level on purpose: gateway.run's import side effects stat the checkout's git dir, which the
# fixture-scoped home-I/O guard would refuse inside a test.
import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.base import SendResult
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext

SESSION = "agent:main:telegram:dm:111"


class _Adapter:
    """Records every prompt; a retired instance answers like a bot-less Telegram adapter."""

    typed_command_prefix = "/"

    def __init__(self, name: str, connected: bool = True) -> None:
        self.name, self.connected, self.calls = name, connected, []

    def pause_typing_for_chat(self, chat_id: str) -> None:
        return None

    def _result(self, what: str) -> SendResult:
        self.calls.append(what)
        return SendResult(success=True, message_id=f"{self.name}-1") if self.connected else SendResult(
            success=False, error="Not connected")

    async def send_exec_approval(self, **_kw: Any) -> SendResult:
        return self._result("card")

    async def send_update_prompt(self, **_kw: Any) -> SendResult:
        return self._result("update_prompt")

    async def send(self, chat_id: str, text: str, **_kw: Any) -> SendResult:
        return self._result("text")


def _bare_runner(adapter, platform=Platform.TELEGRAM) -> gateway_run.GatewayRunner:
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.adapters = {platform: adapter}
    runner.config = None
    runner.hooks = None
    return runner


def test_turn_approval_card_goes_through_the_replacement_adapter(tmp_path, monkeypatch):
    """Wire the turn the way ``_run_agent_inner`` does, rebuild the adapter, then raise an approval."""
    (tmp_path / "config.yaml").write_text("display: {}")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr("gateway.platforms.base_exec_approval.approval_timeout_seconds", lambda: 300)
    retired, live = _Adapter("old"), _Adapter("new")
    runner = _bare_runner(retired)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="111", chat_type="dm", user_id="111")
    ctx = TurnContext(source=source, session_key=SESSION, user_config={}, _run_still_current=lambda: True)
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, ctx

    async def wire_then_rebuild():
        runner._run_agent_bind_turn_wiring(ctx, turn, source, None, False)
        retired.connected = False  # the reconnect watcher retires it and publishes a new instance
        runner.adapters[Platform.TELEGRAM] = live

    asyncio.run(wire_then_rebuild())
    turn._schedule = lambda coro, _label: SimpleNamespace(result=lambda timeout=None, _r=asyncio.run(coro): _r)
    turn._close_native_stream_boundary = lambda _why: None

    turn._approval_notify_sync({"command": "rm -rf /x", "description": "delete", "request_id": "req-1"})

    assert live.calls == ["card"], "the approval card must reach the live adapter"
    assert retired.calls == [], "nothing may go through the retired, bot-less adapter"


def test_update_prompt_after_reconnect_reaches_the_replacement(tmp_path):
    """An update watch outlives a reconnect: its prompt must be sent by the adapter registered NOW."""
    retired, live = _Adapter("old"), _Adapter("new")
    runner = _bare_runner(retired)
    runner._session_state = lambda key: SimpleNamespace(persistent=SimpleNamespace())
    (tmp_path / ".update_pending.json").write_text(json.dumps(
        {"platform": "telegram", "chat_id": "111", "user_id": "111", "session_key": SESSION}))

    async def scenario():
        with patch("gateway.run._hermes_home", tmp_path):
            target = runner._resolve_update_target(runner._update_paths())
            retired.connected = False
            runner.adapters[Platform.TELEGRAM] = live
            await runner._forward_update_prompt(target, "Restore local changes?", "y")
            await target.send("update finished")

    asyncio.run(scenario())
    assert live.calls == ["update_prompt", "text"]
    assert retired.calls == []


def test_long_running_heartbeat_after_reconnect_reaches_the_replacement(monkeypatch):
    """The "still working" heartbeat loop outlives a reconnect: each tick sends through the adapter
    registered NOW, not the bot-less instance the turn started with."""
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
    retired, live = _Adapter("old"), _Adapter("new")
    runner = _bare_runner(retired)
    runner._draining = runner._restart_requested = False
    runner._agent_activity_summary = staticmethod(lambda agent: None)
    agent = object()
    runner._running_agents = {SESSION: agent}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="111", chat_type="dm", user_id="111")
    ctx = TurnContext(source=source, session_key=SESSION, user_config={})
    ctx.agent_holder[0] = agent
    disp = SimpleNamespace(_display_surface_mode=lambda *a, **k: "on",
                           resolve_display_setting=lambda *a, **k: False, user_config={}, platform_key="telegram")
    for adapter in (retired, live):
        async def send_then_stop(chat_id, text, _send=adapter.send, **kw):
            runner._restart_requested = True  # one heartbeat is enough, whichever adapter sent it
            return await _send(chat_id, text, **kw)

        adapter.send = send_then_stop

    async def scenario():
        task = asyncio.ensure_future(runner._run_agent_notify_long_running(disp, ctx, [None]))
        await asyncio.sleep(0)  # the loop resolved its adapter and is sleeping out the first interval
        retired.connected = False
        runner.adapters[Platform.TELEGRAM] = live
        await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    assert live.calls == ["text"], "the heartbeat must reach the live adapter"
    assert retired.calls == []


class _ProgressAdapter:
    """An editable-bubble adapter: records the bubbles it sends and the edits of them.

    A retired instance (``connected=False``) answers like a bot-less one: every send/edit fails
    retryable ("Not connected") once the reconnect watcher has replaced it.
    """

    MAX_MESSAGE_LENGTH = 4000

    def __init__(self, name: str, connected: bool = True) -> None:
        self.name, self.connected = name, connected
        self.sent: list[dict[str, Any]] = []
        self.edits: list[dict[str, Any]] = []
        self.edit_attempted = asyncio.Event()

    async def send(self, chat_id: str, content: str, reply_to=None, metadata=None, **_kw: Any) -> SendResult:
        self.sent.append({"chat_id": chat_id, "text": content, "metadata": metadata})
        if not self.connected:
            return SendResult(success=False, error="Not connected", retryable=True)
        return SendResult(success=True, message_id=f"{self.name}-{len(self.sent)}")

    async def edit_message(
        self, chat_id: str, message_id: str, content: str, *, finalize: bool = False, metadata=None, **_kw: Any
    ) -> SendResult:
        self.edits.append({"chat_id": chat_id, "message_id": message_id, "text": content, "metadata": metadata})
        self.edit_attempted.set()
        if not self.connected:
            return SendResult(success=False, error="Not connected", retryable=True)
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        return None


def _progress_turn(retired):
    """A turn whose real ``send_progress_messages`` loop drains ``ctx.progress_queue``."""
    runner = _bare_runner(retired, platform=Platform.DISCORD)
    source = SessionSource(
        platform=Platform.DISCORD, chat_id="648", chat_type="channel", thread_id="thread-1"
    )
    ctx = TurnContext(
        source=source, progress_queue=queue.Queue(), progress_grouping="grouped",
        _progress_metadata={"thread_id": "thread-1"}, _status_chat_id="648",
        _run_still_current=lambda: True,
    )
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, ctx
    return runner, ctx, turn


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for the progress lane")
        await asyncio.sleep(0.02)


def test_progress_edit_across_a_connection_gap_retries_through_the_replacement():
    """The tool-progress bubble outlives a reconnect.

    Its edit is refused retryably while the old adapter is bot-less, then retried through the
    adapter registered NOW — same bubble, same chat/thread target, every line once, in order.
    """

    async def scenario():
        retired, live = _ProgressAdapter("old"), _ProgressAdapter("new")
        runner, ctx, turn = _progress_turn(retired)
        task = asyncio.ensure_future(turn.send_progress_messages())
        try:
            ctx.progress_queue.put("💻 terminal: pwd")
            await _wait_until(lambda: retired.sent)  # the bubble itself, opened on the old adapter
            retired.connected = False  # the bot is gone; no replacement published yet
            ctx.progress_queue.put("🔍 web_search: alpha")
            ctx.progress_queue.put("📄 read_file: beta")
            await _wait_until(lambda: retired.edit_attempted.is_set())  # refused retryably: still owed
            runner.adapters[Platform.DISCORD] = live  # the reconnect watcher publishes the new instance
            ctx.progress_queue.put("🖥️ terminal: gamma")
            await _wait_until(lambda: live.edits)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        # The bubble settles on the live adapter: every line once, in order, still on the id the
        # retired instance minted (a reconnect replaces the transport, not the message).
        assert live.edits[-1] == {
            "chat_id": "648", "message_id": "old-1",
            "text": "💻 terminal: pwd\n🔍 web_search: alpha\n📄 read_file: beta\n🖥️ terminal: gamma",
            "metadata": {"thread_id": "thread-1"},
        }, "the retry must edit the SAME bubble on the live adapter, all lines once, in order"
        assert live.sent == [], "a replacement must not re-post the bubble it can already edit"
        assert [e["text"] for e in retired.edits] == [
            "💻 terminal: pwd\n🔍 web_search: alpha\n📄 read_file: beta"
        ], "the lines buffered during the gap stay on the bubble, none dropped"
        assert {e["message_id"] for e in (*live.edits, *retired.edits)} == {"old-1"}

    asyncio.run(scenario())


def test_new_progress_bubble_after_reconnect_is_sent_by_the_replacement():
    """A content reset closes the bubble, so the next tool opens a NEW one — through the
    adapter registered now, still threaded on the turn's own target."""

    async def scenario():
        retired, live = _ProgressAdapter("old"), _ProgressAdapter("new")
        runner, ctx, turn = _progress_turn(retired)
        task = asyncio.ensure_future(turn.send_progress_messages())
        try:
            ctx.progress_queue.put("💻 terminal: pwd")
            await _wait_until(lambda: retired.sent)
            retired.connected = False
            runner.adapters[Platform.DISCORD] = live
            ctx.progress_queue.put(("__reset__",))  # the assistant's commentary landed above the bubble
            ctx.progress_queue.put("🔍 web_search: alpha")
            ctx.progress_queue.put("📄 read_file: beta")
            await _wait_until(lambda: live.sent)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert live.sent == [{
            "chat_id": "648",
            "text": "🔍 web_search: alpha\n📄 read_file: beta",
            "metadata": {"thread_id": "thread-1"},
        }], "the new bubble must be sent by the live adapter, on the turn's thread target"
        assert [b["text"] for b in retired.sent] == ["💻 terminal: pwd"]

    asyncio.run(scenario())


def _wire_status_onto_live_loop(turn) -> None:
    """Schedule inline: the sender only hops onto the gateway loop, it never awaits the result."""
    turn._schedule = lambda coro, _label: asyncio.ensure_future(coro)


def test_interim_commentary_bubble_after_reconnect_reaches_the_replacement():
    """Control for the other sender on this turn: the commentary/status lane is bound to a
    resolver (``bind_status_adapter``), so its next bubble already lands on the replacement."""

    async def scenario():
        retired, live = _ProgressAdapter("old"), _ProgressAdapter("new")
        runner, ctx, turn = _progress_turn(retired)
        ctx._status_thread_metadata = {"thread_id": "thread-1"}
        ctx.bind_status_adapter(lambda: runner._delivery_adapter_for(ctx.source))
        _wire_status_onto_live_loop(turn)

        retired.connected = False
        runner.adapters[Platform.DISCORD] = live
        turn._send_status_text("working on it", ctx._status_thread_metadata, "interim send")
        await asyncio.sleep(0)  # let the scheduled send run

        assert live.sent == [{
            "chat_id": "648", "text": "working on it", "metadata": {"thread_id": "thread-1"},
        }]
        assert retired.sent == [], "nothing may go through the retired, bot-less adapter"

    asyncio.run(scenario())

