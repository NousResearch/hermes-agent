"""/interrupt <prompt> (alias /now): interrupt the running turn and send the prompt next.

The command is a gateway-only, interrupt-then-dispatch command: the adapter hands it to
the runner through the serialized active-session command path, and the busy handler keeps
the replacement prompt as the next event ahead of any queued FIFO overflow.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, MessageEvent, SendResult
from gateway.platforms.event import MessageType
from gateway.run import _AGENT_PENDING_SENTINEL
from gateway.session import SessionSource, build_session_key
from hermes_cli.commands import is_interrupt_then_dispatch, resolve_command
from tests.waiting import async_wait_until


def _make_source(user_id: str = "u1") -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id=user_id,
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(text=text, source=_make_source(), message_id="m1")


def _make_runner(running_agent=MagicMock()):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter._discard_text_debounce = MagicMock()
    state = SimpleNamespace(
        turn=SimpleNamespace(agent=running_agent),
        conversation=SimpleNamespace(queued_events=[], one_turn_restore=False),
    )
    runner._peek_session_state = lambda _key: state
    runner._session_state = lambda _key: state
    runner._delivery_adapter_for = lambda _source: adapter
    runner._intake_adapter_for = lambda _source: adapter
    runner._hm_drop_held_input = MagicMock()
    runner._hm_stop_owner_turn = AsyncMock()
    runner._interrupt_and_clear_session = AsyncMock()
    runner._command_turn_admitted = lambda _event, _key: False  # in-process pending slot
    return runner, adapter, state


# Registry / routing ---------------------------------------------------------


def test_registry_declares_gateway_only_interrupt_then_dispatch():
    cmd = resolve_command("interrupt")
    assert cmd is not None
    assert cmd.name == "interrupt"
    assert cmd.aliases == ("now",)
    assert cmd.gateway_only is True
    assert cmd.busy_policy == "interrupt_then_dispatch"
    assert cmd.busy_handler == "interrupt"
    assert resolve_command("now").name == "interrupt"
    assert is_interrupt_then_dispatch("interrupt") is True
    assert is_interrupt_then_dispatch("now") is True


# Busy handler ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_busy_interrupt_interrupts_and_queues_replacement_as_next_event():
    runner, adapter, _state = _make_runner()
    sk = build_session_key(_make_source())
    event = _make_event("/interrupt stop editing files")

    reply = await runner._busy_interrupt_command(event, sk, event.source)

    assert "Interrupted" in reply
    runner._hm_drop_held_input.assert_called_once_with(event)
    runner._hm_stop_owner_turn.assert_awaited_once()
    assert runner._hm_stop_owner_turn.await_args.kwargs["cancel_queued"] is False
    runner._interrupt_and_clear_session.assert_awaited_once()
    kwargs = runner._interrupt_and_clear_session.await_args.kwargs
    assert kwargs["invalidation_reason"] == "interrupt_command"
    assert kwargs["preserve_pending_input"] is True
    assert kwargs["interrupt_background_delegations"] is False
    assert event._interrupt_accepted is True
    assert adapter._pending_messages[sk].text == "stop editing files"
    assert adapter._pending_messages[sk].allow_gateway_control is False


@pytest.mark.asyncio
async def test_busy_interrupt_keeps_existing_followups_and_runs_replacement_first():
    runner, adapter, state = _make_runner()
    sk = build_session_key(_make_source())
    existing_head = _make_event("older queued prompt")
    overflow_tail = _make_event("later queued prompt")
    state.conversation.queued_events = [overflow_tail]
    adapter._pending_messages[sk] = existing_head
    event = _make_event("/interrupt replacement prompt")

    await runner._busy_interrupt_command(event, sk, event.source)

    assert adapter._pending_messages[sk].text == "replacement prompt"
    # The queued head survives, now right behind the replacement, ahead of the older overflow.
    assert [e.text for e in state.conversation.queued_events] == [
        "older queued prompt", "later queued prompt"
    ]

    # Drain order: the replacement turn first, then the existing follow-ups in arrival order.
    replacement = adapter._pending_messages.pop(sk)
    assert replacement.text == "replacement prompt"
    assert runner._promote_queued_event(sk, adapter, replacement) is replacement
    assert adapter._pending_messages[sk].text == "older queued prompt"
    assert [e.text for e in state.conversation.queued_events] == ["later queued prompt"]


@pytest.mark.asyncio
async def test_busy_interrupt_demoted_for_active_subagents_queues_and_explains():
    agent = MagicMock()
    agent._active_children = [object()]
    runner, adapter, _state = _make_runner(running_agent=agent)
    sk = build_session_key(_make_source())
    event = _make_event("/interrupt stop editing files")

    reply = await runner._busy_interrupt_command(event, sk, event.source)

    assert "subagents" in reply
    assert "queued" in reply.lower()
    assert event._interrupt_accepted is False
    runner._hm_stop_owner_turn.assert_not_awaited()
    runner._interrupt_and_clear_session.assert_not_awaited()
    assert adapter._pending_messages[sk].text == "stop editing files"
    assert adapter._pending_messages[sk].allow_gateway_control is False


@pytest.mark.asyncio
async def test_busy_interrupt_demoted_for_compression_queues_and_explains():
    runner, adapter, _state = _make_runner()
    runner._session_has_compression_in_flight = AsyncMock(return_value=True)
    sk = build_session_key(_make_source())
    event = _make_event("/interrupt stop editing files")

    reply = await runner._busy_interrupt_command(event, sk, event.source)

    assert "compression" in reply.lower()
    assert "queued" in reply.lower()
    assert event._interrupt_accepted is False
    runner._hm_stop_owner_turn.assert_not_awaited()
    runner._interrupt_and_clear_session.assert_not_awaited()
    assert adapter._pending_messages[sk].text == "stop editing files"


@pytest.mark.asyncio
async def test_busy_interrupt_without_prompt_returns_usage_without_interrupting():
    runner, adapter, _state = _make_runner()
    sk = build_session_key(_make_source())
    event = _make_event("/interrupt")

    reply = await runner._busy_interrupt_command(event, sk, event.source)

    assert "Usage" in reply
    runner._interrupt_and_clear_session.assert_not_awaited()
    assert getattr(event, "_interrupt_accepted", False) is False
    assert adapter._pending_messages == {}


@pytest.mark.asyncio
async def test_busy_interrupt_pending_sentinel_refuses_and_does_not_queue():
    runner, adapter, _state = _make_runner(running_agent=_AGENT_PENDING_SENTINEL)
    sk = build_session_key(_make_source())
    event = _make_event("/interrupt go fast")

    reply = await runner._busy_interrupt_command(event, sk, event.source)

    assert "starting" in reply.lower()
    runner._interrupt_and_clear_session.assert_not_awaited()
    assert getattr(event, "_interrupt_accepted", False) is False
    assert adapter._pending_messages == {}


# Idle path / alias ----------------------------------------------------------


@pytest.mark.asyncio
async def test_idle_interrupt_sends_payload_as_a_normal_turn():
    runner, _adapter, _state = _make_runner()
    event = _make_event("/now do something else")

    handled, reply = await runner._hm_cmd_interrupt(event, event.source, "sk")

    assert (handled, reply) == (False, None)
    assert event.text == "do something else"


@pytest.mark.asyncio
async def test_idle_interrupt_without_prompt_returns_usage():
    runner, _adapter, _state = _make_runner()
    event = _make_event("/interrupt")

    handled, reply = await runner._hm_cmd_interrupt(event, event.source, "sk")

    assert handled is True
    assert "Usage" in reply


# Adapter handoff ------------------------------------------------------------


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.MATRIX)
        self.sent: list[str] = []
        self.handoff_calls: list[str] = []

    async def connect(self, *, is_reconnect: bool = False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id=f"out-{len(self.sent)}")

    async def _dispatch_active_session_command(self, event, session_key, cmd):
        self.handoff_calls.append(cmd)
        return await super()._dispatch_active_session_command(event, session_key, cmd)


class _Runner:
    def __init__(self, refuse_user: str | None = None):
        self.turn_started = asyncio.Event()
        self.turn_cancelled = asyncio.Event()
        self.refuse_user = refuse_user

    def check(self, user_id, *_args, **_kwargs):
        return user_id in ("owner", "member")

    async def handle(self, event: MessageEvent):
        if event.text.startswith("/"):
            if event.source.user_id == self.refuse_user:
                return f"⛔ You can't run {event.text} here."
            event.accept_interrupt()
            return f"ok {event.text}"
        self.turn_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.turn_cancelled.set()
            raise
        return "done"


def _matrix_event(user_id: str, text: str) -> MessageEvent:
    source = SessionSource(platform=Platform.MATRIX, chat_id="!room:hs", chat_type="group",
                            user_id=user_id, thread_id="$thread")
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source,
                         message_id=f"{user_id}:{text}")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/interrupt keep going", "/now keep going"])
async def test_adapter_routes_interrupt_aliases_through_active_session_handoff(command):
    adapter, runner = _Adapter(), _Runner()
    adapter.set_message_handler(runner.handle)
    adapter.set_authorization_check(runner.check)
    await adapter.handle_message(_matrix_event("owner", "write the report"))
    await asyncio.wait_for(runner.turn_started.wait(), 5)
    task = next(iter(adapter._session_tasks.values()))

    await adapter.handle_message(_matrix_event("owner", command))
    await asyncio.wait_for(runner.turn_cancelled.wait(), 5)
    await asyncio.sleep(0)

    assert adapter.handoff_calls == [command.split()[0][1:]]
    assert runner.turn_cancelled.is_set()
    assert not task.done() or task.cancelled()


@pytest.mark.asyncio
async def test_adapter_refused_interrupt_does_not_cancel_the_running_turn():
    adapter, runner = _Adapter(), _Runner(refuse_user="member")
    adapter.set_message_handler(runner.handle)
    adapter.set_authorization_check(runner.check)
    await adapter.handle_message(_matrix_event("owner", "write the report"))
    await asyncio.wait_for(runner.turn_started.wait(), 5)
    task = next(iter(adapter._session_tasks.values()))

    await adapter.handle_message(_matrix_event("member", "/interrupt keep going"))
    await async_wait_until(lambda: adapter.sent, timeout=5)

    assert adapter.handoff_calls == ["interrupt"]
    assert not runner.turn_cancelled.is_set()
    assert not task.done()
    task.cancel()


# End-to-end through GatewayRunner._handle_message -----------------------------


def _make_full_runner():
    from datetime import datetime
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry

    source = _make_source()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    adapter._pending_messages = {}
    adapter._discard_text_debounce = MagicMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    entry = SessionEntry(
        session_key=build_session_key(source),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner._running_agents = {}
    runner._running_agents_ts = {}
    runner._pending_messages = {}
    runner._pending_approvals = {}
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
    runner._capture_gateway_honcho_if_configured = lambda *args, **kwargs: None
    runner._emit_gateway_run_progress = AsyncMock()
    return runner, adapter, entry


@pytest.mark.asyncio
async def test_handle_message_interrupt_on_busy_session_interrupts_and_queues_prompt():
    runner, adapter, entry = _make_full_runner()
    sk = entry.session_key
    runner._running_agents[sk] = MagicMock()
    runner._interrupt_and_clear_session = AsyncMock()

    event = _make_event("/interrupt switch to the API docs")
    result = await runner._handle_message(event)

    assert "Interrupted" in result
    assert event._interrupt_accepted is True
    runner._interrupt_and_clear_session.assert_awaited_once()
    assert adapter._pending_messages[sk].text == "switch to the API docs"


class _AuthorityRunningAgent:
    def __init__(self):
        self.interrupts = []

    def interrupt(self, *args):
        self.interrupts.append(args)

    def get_activity_summary(self):
        return {}


@pytest.mark.asyncio
async def test_authority_queue_keeps_followups_and_admits_replacement_to_run_first(tmp_path, monkeypatch):
    """The durable FIFO is the real queue: existing follow-ups stay queued behind the replacement,
    which is admitted with intent='redirect' so ``claim_session_input`` picks it first."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import SessionAuthority, initialize_session_authority
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    chat = "15551234567@s.whatsapp.net"
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", chat)
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"session_path": str(tmp_path / "wa")}))
    adapter.gateway_runner, runner.adapters = runner, {Platform.WHATSAPP: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="interrupt")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id=chat, user_id=chat, chat_type="group")
    sk = runner._session_key_for_source(source)
    ref = authority.register(source)
    try:
        for index, text in enumerate(("first queued", "second queued")):
            await authority.admit_native(MessageEvent(text=text, source=source, message_id=f"q{index}"))
        agent = _AuthorityRunningAgent()
        turn = runner._session_state(sk).turn
        turn.agent = agent
        turn.event = MessageEvent(text="running", source=source, message_id="t0", reply_expected=False)

        event = MessageEvent(text="/interrupt replacement prompt", source=source, message_id="i1")
        reply = await runner._busy_interrupt_command(event, sk, source)

        assert reply is None  # the replacement's commit sends the ack
        assert agent.interrupts, "the running turn was not interrupted"
        rows = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
        queued = [(row.payload.get("text"), row.intent, row.status) for row in rows]
        assert queued == [
            ("first queued", "queue", "queued"),
            ("second queued", "queue", "queued"),
            ("replacement prompt", "redirect", "queued"),
        ], queued
        claimed = authority.persistence.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
        assert claimed is not None and claimed.payload.get("text") == "replacement prompt"
    finally:
        for task in list(adapter._background_tasks):
            task.cancel()
        await asyncio.gather(*(list(adapter._background_tasks)), return_exceptions=True)
        runner.session_store.close_all_db_handles()
