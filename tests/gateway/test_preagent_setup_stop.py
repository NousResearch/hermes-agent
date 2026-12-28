"""Invariant (#138358): a turn still in pre-agent setup (session resolve, turn prepare,
``agent:start`` hooks) is ended by /stop, and by its own deadline, instead of holding the
session's slot and the durable FIFO behind it forever.

Real ``GatewayRunner`` + real ``BasePlatformAdapter`` subclass; only the setup step that hangs is
replaced, since any unbounded await there is the bug's trigger.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL
from gateway.session import SessionSource


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)

    @property
    def name(self):
        return "telegram"

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "private"}


def _wedged_turn(monkeypatch, timeout: str, step: str = "_hmwa_resolve_session"):
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", timeout)
    adapter = _Adapter()
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="tester")
    event = MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="m1")
    key = adapter._event_session_key(event)
    entered = asyncio.Event()

    async def _hang(*_args, **_kwargs):
        entered.set()
        await asyncio.Event().wait()  # an await nothing ever completes

    if step == "_hmwa_resolve_session":
        runner._hmwa_resolve_session = _hang
    else:  # setup runs up to a step just before the agent; only that step hangs
        async def _resolved(event, source):
            return source, SimpleNamespace(session_id="s1", session_key=key), key

        async def _prepared(*_args, **_kwargs):
            return runner._PreparedTurn(
                history=[], context_prompt="", message_text="hello", persist_user_message=None,
                persist_user_timestamp=None, persist_user_display_kind=None), []
        runner._hmwa_resolve_session, runner._hmwa_prepare_turn = _resolved, _prepared
        setattr(runner, step, _hang)
    state = runner._session_state(key)
    state.turn.agent = _AGENT_PENDING_SENTINEL  # the claim _handle_message makes before setup
    generation = runner._begin_session_run_generation(key)
    task = asyncio.ensure_future(runner._handle_message_with_agent(event, source, key, generation))
    return runner, source, key, task, entered


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["_hmwa_resolve_session", "_persist_prompt_pins"])
async def test_stop_ends_a_turn_wedged_in_setup(monkeypatch, step):
    runner, source, key, task, entered = _wedged_turn(monkeypatch, "600", step)  # deadline far away
    await asyncio.wait_for(entered.wait(), 5)

    await runner._interrupt_and_clear_session(key, source, interrupt_reason="stop", invalidation_reason="stop_command")

    # Past the short grace the turn returns (no second reply: /stop's own answers the user), so
    # whatever awaits it, the session's FIFO drain included, settles and moves on.
    assert await asyncio.wait_for(task, 15) is None
    assert not task.cancelled()
    assert runner._peek_session_state(key).turn.setup_stop is None


@pytest.mark.asyncio
async def test_stop_during_setup_builds_no_agent_and_later_input_still_runs(monkeypatch):
    """A /stop that lands while setup is still running (inside the grace, so setup finishes on its
    own) ends the turn there: no agent is built for it. The next message is a new turn and runs."""
    runner, source, key, task, entered = _wedged_turn(monkeypatch, "600", "_persist_prompt_pins")
    release = asyncio.Event()

    async def _slow_pins(*_args, **_kwargs):
        entered.set()
        await release.wait()

    runner._persist_prompt_pins = _slow_pins
    agent_runs: list[str] = []

    async def _run_agent(**kwargs):
        agent_runs.append(kwargs["message"])
        return {"final_response": "answer", "messages": [], "api_calls": 1}

    runner._run_agent = _run_agent
    await asyncio.wait_for(entered.wait(), 5)
    await runner._interrupt_and_clear_session(key, source, interrupt_reason="stop", invalidation_reason="stop_command")
    release.set()  # setup finishes well inside the stop grace

    assert await asyncio.wait_for(task, 15) is None
    assert agent_runs == []

    later = runner._begin_session_run_generation(key)
    runner._session_state(key).turn.agent = _AGENT_PENDING_SENTINEL
    try:
        await asyncio.wait_for(runner._handle_message_with_agent(
            MessageEvent(text="later", message_type=MessageType.TEXT, source=source, message_id="m2"),
            source, key, later), 15)
    except Exception:
        pass  # post-run bookkeeping on the stub result is not under test; the agent run is
    assert len(agent_runs) == 1


@pytest.mark.asyncio
async def test_stop_latched_for_the_claim_before_setup_builds_no_agent(monkeypatch):
    """/stop between turns latches on the session authority for the claim the queue admits next
    (its reply saw no active task). That turn ends in setup with the not-processed notice instead
    of building an agent that would only obey the latch once built."""
    import gateway.session_authorities as authorities
    runner, _source, key, task, _entered = _wedged_turn(monkeypatch, "600", "_persist_prompt_pins")
    task.cancel()
    agent_runs: list[str] = []

    async def _run_agent(**kwargs):
        agent_runs.append(kwargs["message"])
        return {"final_response": "answer", "messages": [], "api_calls": 1}

    async def _pins(*_args, **_kwargs):
        return None

    runner._run_agent, runner._persist_prompt_pins = _run_agent, _pins
    monkeypatch.setattr(authorities, "active_authority",
                        lambda _runner: SimpleNamespace(pending_stops={"owner-sid": 7}))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="tester")
    event = MessageEvent(text="queued", message_type=MessageType.TEXT, source=source, message_id="m3")
    event._claimed_owner = ("owner-sid", 7)
    generation = runner._begin_session_run_generation(key)
    runner._session_state(key).turn.agent = _AGENT_PENDING_SENTINEL

    reply = await asyncio.wait_for(runner._handle_message_with_agent(event, source, key, generation), 15)

    assert agent_runs == []
    assert reply == "Stopped before this turn started. Your message was not processed."


@pytest.mark.asyncio
async def test_setup_past_its_deadline_ends_with_a_visible_notice(monkeypatch):
    runner, _source, key, task, entered = _wedged_turn(monkeypatch, "0.2")
    await asyncio.wait_for(entered.wait(), 5)

    reply = await asyncio.wait_for(task, 15)

    assert "Turn setup stalled" in reply and "resend" in reply  # never dropped silently
    assert runner._peek_session_state(key).turn.setup_stop is None


@pytest.mark.asyncio
async def test_a_stalled_setup_is_a_failed_turn_so_goal_never_grades_the_resend_notice(monkeypatch):
    """The stalled notice is the turn's reply, not its answer: with ``/goal`` active the judge must
    not grade "Turn setup stalled … Please resend" and queue a continuation into a setup that may
    hang again. ``_turn_failed`` reads the owner's captured result, as for any turn that never ran."""
    from gateway.session_results import execution_result
    captured: dict = {}
    token = execution_result.set(captured)  # the owner's capture around _handle_message
    try:
        _runner, _source, _key, task, entered = _wedged_turn(monkeypatch, "0.2")
        await asyncio.wait_for(entered.wait(), 5)
        reply = await asyncio.wait_for(task, 15)
        assert "Turn setup stalled" in reply
        assert GatewayRunner._turn_failed(), captured
    finally:
        execution_result.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True])
async def test_ended_setup_never_reenters_stalled_session_lookup(monkeypatch, stop):
    monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "600" if stop else "0.2")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    runner = GatewayRunner(config=GatewayConfig())
    runner.adapters = {Platform.TELEGRAM: _Adapter()}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42")
    if stop:
        event = runner._loop_tick_event(source, "hello", "claim", "loop-owner", quiet=False)
    else:
        event = MessageEvent(text="hello", source=source)
    completed = []

    async def complete(*, session_entry, turn_id, final_response, **kwargs):
        completed.append((session_entry.session_id, turn_id, final_response))

    monkeypatch.setattr(runner, "_post_turn_loop_completion", complete)
    key = runner._session_key_for_source(source)
    entered = asyncio.Event()
    lookups = []

    async def resolve(source, **kwargs):
        lookups.append(source)
        if len(lookups) == 1:
            entered.set()
            await asyncio.Event().wait()
        raise AssertionError("post-turn lookup would wait on the same worker")

    monkeypatch.setattr(runner.async_session_store, "get_or_create_session", resolve)
    task = asyncio.create_task(runner._handle_message(event))
    await asyncio.wait_for(entered.wait(), 5)
    if stop:
        stop_setup = runner._session_state(key).turn.setup_stop
        assert stop_setup and stop_setup()
    reply = await asyncio.wait_for(task, 5)
    assert lookups == [source]
    assert not runner._is_session_running(key)
    if stop:
        assert completed == [("loop-owner", "claim", "")]
        assert reply is None
    else:
        assert reply and "Turn setup stalled" in reply


@pytest.mark.asyncio
async def test_stop_during_setup_ack_fences_the_waiting_followup(monkeypatch):
    import time
    from unittest.mock import AsyncMock

    from gateway.session_authority import initialize_session_authority

    monkeypatch.setenv("HERMES_SESSION_STALL_TIMEOUT", "60")
    monkeypatch.setenv("HERMES_GATEWAY_BUSY_ACK_ENABLED", "true")
    runner = GatewayRunner(config=GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="42")
    event = MessageEvent(text="follow-up", source=source)
    key = runner._session_key_for_source(source)
    turn = runner._session_state(key).turn
    turn.agent = _AGENT_PENDING_SENTINEL
    turn.started_ts = time.time() - 400
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=False)
    runner._hm_busy_preempt = AsyncMock(return_value=False)
    runner._hm_post_admission_consume = AsyncMock(return_value=(False, None))
    sending, release = asyncio.Event(), asyncio.Event()
    committed = []

    async def slow_send(*args):
        sending.set()
        await release.wait()

    async def capture(event, fence, after_prepare=None):
        await release.wait()
        fence()
        committed.append(event.text)
        return SimpleNamespace(status="terminal")

    monkeypatch.setattr(authority, "_admit_native", capture)
    monkeypatch.setattr(runner, "_send_busy_ack_reply", slow_send)
    task = asyncio.create_task(runner._hm_admit_to_fifo(authority, event, source, key, True))
    await asyncio.wait_for(sending.wait(), 5)
    authority.fence_route(key)
    release.set()
    assert await asyncio.wait_for(task, 5) == (True, None)
    assert committed == []


@pytest.mark.asyncio
async def test_a_viewers_stop_ends_setup_and_the_message_stays_in_the_chat(monkeypatch, tmp_path):
    """Desktop's Stop goes through the session authority, not /stop: it must end a turn still loading its
    references too, and the accepted message is stored rather than dropped with the turn."""
    import gateway.run_turn_setup_guard as guard
    from gateway.session import SessionStore
    from persistence_assembly import close_stores_under
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from tests.fixtures.storage_read import transcript_rows
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit

    monkeypatch.setattr(guard, "STOP_GRACE_S", 0.05)
    db, authority = _authority(tmp_path, monkeypatch)
    runner, source, key, task, entered = _wedged_turn(monkeypatch, "600", "_persist_prompt_pins")
    store = runner.session_store = SessionStore(tmp_path / "sessions", GatewayConfig())
    sid = store.get_or_create_session(source).session_id

    async def _resolved(event, source):
        return source, SimpleNamespace(session_id=sid, session_key=key), key
    runner._hmwa_resolve_session = _resolved
    await asyncio.wait_for(entered.wait(), 5)

    from gateway import session_finite
    claimed, release = asyncio.Event(), asyncio.Event()

    async def _execute(*_args):
        claimed.set()
        await release.wait()
        return "done"
    monkeypatch.setattr(session_finite, "execute_finite_admission", _execute)
    authority.runner._peek_session_state = lambda _route: runner._peek_session_state(key)
    authority.runner._cached_agent_for = lambda _route: None  # setup: no agent yet
    with db:
        await _submit(authority, "stopped")
        await asyncio.wait_for(claimed.wait(), 5)
        await authority.interrupt(ACTOR, REF, authority._handle(REF).execution_generation)
        try:
            await asyncio.wait_for(asyncio.shield(task), 10)
        finally:
            release.set()
            await asyncio.wait_for(authority.sessions["s"].task, 5)

    handle = store._persistence_for_session_id(sid)
    rows = [(m["role"], m["content"], m["display_metadata"]["content_refused"]["notice"])
            for m in transcript_rows(handle, sid, TranscriptRead(view=TranscriptView.DISPLAY))]
    close_stores_under(handle.scope.profile_dir)
    assert rows == [("user", "hello", "Stopped before this turn started. Your message was not processed.")]
