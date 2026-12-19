"""A /steer the gateway acknowledged and the agent handed back (``pending_steer``) or still holds
(buffered on the agent) runs once, as the person's literal text, on every gateway host path:
the post-turn busy drain, the content-policy rewind and compression-exhausted reset that evict the
agent, and the kanban card loop. Text starting with ``/`` is still text, never a command."""
import asyncio
import threading

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import AsyncSessionStore, SessionSource, SessionStore, build_session_key
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages


class Adapter(BasePlatformAdapter):
    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, text, **kwargs):
        pass

    async def get_chat_info(self, chat_id):
        return {}


class SteerAgent(InterruptControlMixin):
    """The agent's real steer buffer and drain API, without a model behind it."""

    def __init__(self):
        self._pending_steer = None
        self._pending_steer_lock = threading.Lock()
        self._pending_redirect = None
        self._pending_redirect_lock = threading.Lock()
        self._interrupt_requested = False


def _drain_runner():
    runner = object.__new__(GatewayRunner)
    runner._draining = False
    adapter = Adapter(PlatformConfig(enabled=True), Platform.TELEGRAM)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="steer", user_id="human", chat_type="dm")
    return runner, adapter, source, build_session_key(source)


async def _drain_all(runner, adapter, source, key, result):
    """Every follow-up the post-turn drain hands out, in order, until the queue is empty."""
    delivered = []
    for _ in range(6):
        event, text = await runner._run_agent_drain_pending(result, adapter, source, key)
        if not event and not text:
            break
        delivered.append((event, text))
        result = {"final_response": "done"}
    return delivered


@pytest.mark.asyncio
@pytest.mark.parametrize("steer", ["/help", "/new", "!ls"])
async def test_lone_leftover_steer_is_delivered_as_literal_text(steer):
    runner, adapter, source, key = _drain_runner()
    delivered = await _drain_all(runner, adapter, source, key, {"final_response": "ok", "pending_steer": steer})
    assert [text for _, text in delivered] == [steer]


@pytest.mark.asyncio
async def test_leftover_steer_behind_interrupt_stays_literal_through_the_fifo():
    """Behind interrupt text the steer waits in the FIFO as its own event; replayed, it is the person's
    text (never a command, never a prompt reply) and is delivered, not discarded."""
    runner, adapter, source, key = _drain_runner()
    result = {"final_response": "x", "interrupted": True, "interrupt_message": "replacement",
              "pending_steer": "/help"}
    delivered = await _drain_all(runner, adapter, source, key, result)
    assert [text for _, text in delivered] == ["replacement", "/help"]
    event = delivered[1][0]
    assert event is not None and event.get_command() is None and not event.allow_gateway_control


@pytest.mark.asyncio
async def test_queued_slash_command_text_is_still_discarded():
    """Unchanged: a gateway-control event whose text is a command never becomes agent input."""
    runner, adapter, source, key = _drain_runner()
    runner._enqueue_fifo(key, MessageEvent(text="/help", source=source, message_id="m1"), adapter)
    assert await _drain_all(runner, adapter, source, key, {"final_response": "ok"}) == []


@pytest.mark.asyncio
async def test_lone_steer_after_exhaustion_waits_for_the_reset():
    """A compression-exhausted turn's leftover steer must not run on the exhausted session: it waits in
    the head slot for the adapter's drain after the reset, like a queued event does."""
    runner, adapter, source, key = _drain_runner()
    result = {"failed": True, "compression_exhausted": True, "messages": [], "pending_steer": "/help"}
    assert await runner._run_agent_drain_pending(result, adapter, source, key) == (None, None)
    parked = adapter._pending_messages.get(key)
    assert parked is not None and parked.text == "/help" and parked.get_command() is None
    assert runner._queue_depth(key, adapter=adapter) == 1


def _policy_runner(tmp_path):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = GatewayRunner(GatewayConfig())
    runner.session_store = store
    runner._async_session_store = AsyncSessionStore(store)
    runner._session_db = object()  # agent_persisted defaults True

    async def noop(*args, **kwargs):
        return None

    runner._refresh_agent_cache_message_count = noop
    adapter = Adapter(PlatformConfig(enabled=True), Platform.TELEGRAM)
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="refused", user_id="u", chat_type="dm")
    return runner, adapter, store, source


async def _refuse_turn(runner, store, source):
    entry = store.get_or_create_session(source)
    sid = entry.session_id
    db = store._persistence_for_session_id(sid)
    seed_messages(db, sid, {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                  {"role": "user", "content": "the blocked request", "platform_message_id": "m-9"})
    refused = {"failed": True, "failure_reason": "content_policy_blocked", "failure_retryable": False,
               "final_response": "refusal", "error": "content_policy_blocked: x",
               "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}],
               "history_offset": 0, "last_prompt_tokens": 0}
    await runner._hmwa_persist_turn_transcript(
        event=MessageEvent(text="the blocked request", source=source, message_id="m-9"),
        source=source, session_entry=entry, session_key=entry.session_key, agent_result=refused,
        agent_messages=refused["messages"],
        prepared=runner._PreparedTurn([], "", "the blocked request", None, None, None, sid, "o"),
        response="refusal", agent_failed_early=True, hidden_reasoning_incomplete=False,
        is_context_overflow_failure=False,
    )
    return entry, db


@pytest.mark.parametrize("steer", ["keep it short", "/help"])
def test_content_policy_eviction_carries_the_buffered_steer_to_the_next_turn(tmp_path, steer):
    """A steer accepted during the refused call stays buffered on the agent (the refusal skips the
    finalizer's hand-back). Evicting the agent must not drop it: after the rewind it is queued as the
    next turn, literal text."""
    runner, adapter, store, source = _policy_runner(tmp_path)

    async def check():
        key = build_session_key(source)
        agent = SteerAgent()
        assert agent.steer(steer)
        runner._agent_cache[key] = (agent, "sig")
        entry, db = await _refuse_turn(runner, store, source)
        assert key == entry.session_key and key not in runner._agent_cache  # evicted as before
        rows = [m["content"] for m in transcript_rows(db, entry.session_id) if m["role"] == "user"]
        assert rows == ["hello"]  # the rewind ran
        queued = adapter._pending_messages.get(key)
        assert queued is not None and queued.text == steer and queued.get_command() is None
        assert agent._pending_steer is None
        close_stores_under(db.scope.profile_dir)

    asyncio.run(check())


def test_content_policy_eviction_leaves_a_ticketed_transfer_to_its_owner(tmp_path):
    """A ticketed steer (a queued prompt the authority transferred) is settled by its owner: eviction
    leaves it on the agent, withdrawable, and queues only the ticketless steer."""
    runner, adapter, store, source = _policy_runner(tmp_path)

    async def check():
        key = build_session_key(source)
        agent = SteerAgent()
        agent.steer("transfer", ticket="adm-1")
        agent.steer("typed steer")
        runner._agent_cache[key] = (agent, "sig")
        _entry, db = await _refuse_turn(runner, store, source)
        assert adapter._pending_messages[key].text == "typed steer"
        assert agent.withdraw_steer("adm-1") is True
        close_stores_under(db.scope.profile_dir)

    asyncio.run(check())


from tests.gateway import test_native_fifo_context_exhaustion as fifo

native_fifo = fifo.native  # the shared real-authority fixture, registered here under its own name


@pytest.mark.asyncio
@pytest.mark.parametrize("replayed", [True, False], ids=["request-replayed", "request-not-replayed"])
async def test_exhaustion_reset_carries_the_buffered_steer_to_the_fresh_session(native_fifo, monkeypatch, replayed):
    """Real GatewayRunner, DiscordAdapter and SessionAuthority drain: a steer still buffered on the
    agent when the reset evicts it runs on the fresh session, after the replayed request when there
    is one, and is never parsed as a command."""
    from gateway.session_results import execution_result
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    _event, admission = await fifo._admit(native, "plan my week")
    authority.native_waiters.add(admission.admission_id)  # an adapter task awaits the reply
    agent, queued = SteerAgent(), []

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        agent.steer("/help")
        runner._agent_cache[session_key] = (agent, "sig")
        result = {"failed": True, "compression_exhausted": True, "messages": [],
                  **({} if replayed else {"already_sent": True})}
        execution_result.get()["result"] = result
        await runner._hmwa_compression_exhaustion_reset(result, "copy", entry, session_key, source, event=event)
        slot = adapter._pending_messages.get(session_key)
        queued.extend([slot, *runner._session_state(session_key).conversation.queued_events])
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    expected = ["plan my week", "/help"] if replayed else ["/help"]
    assert [e.text for e in queued] == expected
    assert queued[-1].get_command() is None and agent._pending_steer is None


def _receipt(authority, admission_id):
    """The stored result ``prompt.receipt(include_result=True)`` hands the submitter."""
    from gateway.session_results import admission_result
    saved = admission_result(authority.persistence, admission_id)
    return (saved or {}).get("result") or {}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["content-policy", "exhaustion"])
@pytest.mark.parametrize("prior", ["", "/help"], ids=["no-prior", "same-text-prior"])
async def test_undrained_row_returns_the_buffered_steer_on_its_receipt(native_fifo, monkeypatch, path, prior):
    """A relay or restart-recovered row has no adapter task draining after it, so nothing could run a
    steer queued in the slot. The steer the eviction would drop comes back once, on the receipt the
    submitter reads, and is not also queued. It is its own submission even when the turn already
    handed back the same text; copying the result's hand-back onto the receipt again adds nothing."""
    from gateway.session_results import execution_result
    native = native_fifo
    runner, authority, adapter = native.runner, native.authority, native.adapter
    _event, admission = await fifo._admit(native, "the request")  # no native waiter: nothing drains after
    agent = SteerAgent()

    async def turn(event, source, session_key, run_generation):
        entry = runner.session_store.lookup_by_session_key(session_key)
        agent.steer("/help")
        runner._agent_cache[session_key] = (agent, "sig")
        if path == "exhaustion":
            result = {"failed": True, "compression_exhausted": True, "messages": [], "final_response": "copy",
                      "pending_steer": prior}
            execution_result.get()["result"] = result
            await runner._hmwa_compression_exhaustion_reset(result, "copy", entry, session_key, source, event=event)
        else:
            sid = entry.session_id
            seed_messages(runner.session_store._persistence_for_session_id(sid),
                          sid, {"role": "user", "content": "the request"})
            result = {"failed": True, "failure_reason": "content_policy_blocked", "failure_retryable": False,
                      "final_response": "refusal", "error": "content_policy_blocked: x", "messages": [],
                      "history_offset": 0, "last_prompt_tokens": 0, "pending_steer": prior}
            execution_result.get()["result"] = result
            await runner._hmwa_persist_turn_transcript(
                event=event, source=source, session_entry=entry, session_key=session_key, agent_result=result,
                agent_messages=[], prepared=runner._PreparedTurn([], "", "the request", None, None, None, sid, "o"),
                response="refusal", agent_failed_early=True, hidden_reasoning_incomplete=False,
                is_context_overflow_failure=False)
        runner._defer_past_failed_settlement(dict(result), adapter, source, session_key, None)  # the copy
        assert session_key not in runner._agent_cache  # evicted as before
        assert adapter._pending_messages.get(session_key) is None
        assert not runner._session_state(session_key).conversation.queued_events
        return "copy"

    monkeypatch.setattr(runner, "_handle_message_with_agent", turn)
    await authority._drain(admission.ref)
    assert _receipt(authority, admission.admission_id)["pending_steer"] == f"{prior}\n/help".lstrip("\n")
    assert agent._pending_steer is None  # taken once: nothing left to deliver it a second time


def test_managed_worker_result_frame_carries_the_handed_back_steer_whole():
    """A managed worker (Bot Chat, safe mode, a kanban card past its claim) hands its turn back
    through the result frame; a leftover steer now crosses it intact into the owner's receipt."""
    import io

    from agent.managed_worker import accept_result, encode_frame, read_frame, result_frame
    from gateway.session_results import prepare_result

    steer = "/help " + "x" * 5000  # longer than the frame's 4096-char field bound
    raw = {"final_response": "done", "completed": True, "messages": [], "pending_steer": steer}
    wire = read_frame(io.BytesIO(encode_frame({"type": "result", "result": result_frame(raw)})))
    accepted, usage = accept_result(wire["result"])
    assert accepted["pending_steer"] == steer
    row = {"admission_id": "adm", "payload": {"text": "hi"}}
    _outcome, stored = prepare_result(row, "done", "completed",
                                      {"result": {**accepted, "local_viewer": True}, "usage": usage})
    assert stored["result"]["pending_steer"] == steer
    none, _ = accept_result(result_frame({"final_response": "done", "pending_steer": None}))
    assert "pending_steer" not in none
    with pytest.raises(ValueError):
        accept_result({"final_response": "done", "pending_steer": ["not", "text"]})


@pytest.mark.parametrize("handed_back", [False, True], ids=["steer-buffered", "steer-handed-back"])
def test_refusal_defers_queued_follow_up_past_its_rewind(tmp_path, handed_back):
    """A content-policy refusal's post-turn drain must not start a queued event as a recursive turn:
    it would run on the refused history before the rewind and the eviction. The event waits; after
    settlement the steer (buffered on the agent, or handed back on the result) runs first, then the
    queued request, each once, in the adapter's real drain order."""
    runner, adapter, store, source = _policy_runner(tmp_path)

    async def check():
        key = build_session_key(source)
        agent = SteerAgent()
        if not handed_back:
            assert agent.steer("accepted steer")
        runner._agent_cache[key] = (agent, "sig")
        runner._enqueue_fifo(key, MessageEvent(text="queued request", source=source, message_id="q1"), adapter)
        refused = {"failed": True, "failure_reason": "content_policy_blocked", "failure_retryable": False,
                   "final_response": "refusal", "error": "content_policy_blocked: x", "messages": [],
                   **({"pending_steer": "accepted steer"} if handed_back else {})}
        # The turn's own drain (``_run_agent``): nothing runs ahead of settlement.
        assert await runner._run_agent_drain_pending(refused, adapter, source, key) == (None, None)
        assert agent._pending_steer == (None if handed_back else "accepted steer")
        # Settlement (``_hmwa_persist_turn_transcript``): rewind, eviction, steer carried.
        entry, db = await _refuse_turn(runner, store, source)
        rows = [m["content"] for m in transcript_rows(db, entry.session_id) if m["role"] == "user"]
        assert rows == ["hello"]
        # The adapter's post-handler drain, turn after turn.
        delivered = await _drain_all(runner, adapter, source, key, {"final_response": "ok"})
        assert [text for _, text in delivered] == ["accepted steer", "queued request"]
        assert agent._pending_steer is None and runner._queue_depth(key, adapter=adapter) == 0
        close_stores_under(db.scope.profile_dir)

    asyncio.run(check())
