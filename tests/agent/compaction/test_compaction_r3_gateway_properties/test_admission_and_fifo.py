"""Zero-mock properties for admission across compaction route changes, and the busy-session FIFO.

Replaces ``tests/gateway/test_api_session_compression_exhaustion.py``,
``test_automation_compression_media.py``, ``test_completion_admission_compression_race.py`` and
``test_fifo_overflow_rescue.py``. Every example runs in its own ``HERMES_HOME`` (a fresh profile
``state.db``) with the real ``GatewayRunner``, ``SessionStore``, ``SessionAuthority`` (built by the real
``initialize_session_authority`` or its constructor over the profile's store), ``APIServerAdapter``,
``AIAgent``, ``TurnRunner`` and the real delegation ledger (``_persist_dispatch``/``_persist_completion``).

* FIFO (``_enqueue_fifo``/``_promote_queued_event``/``_rescue_orphaned_overflow``): a state machine of
  arrivals, post-turn drains, orphaning exits and stray rescues; whatever ran, in order, is exactly the
  arrival order, nothing runs twice, and slot + overflow always hold the rest in order.
* API compression exhaustion keeps the addressed id (the next admission is accepted) while a messaging
  route under the same exhaustion rotates; a session-chat re-run adopts its failed attempt's bare DM row,
  a fresh admission never adopts, and completed tool evidence always stays in view.
* A producer completion after compression moved the route to a child is admitted to the logical root's
  ledger (a lost-ACK redelivery finds the same row); after a released photo input it is admitted without
  media.
* A completion queued behind a busy turn, then a route change (compression, /new, /resume, none) and a
  failing owner-row read: never strands (consumed into the compression tip or left retryable), never
  crosses a user boundary.

Stand-ins, only at process/network boundaries:

* ``_Transport``: a real ``BasePlatformAdapter`` subclass whose ``send`` records instead of reaching a chat
  platform (Telegram stands in for the legacy Discord adapter, whose SDK is not installed here).
* ``FakeLLMServer``: the loopback model URL the real ``AIAgent`` is built against (no turn calls it).
* The drain parks on the root session's real ``claim_gate`` lock, which the test takes the way a concurrent
  claimer would, so the admitted rows stay observable (no ``_schedule`` replacement).
* ``_failing_owner_read``: a call-through wrapper on the ONE real ``persistence.sessions`` instance of the
  runner that raises for the owner id (and delegates every other read) -- a transient SQLite read failure
  has no real trigger here that spares the other rows the same code path reads.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import tempfile
from collections import deque
from pathlib import Path

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from agent.subagents import background as ad
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

_SEQ = itertools.count()
_SLOW = settings(deadline=None, phases=[Phase.explicit, Phase.reuse, Phase.generate])


def _slow(examples: int, **kwargs) -> settings:
    """Real stores and loops per example: modest counts, shrinking off."""
    return settings(_SLOW, max_examples=examples, **kwargs)


@contextlib.contextmanager
def _env(**values: str):
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


@contextlib.contextmanager
def _profile(**config):
    """A fresh profile home per example: its own config.yaml and state.db, bound as the active home."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        cfg = {"telemetry": {"shared_metrics": {"enabled": False, "send": False, "offer_version": OFFER_VERSION}},
               "auxiliary": {"title_generation": {"enabled": False}}, **config}
        (home / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        with _env(HERMES_HOME=str(home), TELEGRAM_ALLOWED_USERS="42"):
            token = set_hermes_home_override(home)
            try:
                yield home
            finally:
                from gateway.status import flush_runtime_status

                # The runtime status writer lands its file before the home is removed.
                flush_runtime_status(10.0)
                reset_hermes_home_override(token)


class _Transport(BasePlatformAdapter):
    def __init__(self) -> None:
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)
        self.sent: list[str] = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "private"}


def _close_runner(runner: GatewayRunner) -> None:
    from persistence_assembly import close_stores_under

    runner.session_store.close_all_db_handles()
    runner.close_all_session_db_handles()
    close_stores_under(Path(os.environ["HERMES_HOME"]))


@pytest.fixture(scope="module")
def llm():
    with FakeLLMServer() as srv:
        yield srv


# --- the busy-session FIFO: arrival order survives orphaned overflow ---------------------------------


class FifoMachine(RuleBasedStateMachine):
    """One session's slot (``adapter._pending_messages``) and overflow (``queued_events``) under the real
    runner methods. Model: ``queue`` is every accepted-but-not-run message in arrival order."""

    KEY = "agent:main:telegram:dm:fifo"

    def __init__(self) -> None:
        super().__init__()
        self.runner = GatewayRunner.__new__(GatewayRunner)
        self.adapter = _Transport()
        self.source = SessionSource(platform=Platform.TELEGRAM, chat_id="fifo", chat_type="dm", user_id="42")
        self.arrived = 0
        self.ran: list[int] = []
        self.queue: deque[int] = deque()
        self.busy = False

    def _event(self) -> MessageEvent:
        n, self.arrived = self.arrived, self.arrived + 1
        return MessageEvent(text=f"m{n}", message_type=MessageType.TEXT, source=self.source, message_id=str(n))

    def _run(self, event: MessageEvent) -> None:
        self.ran.append(int(event.message_id))

    def _slot(self):
        return self.adapter._pending_messages.get(self.KEY)

    def _overflow(self) -> list[int]:
        return [int(e.message_id) for e in (self.runner._overflow_queue(self.KEY) or [])]

    @precondition(lambda self: self.busy)
    @rule()
    def message_while_busy(self):
        event = self._event()
        self.runner._enqueue_fifo(self.KEY, event, self.adapter)
        self.queue.append(int(event.message_id))
        assert event._gateway_accepted is True

    @precondition(lambda self: not self.busy)
    @rule()
    def message_while_idle(self):
        """The idle-arrival site: rescue the oldest orphan as this turn, then enqueue the new arrival."""
        event = self._event()
        _FIFO_COVERAGE[min(len(self.queue), 2)] += 1  # 0 none, 1 one orphan, 2 the next one is staged
        rescued = self.runner._rescue_orphaned_overflow(self.KEY, self.adapter)
        if self.queue:
            assert rescued is not None and int(rescued.message_id) == self.queue.popleft()
            self._run(rescued)
            self.runner._enqueue_fifo(self.KEY, event, self.adapter)
            self.queue.append(int(event.message_id))
        else:
            assert rescued is None and self._slot() is None, "nothing to rescue leaves the slot alone"
            self._run(event)
        self.busy = True

    @precondition(lambda self: self.busy)
    @rule()
    def turn_completes(self):
        """The post-turn drain: the slot's event runs next and the overflow head is staged behind it."""
        pending = self.runner._promote_queued_event(self.KEY, self.adapter,
                                                    self.adapter.get_pending_message(self.KEY))
        if pending is None:
            self.busy = False
            return
        assert int(pending.message_id) == self.queue.popleft()
        self._run(pending)

    @precondition(lambda self: self.busy)
    @rule()
    def busy_window_ends_without_promotion(self):
        """/stop, a turn exception or a generation bump: the slot's follow-up ran, the promotion site
        never did, so the overflow is orphaned behind an empty slot."""
        pending = self.adapter.get_pending_message(self.KEY)
        if pending is not None:
            assert int(pending.message_id) == self.queue.popleft()
            self._run(pending)
        self.busy = False

    @precondition(lambda self: self.busy and self._slot() is not None)
    @rule()
    def rescue_while_the_slot_is_occupied(self):
        slot, overflow = self._slot(), self._overflow()
        assert self.runner._rescue_orphaned_overflow(self.KEY, self.adapter) is None
        assert self._slot() is slot and self._overflow() == overflow, "an occupied slot means promotion owns it"

    @invariant()
    def arrival_order_holds_and_nothing_runs_twice(self):
        slot = self._slot()
        stored = ([int(slot.message_id)] if slot is not None else []) + self._overflow()
        assert stored == list(self.queue), (stored, self.queue)
        assert self.ran + list(self.queue) == list(range(self.arrived)), (self.ran, self.queue)
        if self.busy and self.queue:
            assert slot is not None, "a busy session's next turn sits in the slot, where the drain looks"


_FIFO_COVERAGE = [0, 0, 0]
FifoMachine.TestCase.settings = settings(max_examples=150, stateful_step_count=30, deadline=None)
test_fifo_runs_every_message_once_in_arrival_order = FifoMachine.TestCase


def test_fifo_machine_reached_every_rescue_shape():
    """Runs after the machine (file order): idle arrivals met no orphan, one, and two or more."""
    assert all(_FIFO_COVERAGE), _FIFO_COVERAGE


@settings(max_examples=40, deadline=None)
@given(orphans=st.integers(0, 4), occupied=st.booleans())
@example(orphans=2, occupied=False)
@example(orphans=1, occupied=False)
def test_rescue_runs_the_oldest_orphan_and_stages_the_next(orphans, occupied):
    """The idle-arrival rescue, directly: with the slot occupied nothing moves; otherwise the oldest
    orphan is this turn, the next one waits in the slot and the new arrival queues behind the rest
    (or takes the free slot when there was a single orphan)."""
    machine = FifoMachine()
    key, adapter, runner = machine.KEY, machine.adapter, machine.runner
    events = [machine._event() for _ in range(orphans + 2)]
    for event in events[:orphans]:
        runner._session_state(key).conversation.queued_events.append(event)
    if occupied:
        adapter._pending_messages[key] = events[orphans]
    rescued = runner._rescue_orphaned_overflow(key, adapter)
    if occupied or not orphans:
        assert rescued is None
        assert machine._slot() is (events[orphans] if occupied else None)
        assert machine._overflow() == list(range(orphans))
        return
    runner._enqueue_fifo(key, events[-1], adapter)
    waiting = [*range(1, orphans), int(events[-1].message_id)]
    assert int(rescued.message_id) == 0
    assert [int(machine._slot().message_id), *machine._overflow()] == waiting


# --- API session: compression exhaustion keeps the id; the re-run adopts its failed DM row -----------


@contextlib.contextmanager
def _api_owner():
    """A real runner, its profile authority and the API server adapter bound to both."""
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.session_authority import SessionAuthority

    runner = GatewayRunner(GatewayConfig())
    persistence = runner.session_store._scoped_persistence()
    instance = f"api-{next(_SEQ)}"
    authority = SessionAuthority(runner, profile_id="default", instance_id=instance,
                                 epoch=persistence.runtime.begin_epoch(instance_id=instance),
                                 persistence=persistence)
    runner.session_authority = authority
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    adapter._session_db = persistence
    runner.adapters = {Platform.API_SERVER: adapter}
    try:
        yield runner, authority, adapter
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()
        _close_runner(runner)


@_slow(6)
@given(reason=st.sampled_from(["context_overflow", "compression_failed", "payload_too_large"]),
       copy=st.text(alphabet="abcxyz ", min_size=1, max_size=12))
def test_api_session_keeps_its_id_after_compression_exhaustion(reason, copy):
    """The auto-reset of a bot's DM rotates an exhausted route to a fresh id; for an API conversation that
    would refuse every later request to the id its caller addresses (``admission_conflict``)."""
    from gateway.session_api_turn import admit_api_turn

    exhausted = {"failed": True, "compression_exhausted": True, "failure_reason": reason, "messages": []}
    with _profile(), _api_owner() as (runner, authority, adapter):
        sid = f"dm-{next(_SEQ)}"
        admit_api_turn(adapter, session_id=sid, user_message="disk status?", conversation_history=[])
        source = authority.sessions[sid].source
        route = runner.session_store._generate_session_key(source)
        response, entry = asyncio.run(runner._hmwa_compression_exhaustion_reset(
            exhausted, copy, runner.session_store.lookup_by_session_key(route), route, source))
        assert (response, entry.session_id) == (copy, sid)
        _, ref, row = admit_api_turn(adapter, session_id=sid, user_message="next", conversation_history=[])
        assert ref.session_id == sid and row["status"] == "queued"
        # Contrast: a bot peer's DM under the same exhaustion does rotate (the reset is real).
        chat = SessionSource(platform=Platform.TELEGRAM, chat_id=f"c{next(_SEQ)}", chat_type="dm", user_id="42",
                             is_bot=True)
        before = runner.session_store.get_or_create_session(chat)
        _, after = asyncio.run(runner._hmwa_compression_exhaustion_reset(
            exhausted, copy, before, before.session_key, chat))
        assert after.session_id != before.session_id


def _agent(base_url: str, persistence):
    from run_agent import AIAgent

    return AIAgent(base_url=base_url, api_key="sk-fake", provider="custom", model="fake-model", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"], persistence=persistence)


_words = st.text(alphabet="abcdefgh", min_size=1, max_size=10)


@_slow(10, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(earlier=st.lists(st.tuples(_words, _words), max_size=2), tools=st.integers(0, 2),
       rerun=st.booleans(), seeded=st.booleans())
@example(earlier=[("earlier", "ok")], tools=0, rerun=True, seeded=False)
@example(earlier=[], tools=1, rerun=True, seeded=True)
def test_session_chat_rerun_adopts_only_its_bare_failed_row(llm, earlier, tools, rerun, seeded):
    """The re-run's history ends with the DM its failed attempt persisted: the turn adopts that row
    (``_pending_cli_user_message``) instead of sending a second copy. A fresh admission never adopts,
    and completed tool work behind the DM (``user -> assistant(tool_calls) -> tool``) stays in view."""
    from bots.failure_reasons import RETRY_RESUME, result_retry_action
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_api_turn import admit_api_turn, api_execution, prepare_api_execution
    from gateway.turn_context import TurnContext

    dm = "Create exactly one draft and return its ID."
    history: list[dict] = []
    for user, reply in earlier:
        history += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]
    history.append({"role": "user", "content": dm})
    for i in range(tools):
        call = f"call_{i}"
        history += [{"role": "assistant", "content": None, "tool_calls": [
            {"id": call, "type": "function", "function": {"name": "create_draft", "arguments": "{}"}}]},
            {"role": "tool", "content": f"Created draft {70 + i}.", "tool_call_id": call}]
    with _profile(), _api_owner() as (runner, authority, adapter):
        sid = f"chat-{next(_SEQ)}"
        db = authority.persistence
        if seeded:
            seed_session(db, sid, "api_server")
            seed_messages(db, sid, *history)
            history = conversation(db, sid)
            # Realistic state after the next provider request exhausted its retries (a resumable 429).
            assert db.messages.latest_conversation_role(sid) == ("tool" if tools else "user")
            assert result_retry_action({"failed": True, "failure_reason": "rate_limit",
                                        "error": "429 Too Many Requests"}) == RETRY_RESUME
        _, ref, row = admit_api_turn(adapter, session_id=sid, user_message=dm, conversation_history=history,
                                     resume_unanswered_turn=rerun)
        agent = _agent(llm.base_url, db)
        turn = TurnRunner(runner, TurnContext(message=dm, session_id=sid, session_key="api"))
        token = api_execution.set(prepare_api_execution(authority, ref, row["payload"]))
        try:
            rows, _, _ = turn._load_turn_history(agent, False)
        finally:
            api_execution.reset(token)
    contents = [r.get("content") for r in rows]
    adopted = vars(agent).get("_pending_cli_user_message")
    prefix = [text for pair in earlier for text in pair]
    if rerun and tools == 0:
        assert contents == prefix and adopted is not None and adopted["content"] == dm
    else:
        assert adopted is None, "a fresh admission, or one behind completed tool work, never adopts"
        assert contents[:len(prefix) + 1] == [*prefix, dm]
    for i in range(tools):
        assert any(r.get("role") == "tool" and r.get("content") == f"Created draft {70 + i}." for r in rows), rows


# --- producer completions after compression and after released media ---------------------------------


async def _messaging_owner():
    from gateway.session_authority import initialize_session_authority

    runner = GatewayRunner(GatewayConfig())
    adapter = _Transport()
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id=f"owner-{next(_SEQ)}")
    runner._wire_adapter_handlers(adapter)
    return runner, authority, adapter.build_source(chat_id="42", chat_type="dm", user_id="42")


async def _admit_human(runner, authority, event):
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home

    with native_callback(runner, event, get_hermes_home()):
        return await authority.admit_native(event)


def _completion(key: str, name: str, parent: str) -> dict:
    event = {"type": "async_delegation", "session_key": key, "delegation_id": name, "summary": name,
             "status": "completed", "dispatched_at": 1.0, "parent_session_id": parent}
    ad._persist_dispatch(event)
    ad._persist_completion(event, {"status": "completed", "summary": name})
    return event


@_slow(6)
@given(hops=st.integers(0, 2), pin=st.sampled_from(["root", "tip"]), photo=st.booleans())
@example(hops=1, pin="tip", photo=False)
@example(hops=0, pin="root", photo=True)
def test_completion_is_admitted_to_the_logical_root_without_stale_media(hops, pin, photo):
    """A producer completion pinned to any session of a compression chain lands in the logical root's
    admission ledger (never a child's), its lost-ACK redelivery finds that same admission, and a text
    completion after a released photo input carries no media."""
    from gateway.platforms.base import get_image_cache_dir
    from gateway.session_automation import completion_admission
    from gateway.session_ingress_media import release_admission_media
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    async def scenario():
        runner, authority, source = await _messaging_owner()
        live = task = None
        try:
            kwargs = {}
            if photo:
                image = get_image_cache_dir() / f"photo-{next(_SEQ)}.png"
                image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
                kwargs = {"message_type": MessageType.PHOTO, "media_urls": [str(image)], "media_types": ["image/png"]}
            receipt = await _admit_human(runner, authority, MessageEvent(
                text="human", source=source, message_id="human", **kwargs))
            root = receipt.ref.session_id
            live = authority.sessions[root]
            await live.claim_gate.acquire()  # free, so no suspension: the drain waits behind it
            task = live.task
            db = authority.persistence
            if photo:  # what the drain does with a finished photo turn
                started = db.admissions.claim(epoch=authority.epoch, session_id=root)
                db.admissions.settle(epoch=authority.epoch, admission_id=started.admission_id,
                                     generation=started.generation, outcome="completed")
                assert release_admission_media(authority_persistence(authority), started.admission_id) == 1
            key = runner.session_store._generate_session_key(source)
            chain = [root]
            for hop in range(hops):
                child = f"{root}-c{hop}"
                db.lineage.publish_compression_child(
                    chain[-1], CompressionChild(session_id=child, source="telegram"),
                    [NewMessage.from_live({"role": "user", "content": f"summary {hop}"})],
                    require_compression_lease=False)
                assert runner.session_store.advance_compression_session(key, chain[-1], child) is not None
                chain.append(child)
            event = _completion(key, f"done-{next(_SEQ)}", chain[-1] if pin == "tip" else root)
            assert await runner._deliver_async_delegation_group([event]) is True
            rows = db.admissions.list(session_id=root, pending_only=False)
            assert [r.request_id for r in rows][:1] == ["human"] and len(rows) == 2, rows
            assert event["delegation_id"] in rows[-1].payload["text"]
            assert "media" not in rows[-1].payload["native_text_v1"]
            for child in chain[1:]:
                assert db.admissions.list(session_id=child, pending_only=False) == []
            assert completion_admission(runner, event)["admission_id"] == rows[-1].admission_id
            assert task is not None and not task.done(), "the drain stayed parked: nothing ran the rows"
        finally:
            if task is not None:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if live is not None and live.claim_gate.locked():
                live.claim_gate.release()
            _close_runner(runner)

    with _profile():
        asyncio.run(scenario())


# --- a queued completion across a route change and a failing owner read -------------------------------


def _failing_owner_read(sessions, owner: str, faults: list[str]) -> None:
    """Call-through wrapper on the one real ``sessions`` instance: the owner row read fails."""
    real = sessions.get

    def get(session_id):
        if session_id == owner:
            faults.append(session_id)
            raise RuntimeError("transient SQLite session-row read failure")
        return real(session_id)

    sessions.get = get


@_slow(12)
@given(route_change=st.sampled_from(["compression", "new", "resume", "unchanged"]), transient=st.booleans())
@example(route_change="compression", transient=True)
@example(route_change="unchanged", transient=True)
def test_queued_completion_keeps_its_result_or_the_user_boundary(route_change, transient):
    """A completion accepted behind a busy turn (its durable row ``delivered``), then the route moves:
    compression -> it is consumed into the tip, or, if the owner read fails, left retryable (never
    stranded delivered-but-unconsumed); /new and /resume -> it never crosses that user boundary;
    unchanged -> the admission proof delivers it to the owner without another read."""
    from gateway.run import _profile_runtime_scope

    with _profile() as home, _profile_runtime_scope(home):
        runner = GatewayRunner(GatewayConfig(sessions_dir=home / "sessions"))
        store = runner.session_store
        adapter = _Transport()
        runner.adapters[Platform.TELEGRAM] = adapter
        try:
            entry = store.get_or_create_session(SessionSource(
                platform=Platform.TELEGRAM, chat_id=f"post-{next(_SEQ)}", chat_type="dm", user_id="42"))
            owner, db = entry.session_id, store.persistence
            seed_session(db, f"worker-{owner}", "subagent", model_config={"_delegate_from": owner})

            async def refuse(event):
                raise AssertionError("the busy guard must keep the completion queued")

            adapter.set_message_handler(refuse)
            adapter._active_sessions[entry.session_key] = asyncio.Event()
            event = {"type": "async_delegation", "delegation_id": f"queued-{owner}", "session_key": entry.session_key,
                     "parent_session_id": f"worker-{owner}", "dispatched_at": 1.0, "status": "completed",
                     "summary": "completed result"}
            ad._persist_dispatch(event)
            ad._persist_completion(event, {"status": "completed", "summary": event["summary"]})
            assert asyncio.run(runner._deliver_completion_notification("completed result", event)) is True
            assert ad.get_durable_delegation(event["delegation_id"])["delivery_state"] == "delivered"
            queued = adapter.get_pending_message(entry.session_key)
            assert queued is not None and queued.internal and not adapter.sent
            assert queued.metadata["gateway_session_id"] == queued.metadata["gateway_proven_session_id"] == owner

            tip = f"tip-{owner}"
            if route_change == "compression":
                seed_session(db, tip, "telegram", parent_session_id=owner)
                db.sessions.end(owner, "compression")
                assert store.advance_compression_session(entry.session_key, owner, tip) is not None
            elif route_change == "new":
                assert store.reset_session(entry.session_key) is not None
            elif route_change == "resume":
                seed_session(db, f"other-{owner}", "telegram")
                assert store.switch_session(entry.session_key, f"other-{owner}", expected_session_id=owner) is not None
            faults: list[str] = []
            if transient:
                _failing_owner_read(runner.persistence.sessions, owner, faults)
            resolved = asyncio.run(runner._hmwa_resolve_session(queued, queued.source))
            state = ad.get_durable_delegation(event["delegation_id"])["delivery_state"]
            target = None if resolved is None else resolved[1].session_id
        finally:
            store.close_all_db_handles()
            runner.close_all_session_db_handles()
    if route_change == "unchanged":
        assert (target, state) == (owner, "delivered"), "a failing read never revokes a proven owner"
    elif route_change == "compression" and not transient:
        assert (target, state) == (tip, "delivered")
    elif route_change == "compression":
        assert faults == [owner]
        assert target == tip or state == "pending", "the completion vanished while its row stayed delivered"
    else:  # /new or /resume: never delivered into the new conversation; an unconfirmed owner is retried
        assert target is None
        assert state == ("pending" if transient else "delivered") and faults == ([owner] if transient else [])
