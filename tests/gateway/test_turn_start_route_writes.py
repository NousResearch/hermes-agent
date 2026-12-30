"""Invariant: a turn's session resolve does not commit the route row on its own when the turn's crash
marker rewrites that same row moments later. The marker write carries resolve's activity touch, so
the row is written once before the agent runs; a turn that writes no marker still persists the touch
before the agent runs.

Real ``GatewayRunner`` and real SQLite session store; only the agent run is stubbed.
"""
import asyncio
import json
import threading
from datetime import timedelta

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _AGENT_PENDING_SENTINEL
from gateway.session import SessionSource
from persistence.sqlite.gateway.routing import SQLiteRoutingRepository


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


@pytest.mark.asyncio
@pytest.mark.parametrize("private_reply", [False, True])
async def test_turn_start_writes_the_route_row_once_with_the_touch(monkeypatch, private_reply):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    adapter = _Adapter()
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="tester")
    event = MessageEvent(text="hello", message_type=MessageType.TEXT, source=source, message_id="m1")
    store = runner.session_store
    entry = store.get_or_create_session(source)  # an existing chat
    key = entry.session_key
    with store._lock:
        store._entries[key].updated_at -= timedelta(hours=2)
        stale = store._entries[key].updated_at
    store._save_entry(key)

    writes = []
    real_upsert = SQLiteRoutingRepository.upsert_routing_entry

    def upsert(self, session_key, entry_json, *, routing_scope=""):
        if session_key == key:
            writes.append(json.loads(entry_json))
        return real_upsert(self, session_key, entry_json, routing_scope=routing_scope)

    monkeypatch.setattr(SQLiteRoutingRepository, "upsert_routing_entry", upsert)
    monkeypatch.setattr(GatewayRunner, "_reply_is_private", lambda self, ev: private_reply)

    async def _no_pins(self, *_a, **_k):  # prompt pins write the row too; they are not under test
        return None

    monkeypatch.setattr(GatewayRunner, "_persist_prompt_pins", _no_pins)
    at_agent = {}

    async def _run_agent(**_kwargs):
        rows = store._routing_persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
        at_agent["row"], at_agent["writes"] = json.loads(rows[key]), list(writes)
        return {"final_response": "answer", "messages": [], "api_calls": 1}

    runner._run_agent = _run_agent
    runner._session_state(key).turn.agent = _AGENT_PENDING_SENTINEL
    generation = runner._begin_session_run_generation(key)
    try:
        await asyncio.wait_for(runner._handle_message_with_agent(event, source, key, generation), 30)
    except Exception:
        pass  # post-run bookkeeping on the stub result is not under test
    assert at_agent, "the agent never ran"
    # The touch is durable before the agent runs, marker or not.
    assert at_agent["row"]["updated_at"] > stale.isoformat()
    if private_reply:
        assert not at_agent["row"].get("active_turn_token")
    else:
        # Every route write before the agent carries the turn's crash marker: none is a touch-only commit.
        assert at_agent["writes"] and all(w.get("active_turn_token") for w in at_agent["writes"])


def test_a_lookup_joining_another_keeps_the_plain_touch_in_memory_too(tmp_path, monkeypatch):
    """``persist_touch=False`` holds for a caller that joins another caller's in-flight lookup of the
    same route: neither commits a touch-only row; the joiner's touch still lands in memory. The owner
    is an internal lookup (no touch), so only the joiner can advance ``updated_at``."""
    from gateway.config import GatewayConfig as _Config
    from gateway.session import SessionStore

    store = SessionStore(sessions_dir=tmp_path / "sessions", config=_Config())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c2", chat_type="dm", user_id="u2")
    key = store.get_or_create_session(source).session_key
    with store._lock:
        store._entries[key].updated_at -= timedelta(hours=2)
        stale = store._entries[key].updated_at
    store._save_entry(key)

    writes = []
    real_upsert = SQLiteRoutingRepository.upsert_routing_entry

    def upsert(self, session_key, entry_json, *, routing_scope=""):
        if session_key == key:
            writes.append(entry_json)
        return real_upsert(self, session_key, entry_json, routing_scope=routing_scope)

    monkeypatch.setattr(SQLiteRoutingRepository, "upsert_routing_entry", upsert)
    owner_in, release = threading.Event(), threading.Event()
    real_impl = SessionStore._get_or_create_session_impl

    def held_impl(self, *args, **kwargs):
        owner_in.set()
        assert release.wait(10)
        return real_impl(self, *args, **kwargs)

    monkeypatch.setattr(SessionStore, "_get_or_create_session_impl", held_impl)
    results: dict = {}

    def call(name, **kwargs):
        try:
            results[name] = store.get_or_create_session(source, **kwargs)
        except BaseException as exc:  # a thread's failure must fail the test
            results[name] = exc

    owner = threading.Thread(target=call, args=("owner",), kwargs={"touch_activity": False})
    owner.start()
    assert owner_in.wait(10)
    flight = store._inflight_sessions[key]
    joined = threading.Event()

    class _Done(threading.Event):
        def wait(self, timeout=None):
            joined.set()
            return super().wait(timeout)

    done = _Done()
    flight.event = done
    joiner = threading.Thread(target=call, args=("joiner",), kwargs={"persist_touch": False})
    joiner.start()
    assert joined.wait(10)  # the joiner is parked on the owner's flight
    release.set()
    owner.join(10)
    joiner.join(10)
    assert not owner.is_alive() and not joiner.is_alive()
    assert all(getattr(results.get(n), "session_key", None) == key for n in ("owner", "joiner")), results
    assert writes == []
    with store._lock:
        assert store._entries[key].updated_at > stale  # the joiner's own in-memory touch
