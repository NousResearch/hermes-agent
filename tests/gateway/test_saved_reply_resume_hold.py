"""A turn whose reply is saved but not yet delivered is recovered once, not answered twice."""

import asyncio
import os
import threading
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest

from gateway import delivery_ledger as ledger
from gateway.config import GatewayConfig, Platform
from gateway.relay.obligation_replay import resolve_obligation_adapter
from gateway.session import SessionEntry, SessionStore
from persistence_assembly import store_exists
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source

SESSION_KEY = "agent:main:telegram:dm:chat"


def pending_session(runner, session_key=SESSION_KEY, chat_id="chat"):
    entry = SessionEntry(
        session_key=session_key,
        session_id="sid-" + chat_id,
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=make_restart_source(chat_id=chat_id),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries[session_key] = entry
    return entry


def save_reply(session_key=SESSION_KEY, *, oid="owed", state="pending"):
    ledger.record_obligation(
        obligation_id=oid, session_key=session_key, platform="telegram", chat_id="chat",
        thread_id=None, content="the answer",
    )
    if state == "attempting":
        ledger.mark_attempting(oid)
    elif error := {"failed": "send_path_degraded", "flood": "flood_control:60", "held": ledger.PEER_WAIT_ERROR}.get(state):
        ledger.mark_failed(oid, error)


def read(oid="owed"):
    holder = raw_holder(storage_handle(ledger._scope().profile_dir))
    with holder._read_ctx() as conn:
        return dict(conn.execute("SELECT * FROM delivery_obligations WHERE obligation_id=?", (oid,)).fetchone())


def resume_runner():
    runner, adapter = make_restart_runner()
    adapter.handle_message = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    return runner, adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["pending", "attempting", "failed", "flood"])
async def test_auto_resume_leaves_a_session_whose_reply_is_still_owed(state):
    runner, adapter = resume_runner()
    answered = pending_session(runner)
    save_reply(state=state)

    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 0
    await asyncio.sleep(0)

    adapter.handle_message.assert_not_awaited()
    assert answered.resume_pending


@pytest.mark.asyncio
async def test_auto_resume_still_runs_for_a_session_with_no_saved_reply():
    runner, adapter = resume_runner()
    pending_session(runner)
    save_reply("agent:main:telegram:dm:other")

    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 1
    await asyncio.sleep(0)

    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_auto_resume_runs_again_once_the_saved_reply_is_delivered():
    runner, _ = resume_runner()
    pending_session(runner)
    save_reply()
    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 0

    ledger.mark_delivered("owed")

    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("started, answers", [(timedelta(minutes=1), False), (timedelta(minutes=-1), True), (None, True)])
async def test_only_the_turn_a_held_reply_answers_is_not_resumed(tmp_path, monkeypatch, started, answers):
    """A reply that waits for its contact can be older than the interrupted turn; no recorded start counts as its own."""
    runner, _ = resume_runner()
    runner.session_store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    entry = pending_session(runner)
    save_reply(state="held")
    entry.resume_pending, entry.active_turn_token = False, "turn"
    entry.active_turn_started_at = datetime.now().astimezone() + started if started else None
    assert runner.session_store.mark_resume_pending(SESSION_KEY)
    assert SessionEntry.from_dict(entry.to_dict()).resume_turn_started_at == entry.active_turn_started_at

    monkeypatch.setattr(ledger, "_owner_alive", lambda *_: False)  # the process that saved it is gone
    assert [row["adopted"] for row in await runner._claim_pending_obligations()] == [True]
    assert runner.session_store.lookup_by_session_key(SESSION_KEY).resume_pending is not answers
    # Without that clear (a store that could not write it) the owed reply itself still decides.
    entry.resume_pending, entry.resume_reason = True, "restart_interrupted"
    entry.resume_turn_started_at = entry.active_turn_started_at
    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == (0 if answers else 1)


def test_owed_reply_probe_creates_nothing():
    assert ledger.pending_resume_sessions() == set()
    assert not store_exists(ledger._scope())

    save_reply()
    assert ledger.pending_resume_sessions() == {SESSION_KEY}


@pytest.mark.asyncio
async def test_auto_resume_runs_while_this_process_is_writing_another_reply():
    """The probe reads on its own connection: an unrelated ledger write in flight on another
    thread (a reply being recorded or marked delivered) must not cancel the resume pass."""
    runner, adapter = resume_runner()
    pending_session(runner)
    save_reply("agent:main:telegram:dm:other")

    held, release = threading.Event(), threading.Event()

    def writer():
        with ledger._DB_LOCK:
            held.set()
            release.wait(10)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert held.wait(10)
        assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 1
    finally:
        release.set()
        thread.join(10)
    await asyncio.sleep(0)

    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_auto_resume_is_deferred_when_the_ledger_cannot_be_read(monkeypatch):
    import persistence_assembly
    from persistence.core.errors import StoreContention

    runner, adapter = resume_runner()
    answered = pending_session(runner)
    save_reply()

    def unreadable(*_args, **_kwargs):
        raise StoreContention("database is locked")

    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", unreadable)
    assert runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM) == 0
    await asyncio.sleep(0)

    adapter.handle_message.assert_not_awaited()
    assert answered.resume_pending


def test_a_failed_save_leaves_the_resume_flag_set_and_a_later_clear_survives_reload(tmp_path, monkeypatch):
    config = GatewayConfig()
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=config)
    store._db = None
    runner = Mock(session_store=store)
    with store._lock:
        store._ensure_loaded_locked()
    entry = pending_session(runner)
    store._save()

    save = store._save_sessions_json
    monkeypatch.setattr(store, "_save_sessions_json", Mock(side_effect=OSError("disk unavailable")))
    with pytest.raises(OSError, match="disk unavailable"):
        store.clear_resume_pending(entry.session_key)
    assert entry.resume_pending
    assert entry.resume_reason == "restart_interrupted"

    monkeypatch.setattr(store, "_save_sessions_json", save)
    assert store.clear_resume_pending(entry.session_key)
    assert not entry.resume_pending

    loaded = SessionStore(sessions_dir=store.sessions_dir, config=config)
    loaded._db = None
    with loaded._lock:
        loaded._ensure_loaded_locked()
    assert not loaded._entries[entry.session_key].resume_pending


def orphan_and_expire_flood_wait():
    """The row's owner died and the platform's wait has passed: the next boot claims it."""
    holder = raw_holder(storage_handle(ledger._scope().profile_dir))
    holder._execute_write(
        lambda conn: conn.execute(
            "UPDATE delivery_obligations SET owner_pid=NULL, owner_started_at=NULL, adapter_profile=NULL, "
            "updated_at=updated_at-120"
        )
    )


@pytest.mark.asyncio
async def test_a_boot_claimed_flood_row_keeps_its_wait_when_no_adapter_can_send_it():
    runner, _ = resume_runner()
    save_reply(state="flood")
    orphan_and_expire_flood_wait()
    (row,) = ledger.sweep_recoverable(deliverable_targets={("telegram", None)})
    assert read()["state"] == "attempting" and read()["owner_pid"] == os.getpid()

    # The adapter went away between the claim and the dispatch.
    runner.adapters = {}
    assert await resolve_obligation_adapter(runner, row) is None

    released = read()
    assert (released["state"], released["attempts"], released["last_error"]) == ("failed", 0, "flood_control:60")
    assert ledger.pending_retries()[0]["not_before"] > released["updated_at"]


def test_clear_resume_pending_uses_reconciled_route(tmp_path, monkeypatch):
    """A recovered DB route must win over a stale sessions.json copy during clear."""
    import json

    from persistence.core.errors import StoreContention

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    stale = pending_session(Mock(session_store=store))
    store._entries.clear()
    newer = SessionEntry.from_dict({**stale.to_dict(), "session_id": "sid-newer"})
    routing_store = store._routing_persistence
    assert routing_store is not None
    routing_store.routing.replace_routing_entries(
        {SESSION_KEY: json.dumps(newer.to_dict())}, routing_scope=store._routing_scope()
    )
    store.sessions_dir.mkdir(parents=True, exist_ok=True)
    (store.sessions_dir / "sessions.json").write_text(
        json.dumps({SESSION_KEY: stale.to_dict()}), encoding="utf-8"
    )

    real_load = routing_store.routing.load_routing_entries

    def unavailable(**_kwargs):
        raise StoreContention("temporarily unavailable")

    monkeypatch.setattr(routing_store.routing, "load_routing_entries", unavailable)
    store._ensure_loaded()
    assert store._routing_db_loaded is False
    assert store._entries[SESSION_KEY].session_id == stale.session_id

    # The routing DB recovers before clear_resume_pending reconciles and persists.
    monkeypatch.setattr(routing_store.routing, "load_routing_entries", real_load)
    assert store.clear_resume_pending(SESSION_KEY) is True

    current = store._entries[SESSION_KEY]
    persisted = json.loads(
        real_load(routing_scope=store._routing_scope())[SESSION_KEY]
    )
    assert current.session_id == newer.session_id
    assert current.resume_pending is False
    assert persisted["session_id"] == newer.session_id
    assert persisted["resume_pending"] is False
