"""A handoff into a Telegram DM topic never undoes a /new that finished while it was suspended."""

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from gateway.config import HomeChannel, Platform
from gateway.session import build_session_key
from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.gateway.test_telegram_topic_mode import _make_event, _make_source
from tests.gateway.test_telegram_topic_session_switch import CHAT, THREAD, _bound_session, _bound_topic, _entry


@pytest.mark.asyncio
async def test_handoff_suspended_after_its_switch_does_not_undo_a_newer_reset(tmp_path):
    """/new moves the route and writes its binding without a topic publication: a handoff that
    switched before it and binds after it must not restore the handed-off session."""
    db, runner = _bound_topic(tmp_path, "cli-session", "fresh")
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM, chat_id=CHAT, name="Test DM", thread_id=THREAD)
    runner.adapters[Platform.TELEGRAM].create_handoff_thread = AsyncMock(return_value=None)
    runner._handle_message = AsyncMock(return_value="handoff ok")
    key = build_session_key(_make_source(thread_id=THREAD))
    routes = {}

    def reset(k):
        routes[k] = "fresh"
        return _entry(k, "fresh")

    peek = runner.session_store.peek_session_id.side_effect
    runner.session_store.peek_session_id.side_effect = lambda k: routes.get(k) or peek(k)
    runner.async_session_store.reset_session = AsyncMock(side_effect=reset)
    runner.session_store._entries = {}
    runner._hm_stop_owner_turn = AsyncMock()
    runner._cleanup_old_agent_for_reset = AsyncMock()
    runner._fire_session_reset_hooks = AsyncMock()
    repoint, parked, release = runner._handoff_repoint, asyncio.Event(), asyncio.Event()

    async def park_after_repoint(*args):
        entry = await repoint(*args)
        parked.set()
        await release.wait()
        return entry

    runner._handoff_repoint = park_after_repoint
    handoff = asyncio.create_task(runner._process_handoff(
        {"id": "cli-session", "title": "CLI work", "handoff_platform": "telegram"}))
    await asyncio.wait_for(parked.wait(), 10)
    await runner._handle_reset_command(_make_event("/new", thread_id=THREAD))
    assert runner.session_store.peek_session_id(key) == _bound_session(db) == "fresh"
    release.set()

    with pytest.raises(RuntimeError, match="switched to another session"):
        await asyncio.wait_for(handoff, 10)
    assert runner.session_store.peek_session_id(key) == _bound_session(db) == "fresh"
    runner._handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reset_during_handoff_bind_is_not_overwritten_by_it(tmp_path, monkeypatch):
    """A /new that switches the route while a handoff holds the bind lock (route checked, write not
    yet done) binds after it: the topic ends on the /new session and the handoff fails (#156538)."""
    from gateway import run_topics

    db, runner = _bound_topic(tmp_path, "cli-session", "fresh")
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM, chat_id=CHAT, name="Test DM", thread_id=THREAD)
    runner.adapters[Platform.TELEGRAM].create_handoff_thread = AsyncMock(return_value=None)
    runner._handle_message = AsyncMock(return_value="handoff ok")
    key = build_session_key(_make_source(thread_id=THREAD))
    routes, reset_done = {}, asyncio.Event()

    def reset(k):
        routes[k] = "fresh"
        reset_done.set()
        return _entry(k, "fresh")

    peek = runner.session_store.peek_session_id.side_effect
    runner.session_store.peek_session_id.side_effect = lambda k: routes.get(k) or peek(k)
    runner.async_session_store.reset_session = AsyncMock(side_effect=reset)
    runner.session_store._entries = {}
    runner._hm_stop_owner_turn = AsyncMock()
    runner._cleanup_old_agent_for_reset = AsyncMock()
    runner._fire_session_reset_hooks = AsyncMock()
    checked, go, reached = threading.Event(), threading.Event(), threading.Event()
    lookup, record = db.routing.get_topic_binding_for_session, runner._record_telegram_topic_binding

    class _ObservedLock:  # marks /new reaching its bind while the handoff holds the lock
        def __init__(self):
            self.inner = threading.Lock()

        def locked(self):
            return self.inner.locked()

        def __enter__(self):
            if self.inner.locked():
                reached.set()
            self.inner.acquire()

        def __exit__(self, *exc):
            self.inner.release()

    def record_reset_binding(source, entry, **kw):  # /new's unguarded binding write, once done
        record(source, entry, **kw)
        if entry.session_id == "fresh":
            reached.set()

    monkeypatch.setattr(run_topics, "_TOPIC_SWITCH_BIND_LOCK", _ObservedLock())
    runner._record_telegram_topic_binding = record_reset_binding

    def park_inside_bind_lock(**kw):  # the handoff's move lookup: route checked, write next
        if run_topics._TOPIC_SWITCH_BIND_LOCK.locked() and not checked.is_set():
            checked.set()
            go.wait(10)
        return lookup(**kw)

    db.routing.get_topic_binding_for_session = park_inside_bind_lock
    handoff = asyncio.create_task(runner._process_handoff(
        {"id": "cli-session", "title": "CLI work", "handoff_platform": "telegram"}))
    assert await asyncio.to_thread(checked.wait, 10)
    reset_task = asyncio.create_task(runner._handle_reset_command(_make_event("/new", thread_id=THREAD)))
    await asyncio.wait_for(reset_done.wait(), 10)
    assert await asyncio.to_thread(reached.wait, 10)  # /new is at its binding write (or waiting on the lock)
    go.set()

    await asyncio.wait_for(reset_task, 10)
    with pytest.raises(RuntimeError, match="switched to another session"):
        await asyncio.wait_for(handoff, 10)
    assert runner.session_store.peek_session_id(key) == _bound_session(db) == "fresh"
    runner._handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_message_arriving_while_reset_writes_its_binding_does_not_undo_it(tmp_path):
    """The topic's binding still names the old session until /new writes it; a message handled in
    that window must not switch the topic back."""
    db, runner = _bound_topic(tmp_path, "fresh")
    key, source = build_session_key(_make_source(thread_id=THREAD)), _make_source(thread_id=THREAD)
    routes = {}

    def switch(k, sid, **_kw):
        routes[k] = sid
        return _entry(k, sid)

    async def message(*_args, **_kwargs):  # a normal message, after the route switch
        await runner._hmwa_heal_telegram_topic_binding(source, _entry(key, routes[key]), key)
        return 0

    peek = runner.session_store.peek_session_id.side_effect
    runner.session_store.peek_session_id.side_effect = lambda k: routes.get(k) or peek(k)
    runner.async_session_store.switch_session = AsyncMock(side_effect=switch)
    runner.async_session_store.reset_session = AsyncMock(side_effect=lambda k: switch(k, "fresh"))
    runner.session_store._entries = {}
    runner._hm_stop_owner_turn = runner._cleanup_old_agent_for_reset = AsyncMock()
    runner._fire_session_reset_hooks = AsyncMock(side_effect=message)

    await runner._handle_reset_command(_make_event("/new", thread_id=THREAD))

    assert runner.session_store.peek_session_id(key) == _bound_session(db) == "fresh"


@pytest.mark.asyncio
async def test_slow_reset_does_not_rebind_a_topic_a_later_handoff_took(tmp_path):
    """A handoff that completes while /new is still in its hooks owns the topic: route and binding agree."""
    db, runner = _bound_topic(tmp_path, "fresh", "cli-session")
    key, source = build_session_key(_make_source(thread_id=THREAD)), _make_source(thread_id=THREAD)
    routes = {}

    def switch(k, sid, **_kw):
        routes[k] = sid
        return _entry(k, sid)

    async def later_switch(*_args, **_kwargs):
        with runner._telegram_topic_publication(source):
            await runner._follow_telegram_topic_switch(
                source, switch(key, "cli-session"), reason="handoff", departed=_entry(key, "fresh"), move=True)

    peek = runner.session_store.peek_session_id.side_effect
    runner.session_store.peek_session_id.side_effect = lambda k: routes.get(k) or peek(k)
    runner.async_session_store.reset_session = AsyncMock(side_effect=lambda k: switch(k, "fresh"))
    runner.session_store._entries = {}
    runner._hm_stop_owner_turn = runner._cleanup_old_agent_for_reset = AsyncMock()
    runner._fire_session_reset_hooks = AsyncMock(side_effect=later_switch)

    await runner._handle_reset_command(_make_event("/new", thread_id=THREAD))

    assert runner.session_store.peek_session_id(key) == _bound_session(db) == "cli-session"
