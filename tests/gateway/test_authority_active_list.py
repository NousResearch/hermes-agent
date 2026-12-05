"""``session.active_list`` is answered by the session authority from its own live turns.

Desktop's silent-turn check (``session-states.ts`` ``onEventSilence``) asks this verb whether a
turn that went 45 s without an event is still running. The authority never registered it, so the
WS fell back to the legacy sidecar's handler, whose ``_sessions`` never holds an authority-owned
session: a foreground tool quiet for 45 s read as a reaped turn, and Desktop painted "Hermes ended
this turn without a reply" over a turn that was still running.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import pytest_asyncio
from tests.fixtures.storage_seed import seed_session


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from gateway.session_authority import LiveSession, initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    started, release = asyncio.Event(), asyncio.Event()

    async def answer(event):
        # A long foreground tool: the turn emits nothing until it returns.
        started.set()
        await release.wait()
        return event.text

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id='live', instance_id='owner')
    seed_session(store.persistence, 'chat', 'telegram')
    authority.sessions['chat'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='chat'), 'chat')
    connection = AuthorityConnection(authority, object(), {'user_id': 'viewer'})

    async def active(**params):
        reply = await connection.dispatch({'id': 1, 'method': 'session.active_list', 'params': params})
        assert 'result' in reply, reply
        return {row['id']: row for row in reply['result']['sessions']}

    async def submit(text):
        from gateway.session_contract import SessionRef, Submission
        await authority.submit(connection.actor, Submission(text, SessionRef('live', 'chat'), {'text': text}, 'queue'))
        await asyncio.wait_for(started.wait(), 5)

    yield SimpleNamespace(authority=authority, active=active, submit=submit, release=release)
    release.set()


@pytest.mark.asyncio
async def test_a_running_turn_reads_working_until_it_settles(owner):
    assert (await owner.active())['chat']['status'] == 'idle'
    await owner.submit('hi')
    row = (await owner.active(current_session_id='chat'))['chat']
    assert (row['status'], row['session_key'], row['current']) == ('working', 'chat', True), row
    owner.release.set()
    await owner.authority.sessions['chat'].task
    assert (await owner.active())['chat']['status'] == 'idle'


@pytest.mark.asyncio
async def test_a_row_names_its_source(owner):
    # Desktop's poll can see a messaging turn settle before its messaging row loads; the source
    # on the live row is what keeps that settle from reading as a Desktop completion.
    assert (await owner.active())['chat']['source'] == 'telegram'


@pytest.mark.asyncio
async def test_a_turn_blocked_on_a_prompt_reads_waiting(owner, monkeypatch):
    await owner.submit('hi')
    controls = owner.authority.sessions['chat'].controls
    monkeypatch.setattr(controls, 'waiting_kinds', lambda *, generation: ['approval'])
    assert (await owner.active())['chat']['status'] == 'waiting'


@pytest.mark.asyncio
async def test_prompt_status_does_not_block_loop_on_session_lock(owner, monkeypatch):
    await owner.submit('hi')
    live = owner.authority.sessions['chat']
    loop = asyncio.get_running_loop()
    loop_progressed = threading.Event()
    lock_held = threading.Event()
    timed_out = threading.Event()
    lock = live.event_stream.lock

    class ProbedLock:
        def __enter__(self):
            loop.call_soon_threadsafe(loop_progressed.set)
            return lock.__enter__()

        def __exit__(self, *args):
            return lock.__exit__(*args)

    def hold_lock():
        with lock:
            lock_held.set()
            if not loop_progressed.wait(2):
                timed_out.set()

    monkeypatch.setattr(live.event_stream, 'lock', ProbedLock())
    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert await asyncio.to_thread(lock_held.wait, 2)
    try:
        assert (await owner.active())['chat']['status'] == 'working'
        assert not timed_out.is_set(), 'session.active_list blocked the owner loop on the event lock'
    finally:
        loop_progressed.set()
        await asyncio.to_thread(holder.join, 2)
