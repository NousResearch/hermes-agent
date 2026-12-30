"""``session.active_list`` is answered by the session authority from its own live turns.

Desktop's silent-turn check (``session-states.ts`` ``onEventSilence``) asks this verb whether a
turn that went 45 s without an event is still running. The authority never registered it, so the
WS fell back to the legacy sidecar's handler, whose ``_sessions`` never holds an authority-owned
session: a foreground tool quiet for 45 s read as a reaped turn, and Desktop painted "Hermes ended
this turn without a reply" over a turn that was still running.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest
import pytest_asyncio
from tests.fixtures.storage_seed import seed_session


@pytest_asyncio.fixture
async def owner(tmp_path, monkeypatch, request):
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
    source = getattr(request, 'param', 'telegram')
    seed_session(store.persistence, 'chat', source)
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

    async def call(method, **params):
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': params})
        assert 'result' in reply, reply
        return reply['result']

    yield SimpleNamespace(authority=authority, connection=connection, active=active, submit=submit,
                          release=release, started=started, call=call, store=store.persistence, source=source)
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
    monkeypatch.setattr(controls, 'waiting_kinds', lambda: ['approval'])
    assert (await owner.active())['chat']['status'] == 'waiting'


@pytest.mark.asyncio
async def test_a_running_turn_reports_when_it_started(owner, monkeypatch):
    async def clocks():
        resumed = await owner.call('session.resume', session_id='chat')
        info = await owner.call('session.info', session_id='chat')
        return {(await owner.active())['chat']['turn_started_at'], resumed['turn_started_at'],
                resumed['info']['turn_started_at'], info['turn_started_at']}

    owner.authority.runner._cached_agent_for = lambda *_args, **_kwargs: None
    live = owner.authority.sessions['chat']
    assert await clocks() == {None}
    before = time.time()
    await owner.submit('hi')
    [started] = await clocks()
    assert before <= started <= time.time()
    # A heartbeat, a question, a viewer reopening the chat: still the same turn.
    owner.store.sessions.touch_activity('chat', time.time() + 60, description='tool', turn_started_at=started + 5)
    monkeypatch.setattr(live.controls, 'waiting_kinds', lambda: ['approval'])
    assert (await owner.active())['chat']['status'] == 'waiting'
    assert await clocks() == {started}
    assert owner.store.sessions.get('chat').turn_started_at == started
    owner.release.set()
    await live.task
    assert await clocks() == {None}
    assert owner.store.sessions.get('chat').turn_started_at is None
    owner.release.clear()
    owner.started.clear()
    await owner.submit('again')
    [again] = await clocks()
    assert again > started


@pytest.mark.asyncio
@pytest.mark.parametrize('owner', ['oneshot', 'tool', 'kanban'], indirect=True)
async def test_only_the_attached_viewer_can_track_a_resumed_oneshot(owner):
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection

    # The submitting client and another connection for the same viewer can't
    # discover an internal turn just by polling. Only the open pane needs it.
    await owner.submit('quiet foreground turn')
    assert 'chat' not in await owner.active()

    connection = owner.connection
    ref = SessionRef('live', 'chat')
    snapshot = await owner.authority.attach(connection.actor, ref, history=False)
    connection.subscriptions[ref.session_id] = snapshot.subscription_id
    observer = AuthorityConnection(owner.authority, object(), {'user_id': 'viewer'})
    other = await observer.dispatch({'id': 2, 'method': 'session.active_list', 'params': {}})
    assert other['result']['sessions'] == []
    if owner.source == 'oneshot':
        assert (await owner.active())['chat']['status'] == 'working'
    else:
        assert 'chat' not in await owner.active()
    owner.release.set()
    await owner.authority.sessions['chat'].task
    assert 'chat' not in await owner.active()
