"""HUD / live-voice submit fields survive canonical admission and reach the model as a per-turn note."""
import asyncio
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.fixtures.storage_seed import seed_session


async def _authority(tmp_path, monkeypatch, answer):
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from gateway.session_authority import LiveSession, initialize_session_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner')
    seed_session(authority.persistence, 's', 'telegram')
    authority.sessions['s'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='c'), 's')
    return authority


@pytest.mark.asyncio
async def test_surface_fields_are_admitted_and_scoped_to_their_own_turn(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from gateway.session_surface import surface_turn_note
    from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

    seen = []
    async def answer(event):
        # The note is rendered against the executing agent's tools; a live-voice turn needs none.
        seen.append((event.text, surface_turn_note(SimpleNamespace(valid_tool_names=set()))))
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        reply = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'spoken', 'text': "what's the weather",
            'surface': 'voice-live', 'voice_context': "Voice assistant: Hi\nUser: what's the weather"}})
        assert reply['result']['status'] == 'queued', reply
        await authority.sessions['s'].task
        plain = await connection.dispatch({'id': 3, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'typed', 'text': 'and tomorrow?'}})
        assert plain['result']['status'] == 'queued', plain
        await authority.sessions['s'].task
        rejected = await connection.dispatch({'id': 4, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'smuggled', 'text': 'x', 'voice_context': 'User: smuggled'}})
        assert rejected['error']['message'] == 'invalid_params', rejected
    finally:
        await connection.close()

    rows = {row.request_id: row for row in authority.persistence.admissions.list(session_id='s', pending_only=False)}
    assert rows['spoken'].payload['surface_v1'] == {
        'surface': 'voice-live', 'voice_context': "Voice assistant: Hi\nUser: what's the weather"}
    assert 'surface_v1' not in rows['typed'].payload and 'smuggled' not in rows
    (spoken_text, spoken_note), (typed_text, typed_note) = seen
    assert spoken_text == "what's the weather", 'the persisted user row stays the words the user said'
    assert spoken_note.startswith(VOICE_LIVE_TURN_NOTE) and "User: what's the weather" in spoken_note
    assert (typed_text, typed_note) == ('and tomorrow?', '')




@pytest.mark.asyncio
async def test_pending_voice_tail_is_published_before_the_next_typed_claim(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_controls import AuthorityConnection
    from persistence.conversation.live_voice import VoiceFragment

    authority = await _authority(tmp_path, monkeypatch, lambda _: pytest.fail('Only claim the turn'))
    monkeypatch.setattr(type(authority), '_schedule_admitted', lambda *_: None)
    live = authority.sessions['s']
    frames = []
    live.event_stream.observers.add(frames.append)
    messages = authority.persistence.messages
    call = messages.start_voice_capture('s', 'tail')
    messages.ingest_voice_fragment(call, VoiceFragment('spoken', 'assistant', 'The last answer.', 0, 500))
    assert authority.persistence.coordination.try_acquire_turn_lease(session_id='s', holder='previous-turn')
    messages.finish_voice_capture(call, incomplete=False)
    assert messages.read_transcript('s') == ()
    # The provider close is already committed, but the capture task has not
    # finished its final projection and removed itself from the registry.
    monkeypatch.setitem(authority.voice_captures.tasks, call, asyncio.current_task())
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        opened = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        assert 'result' in opened, opened
        queued = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'typed', 'text': 'What did you say?'}})
        assert queued.get('result', {}).get('status') == 'queued', queued
        authority.persistence.coordination.release_turn_lease(session_id='s', holder='previous-turn')
        claimed, _ = await authority._claim_next(SessionRef('p', 's'), live)
        assert claimed['request_id'] == 'typed'
        assert [(row.role, row.content) for row in messages.read_transcript('s')] == [('assistant', 'The last answer.')]
        event_types = [frame['params']['type'] for frame in frames]
        assert event_types.index('voice.live.capture') < event_types.index('message.start')
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_voice_turn_is_admitted_and_scoped_to_its_own_turn(tmp_path, monkeypatch):
    """A spoken voice-mode turn (TUI/Desktop ``voice_turn``) rides canonical admission to the turn
    that runs on ``auxiliary.voice_chat``; the next typed turn stays on the main model."""
    from gateway.session_controls import AuthorityConnection
    from gateway.session_surface import surface_turn_note, surface_voice_turn

    seen = []
    async def answer(event):
        seen.append((event.text, surface_voice_turn(), surface_turn_note(SimpleNamespace(valid_tool_names=set()))))
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        for rid, extra in (('spoken', {'voice_turn': True}), ('typed', {})):
            reply = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
                'session_id': 's', 'submission_id': rid, 'text': rid, **extra}})
            assert reply['result']['status'] == 'queued', reply
            await authority.sessions['s'].task
        rejected = await connection.dispatch({'id': 3, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'bad', 'text': 'x', 'voice_turn': 'yes'}})
        assert rejected['error']['message'] == 'invalid_params', rejected
    finally:
        await connection.close()

    rows = {row.request_id: row for row in authority.persistence.admissions.list(session_id='s', pending_only=False)}
    assert rows['spoken'].payload['surface_v1'] == {'voice_turn': True}
    assert 'surface_v1' not in rows['typed'].payload and 'bad' not in rows
    assert seen == [('spoken', True, ''), ('typed', False, '')]

@pytest.mark.parametrize('client, committed', [
    ({'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'},
     {'name': 'hermes-desktop', 'version': '2.1.0', 'kind': 'desktop'}),
    ({'name': 'a-watch', 'kind': 'watch'}, {'name': 'a-watch'}),  # a kind this owner does not know
])
def test_the_owner_stamped_client_is_committed_restored_and_never_a_note(client, committed):
    from gateway.session_surface import admit_surface, restore_surface, submit_surface_fields, surface_note
    assert admit_surface({'client': client}) == {'surface_v1': {'client': committed}}
    assert admit_surface({'surface': 'hud', 'client': client})['surface_v1'] == {'surface': 'hud', 'client': committed}
    assert restore_surface({'client': committed}) == {'client': committed}
    assert surface_note({'client': committed}) == ''
    # The wire forwarder never carries it: only the owner stamps a turn.
    assert submit_surface_fields({'text': 'x', 'client': client}) == {}


_BAD_CLIENTS = [{'name': 'Not A Name'}, 'hermes-desktop', {'name': 'hermes-desktop', 'extra': 1}]


@pytest.mark.parametrize('client', [{'name': 'a-watch', 'kind': 'watch'}, *_BAD_CLIENTS])
def test_a_client_admission_could_not_have_committed_is_not_restored(client):
    """The managed-worker frame check: an unknown kind (admission drops it) or a malformed label."""
    from gateway.session_surface import restore_surface
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        restore_surface({'client': client})


@pytest.mark.parametrize('client', _BAD_CLIENTS)
def test_a_malformed_stamp_is_refused_at_admission(client):
    from gateway.session_surface import admit_surface
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal):
        admit_surface({'client': client})


def _admissions(home):
    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        return dict(db.execute('SELECT request_id, status FROM session_admissions'))


def _wait_for(predicate):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.05)
    pytest.fail('Timed out waiting for the admitted turn')


def test_real_daemon_accepts_hud_and_voice_live_submits_and_notes_the_model(tmp_path, monkeypatch):
    from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(user))
    monkeypatch.setenv('USERPROFILE', str(user))
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=model.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'local-wire-stub', 'base_url': base},
        'auxiliary': {'title_generation': {'enabled': False}},
        'platform_toolsets': {'gui': []}, 'terminal': {'cwd': str(home)},
    }))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')

    async def drive(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='surface-target', source='gui', cwd=str(home), toolsets=[])
            assert 'result' in created, created
            sid = created['result']['session_id']
            replies = {}
            for name, extra in (('window', {}), ('hud', {'surface': 'hud'}),
                                ('voice', {'surface': 'voice-live', 'voice_context': 'User: earlier words'})):
                replies[name] = await rpc(ws, 'prompt.submit', session_id=sid, submission_id=name, text=name.upper() + '_TURN', **extra)
                await asyncio.to_thread(_wait_for, lambda: _admissions(home).get(name) == 'terminal')
            return replies

    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            replies = asyncio.run(drive(desc))
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
        thread.join(timeout=5)

    assert all(reply.get('result', {}).get('status') == 'queued' for reply in replies.values()), replies
    users = {}
    for request in model.requests:
        content = next(m['content'] for m in reversed(request['messages']) if m['role'] == 'user')
        text = content if isinstance(content, str) else ''.join(p.get('text', '') for p in content)
        for name in ('window', 'hud', 'voice'):
            if name.upper() + '_TURN' in text:
                users[name] = text
    assert set(users) == {'window', 'hud', 'voice'}, users
    # Live voice: the delegation contract + the spoken context ride the model input, never the row.
    assert VOICE_LIVE_TURN_NOTE in users['voice'] and 'User: earlier words' in users['voice']
    assert VOICE_LIVE_TURN_NOTE not in users['window'] and VOICE_LIVE_TURN_NOTE not in users['hud']
    # HUD without read_window_below (toolsets=[]) is accepted and withholds the tool-gated note.
    assert 'HUD mode' not in users['hud'] and 'HUD mode' not in users['window']
    assert all(request['messages'][0]['role'] == 'system' for request in model.requests)
    assert len({request['messages'][0]['content'] for request in model.requests}) == 1, 'frozen system prefix must not vary per surface'


def test_managed_worker_turn_carries_the_committed_surface_to_the_model(tmp_path, monkeypatch):
    """The same committed surface reaches the model from a managed child (N2): live-voice note and
    spoken context on the user message, ``voice_turn`` on ``auxiliary.voice_chat``, and the following
    typed turn carries neither."""
    from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=model.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False, 'managed_workers': True},
        'model': {'provider': 'custom', 'default': 'main-model', 'base_url': base},
        'auxiliary': {'title_generation': {'enabled': False}, 'voice_chat': {
            'provider': 'custom', 'model': 'voice-model', 'base_url': base, 'api_key': 'loopback-only'}},
        'platform_toolsets': {'cli': []},
    }))
    env = child_env() | dict(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
        PYTHONPATH=str(root), OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=base, PYTHONUNBUFFERED='1')

    async def drive(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='managed-surface', source='cli', cwd=str(home),
                                model='main-model', provider='custom', base_url=base, api_key='loopback-only',
                                toolsets=[], ignore_rules=True)
            assert 'result' in created, created
            for name, extra in (('voice', {'surface': 'voice-live', 'voice_context': 'User: UNIQUE_PRIOR_CONTEXT'}),
                                ('spoken', {'voice_turn': True}), ('plain', {})):
                reply = await rpc(ws, 'prompt.submit', session_id=created['result']['session_id'],
                                  submission_id=name, text=name.upper() + '_TURN', **extra)
                assert reply.get('result', {}).get('status') == 'queued', reply
                await asyncio.to_thread(_wait_for, lambda: _admissions(home).get(name) == 'terminal')

    try:
        with daemon(root, home, env, barrier=False) as (_proc, desc):
            asyncio.run(drive(desc))
    finally:
        model.release.set()
        model.shutdown()
        model.server_close()
        thread.join(timeout=5)

    with closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True)) as db:
        assert db.execute('SELECT COUNT(*) FROM worker_executions').fetchone()[0] == 3, 'every turn ran in a child'
    turns = {}
    for request in model.requests:
        content = next(m['content'] for m in reversed(request['messages']) if m['role'] == 'user')
        text = content if isinstance(content, str) else ''.join(p.get('text', '') for p in content)
        name = next((n for n in ('voice', 'spoken', 'plain') if n.upper() + '_TURN' in text), None)
        if name:
            turns[name] = (request['model'], text)
    assert set(turns) == {'voice', 'spoken', 'plain'}, turns
    assert VOICE_LIVE_TURN_NOTE in turns['voice'][1] and 'UNIQUE_PRIOR_CONTEXT' in turns['voice'][1]
    assert turns['spoken'][0] == 'voice-model', 'a committed voice turn runs on auxiliary.voice_chat'
    assert turns['plain'] == ('main-model', 'PLAIN_TURN'), 'the following typed turn carries no surface'
    # The voice route rewrites only its own request's model identity; main-model turns share one prefix.
    assert len({r['messages'][0]['content'] for r in model.requests if r['model'] == 'main-model'}) == 1
