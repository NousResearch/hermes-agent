"""Mounting a finalized local session is a read; the first admitted turn reopens it (#85303)."""
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from gateway.session_contract import Submission
from gateway.session_controls import AuthorityConnection
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


async def _ended_local_session(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    ref = create_local_session(authority, connection.actor, {'request_id': 'r', 'source': 'tui',
                                                             'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
    seed_messages(authority.persistence, ref.session_id, {'role': 'user', 'content': 'earlier turn'})
    authority.persistence.sessions.end(ref.session_id, 'tui_shutdown')
    return authority, connection, ref


@pytest.mark.asyncio
async def test_resuming_a_finalized_local_session_leaves_it_ended(tmp_path, monkeypatch):
    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)
    try:
        reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                           'params': {'session_id': ref.session_id}})
        assert reply['result']['messages'][0]['content'] == 'earlier turn', reply
        row = session_row(authority.persistence, ref.session_id)
        assert (row['end_reason'], row['ended_at'] is not None) == ('tui_shutdown', True), \
            'a mount with no new activity must not re-light a finalized row'
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_voice_capture_reopens_a_resumed_local_chat_without_an_admission(tmp_path, monkeypatch):
    from persistence.conversation.live_voice import VoiceFragment

    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)

    @asynccontextmanager
    async def sideband(*args, **kwargs):
        async def events():
            yield VoiceFragment('recorded', 'assistant', 'Welcome back.', 0, 400)
            yield None
        yield events()

    monkeypatch.setattr('gateway.session_voice_capture.voice_capture_socket', sideband)
    monkeypatch.setattr('speech.voice.live._resolve_credentials', lambda _: ('fixture-key', 'https://example.invalid'))
    monkeypatch.setattr('speech.voice.live.create_webrtc_session', lambda *_a, **_kw: {
        'session': {'id': 'test-call'}, 'transport': {'type': 'webrtc', 'sdp': 'answer'},
    })
    try:
        args = {'session_id': ref.session_id}
        resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': args})
        assert 'result' in resumed, resumed
        started = await connection.dispatch({'id': 2, 'method': 'voice.live.start', 'params': {**args, 'sdp': 'offer'}})
        assert started.get('result', {}).get('capture_status') == 'recording', started
        await authority.voice_captures.tasks['test-call']
        row = session_row(authority.persistence, ref.session_id)
        assert row is not None and row['ended_at'] is None
        assert [row.content for row in authority.persistence.messages.read_transcript(ref.session_id)] == [
            'earlier turn', 'Welcome back.',
        ]
        assert not authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
    finally:
        await authority.voice_captures.close()
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_resume_accepts_the_unique_22_character_local_hint(tmp_path, monkeypatch):
    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)
    try:
        hint = ref.session_id[:22]
        assert hint.startswith('local-') and len(hint) == 22

        reply = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                           'params': {'session_id': hint}})

        assert reply['result']['session_id'] == ref.session_id
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_resume_rejects_ambiguous_or_missing_local_hints(tmp_path, monkeypatch):
    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)
    try:
        hint = ref.session_id[:22]
        seed_session(authority.persistence, ref.session_id[:-1] + ('0' if ref.session_id[-1] != '0' else '1'), 'local')

        for candidate in (hint, 'local-', 'local-' + 'f' * 16):
            reply = await connection.dispatch({'id': candidate, 'method': 'session.resume',
                                               'params': {'session_id': candidate}})
            assert reply['error']['data']['reason'] == 'not_found'
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_first_admitted_turn_reopens_a_finalized_local_session_before_execution(tmp_path, monkeypatch):
    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)
    seen = []

    async def execute(authority, ref, row):
        current = session_row(authority.persistence, ref.session_id)
        seen.append((current['ended_at'], current['end_reason']))
        return 'ok'

    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    try:
        await authority.submit(connection.actor, Submission('turn', ref, {'text': 'continue'}, 'queue'))
        await authority.sessions[ref.session_id].task
        # SessionStore routes a stamped row as stale and answers with a FRESH session, so the
        # turn must find the row live before the runner ever routes it.
        assert seen == [(None, None)]
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)
