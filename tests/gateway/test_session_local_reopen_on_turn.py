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
    from speech.voice import live, live_auth

    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)

    @asynccontextmanager
    async def sideband(*args, **kwargs):
        async def events():
            yield VoiceFragment('recorded', 'assistant', 'Welcome back.', 0, 400)
            yield None
        yield events()

    monkeypatch.setattr('gateway.session_voice_capture.voice_capture_socket', sideband)
    key = live_auth.LiveCredential('fixture-key', 'https://example.invalid/v1', live_auth.KIND_API_KEY, 'fixture')
    monkeypatch.setattr(live, '_resolve_credentials',
                        lambda _: live._Credentials('api_key', [key], None, key, live._NousLogin()))
    monkeypatch.setattr(live, '_open', lambda *_args: {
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
async def test_voice_live_owner_keeps_nous_release_on_fallback(tmp_path, monkeypatch):
    from collections import OrderedDict
    from speech.voice import live, live_auth

    authority, connection, ref = await _ended_local_session(tmp_path, monkeypatch)
    key = live_auth.LiveCredential('fixture-key', 'https://example.invalid/v1', live_auth.KIND_API_KEY, 'fixture')
    nous = live_auth.LiveCredential('fixture-nous', 'https://example.invalid/v1', live_auth.KIND_NOUS, 'fixture')
    monkeypatch.setattr(live, '_opened', OrderedDict())
    monkeypatch.setattr(live, '_resolve_credentials',
                        lambda _: live._Credentials('auto', [key, nous], None, key, live._NousLogin(nous)))

    def open_call(credential, *_args):
        if credential == key:
            raise live_auth.VendorRefusal(503, 'unavailable')
        assert credential == nous
        return {'session': {'id': 'nous-call'}, 'transport': {'type': 'webrtc', 'sdp': 'answer'}}

    def no_sideband(*_args, **_kwargs):
        pytest.fail('The Nous token must not be lent to the transcript socket')

    monkeypatch.setattr(live, '_open', open_call)
    monkeypatch.setattr('gateway.session_voice_capture.voice_capture_socket', no_sideband)
    try:
        args = {'session_id': ref.session_id}
        resumed = await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': args})
        assert 'result' in resumed, resumed
        started = await connection.dispatch({'id': 2, 'method': 'voice.live.start', 'params': {**args, 'sdp': 'offer'}})
        result = started['result']
        assert result['capture_status'] == 'unavailable'
        assert result['release_id'] == 'nous-call'
        assert result['auth_fallback']['to'] == live_auth.KIND_NOUS
        assert live._opened['nous-call'][1] == nous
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
