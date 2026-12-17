"""Terminal admission evidence repairs only silence-owned presentation across restart."""
import pytest

from gateway.config import GatewayConfig, StreamingConfig
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from gateway.session_local_recovery import prepare_history, local_history
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['visible', 'silent', 'timeout', 'worker-crash', 'captured-unknown'])
async def test_recover_owned_rows_from_terminal_evidence(ending, tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    # A crashed turn waits for its operator only with boot resume off (on: test_admission_resume_lost.py).
    (tmp_path / 'config.yaml').write_text('desktop:\n  auto_continue:\n    enabled: false\n')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
    restarted_runner = None
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')
    actor = SessionActor('fixture', authority.profile_id,
                         frozenset({'session:create', 'session:read', 'session:control', 'session:submit'}), 'fixture')
    ref = create_local_session(authority, actor, {'request_id': 'create', 'source': 'tui', 'cwd': str(tmp_path),
                                                'model': 'fake-model', 'toolsets': ['todo']})
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    store = authority.persistence
    target = authority.physical_target(ref)
    admitted, _ = store.admissions.admit(epoch=authority.epoch, principal_id='fixture', session_id=ref.session_id,
                                        request_id='wake', payload={'text': 'wake'})
    claim = store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
    assert claim.admission_id == admitted.admission_id
    store.messages.append(target, NewMessage(role='user', content='wake'))
    ids = [store.messages.append(target, NewMessage(role='assistant', content=text, display_kind='hidden',
            display_metadata={'pending_silence_turn': 'owned-turn', 'silence_admission_id': admitted.admission_id,
                              'unrelated': 'preserve'})) for text in ('Commentary.', '[SILENT]' if ending in ('silent', 'captured-unknown') else 'Answer.')]
    redactor = store.messages.append(target, NewMessage(role='assistant', content='Withheld by redactor.', display_kind='hidden'))
    frames = []
    authority.sessions[ref.session_id].event_stream.observers.add(lambda frame: frames.append(frame['params']))
    try:
        if ending in ('worker-crash', 'captured-unknown'):
            store.admissions.mark_unknown(epoch=authority.epoch, admission_id=admitted.admission_id, generation=claim.generation)
            before = local_history(authority, ref, await prepare_history(authority, ref))
            assert all(row.get('display_kind') == 'hidden' for row in before if row['row_id'] in ids)
            if ending == 'worker-crash':
                previous_epoch = authority.epoch
                restarted_runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
                authority = await initialize_session_authority(restarted_runner, profile_id=str(tmp_path), instance_id='restarted')
                assert authority.epoch != previous_epoch
                monkeypatch.setattr(authority, '_schedule', lambda ref: None)
                authority.authorize(actor, ref, 'session:read')
            if ending == 'captured-unknown':
                authority.pending_results[admitted.admission_id] = {'result': {
                    'final_response': '[SILENT]', 'silenced': True, 'session_id': target}, 'usage': {}}
            await authority.resolve_unknown(actor, ref, admitted.admission_id, claim.generation)
            if ending == 'captured-unknown':
                complete = [f['payload'] for f in frames if f['type'] == 'message.complete']
                assert complete and not complete[-1].get('text') and not complete[-1].get('content'), complete
        else:
            result = {'final_response': '' if ending == 'silent' else 'Answer.', 'silenced': ending == 'silent'}
            store.admissions.settle(epoch=authority.epoch, admission_id=admitted.admission_id, generation=claim.generation,
                                    outcome='failed' if ending == 'timeout' else 'completed', result={'result': result, 'usage': {}})
        # A new storage handle has none of the live message dictionaries or hold state.
        with open_persistence(profile_scope(home=tmp_path)) as reopened:
            old = authority.persistence
            authority.persistence = reopened
            try:
                rows = local_history(authority, ref, await prepare_history(authority, ref))
            finally:
                authority.persistence = old
        expected = 'hidden' if ending in ('silent', 'captured-unknown') else None
        owned = [row for row in rows if row['row_id'] in ids]
        assert len(owned) == 2
        assert all(row.get('display_kind') == expected for row in owned), [(row['row_id'], row.get('display_kind'), row.get('display_metadata')) for row in owned]
        assert all('pending_silence_turn' not in row.get('display_metadata', {}) for row in owned)
        assert all(row['display_metadata']['unrelated'] == 'preserve' for row in owned)
        assert next(row for row in rows if row['row_id'] == redactor)['display_kind'] == 'hidden'
    finally:
        runner.session_store.close_all_db_handles()
        if restarted_runner is not None:
            restarted_runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['silent', 'partial', 'error', 'human'])
async def test_queued_first_response_keeps_one_local_disposition(case, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.config import Platform
    from gateway.session import SessionSource
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
    sent = []
    async def deliver(text, **kwargs):
        sent.append(text)
        return True
    monkeypatch.setattr(runner, '_deliver_queued_first_response', deliver)
    source = SessionSource(platform=Platform.LOCAL, chat_id='fixture', chat_type='dm', user_id='fixture')
    context = SimpleNamespace(mute_notification_reply=False, session_key=None, stream_consumer_holder=[None],
                              source=source, persist_user_display_kind=None if case == 'human' else 'internal_notification',
                              reply_expected=True if case == 'human' else None, _status_thread_metadata={},
                              event_message_id=None, inbound_message_id=None, run_generation=None)
    raw = {'final_response': '[SILENT]', 'messages': [], 'api_calls': 1,
           'pre_transform_response': 'Original reply.', 'completed': case not in ('partial', 'error')}
    if case in ('partial', 'error'):
        raw[case] = True if case == 'partial' else 'fixture error'
    response = dict(raw)
    try:
        await runner._run_agent_deliver_first_response(context, object(), response, raw, None)
        assert raw['silenced'] is (case == 'silent')
        if case == 'silent':
            assert sent == [] and raw['final_response'] == ''
            assert raw['pre_transform_response'] is None
        else:
            # Non-silent receipts keep the raw CLI fields; only delivery gets fallback copy.
            assert raw['final_response'] == '[SILENT]'
            assert raw['pre_transform_response'] == 'Original reply.'
            assert sent and sent[0] and '[SILENT]' not in sent[0]
            if case == 'human':
                assert 'needed a reply' in sent[0]
    finally:
        runner.session_store.close_all_db_handles()
