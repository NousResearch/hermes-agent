"""A durable silence verdict wins over the local viewer's streamed-final fallback."""
import pytest

NOTE = '[SILENT] but the build failed: disk full, 3 tests red'

from gateway.session_settlement_recovery import completion_payload


@pytest.mark.parametrize('transformed', [False, True])
def test_silenced_receipt_never_refills_from_raw_stored_prose(transformed):
    captured = {'result': {
        'local_viewer': True, 'silenced': True, 'completed': True,
        'final_response': 'Held prose from before the verdict.',
        'response_transformed': transformed,
    }}
    for response in (None, ''):
        complete = completion_payload(
            {'admission_id': 'wake', 'request_id': 'wake-input'},
            {'outcome': 'completed'}, response, captured)
        assert complete['text'] == complete['content'] == ''
        assert complete['status'] == 'complete' and complete['silent'] is True


def test_non_silent_local_stream_still_carries_its_final():
    captured = {'result': {
        'local_viewer': True, 'silenced': False, 'completed': True,
        'final_response': 'A useful normal reply.',
    }}
    complete = completion_payload(
        {'admission_id': 'human', 'request_id': 'human-input'},
        {'outcome': 'completed'}, None, captured)
    assert complete['text'] == complete['content'] == 'A useful normal reply.'
    assert 'silent' not in complete


@pytest.mark.parametrize('answer, extra, silent', [
    ('[SILENT] No changes detected.', {}, True),
    ('[SILENT] The export stopped halfway.', {'failed': True}, False),
    ('[SILENT] The export stopped halfway.', {'completed': False}, False),
    ('"[SILENT]" is the tag a quiet job answers with.', {}, False),
    ('"[SILENT]"', {}, False),
    ('Silent mode is on; [SILENT] was not needed.', {}, False),
])
def test_only_a_finished_tasks_opening_tag_marks_a_bg_answer_silent(answer, extra, silent):
    from tui_gateway.methods_prompt import _background_answer
    result = {'final_response': answer, 'completed': True, **extra}
    assert _background_answer(result) == {'text': answer, **({'silent': True} if silent else {})}


def _process(name, exit_code=0, **extra):
    return {'type': 'completion', 'session_id': name, 'started_at': 1700000000.0, 'command': 'make',
            'exit_code': exit_code, 'output': name, **extra}


def _delegation(name, *statuses):
    return {'type': 'async_delegation', 'delegation_id': name, 'goals': [f'goal {i}' for i in range(len(statuses))],
            'status': 'completed', 'results': [{'task_index': i, 'status': s, 'summary': 'done'}
                                               for i, s in enumerate(statuses)]}


@pytest.mark.asyncio
@pytest.mark.parametrize('road, events, answer, silent', [
    ('one', [_process('ok')], NOTE, True),
    ('one', [_process('red', 3)], NOTE, False),
    ('one', [_process('killed', 0, completion_reason='killed')], NOTE, False),
    ('one', [_process('red', 3)], '[SILENT]', True),  # a bare marker, as always
    ('one', [_delegation('kids', 'completed', 'timeout')], NOTE, False),
    ('one', [_delegation('kids', 'completed', 'completed')], NOTE, True),
    ('batch', [_process('ok'), _process('red', 3)], NOTE, False),
    ('batch', [_process('ok'), _process('fine')], NOTE, True),
    ('queued', [_process('red', 3), _process('ok')], NOTE, False),
    ('queued', [_process('ok'), _process('fine')], NOTE, True),
    ('queued', [_process('ok'), _delegation('kids', 'failed')], NOTE, False),
    ('queued', [_process('ok'), _delegation('kids', 'completed')], NOTE, True),
])
async def test_a_note_on_work_that_did_not_succeed_is_shown(road, events, answer, silent, tmp_path, monkeypatch):
    """The reporting turn always ends well here; the producer's own verdict decides, live and stored."""
    import asyncio
    from gateway.config import GatewayConfig, StreamingConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, write_hermes_home
    from tests.fixtures.storage_read import conversation
    from tests.waiting import async_wait_until

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-fake-e2e')
    with FakeLLMServer([Text(answer)] * 3) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config='platform_toolsets: {tui: [todo]}\n')
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
        runner._running, runner._gateway_loop = True, asyncio.get_running_loop()
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
        try:
            actor = SessionActor('fixture', authority.profile_id, frozenset({'session:create', 'session:read'}), 'fixture')
            ref = create_local_session(authority, actor, {'request_id': 'create', 'source': 'tui', 'cwd': str(tmp_path),
                                                          'model': MODEL_ID, 'toolsets': ['todo']})
            live, frames = authority.sessions[ref.session_id], []
            live.event_stream.observers.add(lambda frame: frames.append(frame['params']))
            target = runner.session_store.lookup_by_session_key(live.route).session_id
            events = [dict(evt, session_key=live.route, parent_session_id=target) for evt in events]

            async def deliver(evt):
                if evt['type'] == 'async_delegation':
                    return await runner._deliver_async_delegation_group([evt])
                return await runner._deliver_completion_notification(f"[finished] {evt['session_id']}", evt)
            if road == 'batch':
                assert all(await asyncio.gather(*(runner._enqueue_process_completion_notification(
                    f"[finished] {evt['session_id']}", evt) for evt in events)))
            else:
                async with live.claim_gate:  # nothing is claimed until all are queued
                    assert [await deliver(evt) for evt in events] == [True] * len(events)
            await async_wait_until(lambda: any(f['type'] == 'message.complete' and f['payload'].get('outcome') != 'cancelled' for f in frames), timeout=30)
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
            complete, = [f['payload'] for f in frames
                         if f['type'] == 'message.complete' and f['payload'].get('outcome') != 'cancelled']  # folded
            assert (complete.get('text') or '') == ('' if silent else answer)
            assert (complete.get('silent') is True) is silent
            target = authority.persistence.bindings.receipt(ref.session_id).current_target
            stored = [row for row in conversation(authority.persistence, target, ConversationRequest(view=TranscriptView.ALL))
                      if row['role'] == 'assistant']
            assert [(row['content'], row.get('display_kind') == 'hidden') for row in stored] == [(answer, silent)]
        finally:
            runner.session_store.close_all_db_handles()
