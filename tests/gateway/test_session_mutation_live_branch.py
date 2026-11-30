"""Drive the canonical owner and SQLite with a gated execution transport."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig
from gateway.session import SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from gateway.session_results import execution_result
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')

class Wire:
    def write(self, frame):
        return True


CALL = {'id': 'read', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}


@pytest.mark.asyncio
@pytest.mark.parametrize('snapshot', ['completed', 'progress'])
async def test_branch_before_the_parent_releases(tmp_path, monkeypatch, snapshot):
    from gateway import run

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    entered, release = asyncio.Event(), asyncio.Event()
    executed, interim_ids = [], []


    async def answer(event):
        sid = event.source.chat_id
        executed.append((sid, event.text))
        seed_messages(db, sid, {'role': 'user', 'content': event.text})
        if event.text == 'hold parent':
            seed_messages(db, sid, {'role': 'assistant', 'content': 'safe work', 'tool_calls': [CALL | {'id': 'safe'}]},
                          {'role': 'tool', 'content': 'safe result', 'tool_call_id': 'safe'})
            (interim,) = seed_messages(db, sid, {'role': 'assistant', 'content': 'parent interim', 'tool_calls': [
                CALL | {'id': 'partial-a'}, CALL | {'id': 'partial-b'}]})
            interim_ids.append(interim)
            seed_messages(db, sid, {'role': 'tool', 'content': 'partial result', 'tool_call_id': 'partial-a'})
            entered.set()
            await asyncio.wait_for(release.wait(), 15)
            seed_messages(db, sid, {'role': 'tool', 'content': 'late result', 'tool_call_id': 'partial-b'})
        output = 'reply to ' + event.text
        seed_messages(db, sid, {'role': 'assistant', 'content': output})
        ready = execution_result.get()
        assert ready is not None
        ready['result'] = {'final_response': output, 'completed': True, 'messages': []}
        return output

    runner = SimpleNamespace(_session_db=db, session_store=store, _draining=False, adapters={},
                             _handle_message=answer, _cached_agent_for=lambda route: None,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **kwargs: ('frozen', {}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner')
    viewer = AuthorityConnection(authority, Wire(), {'user_id': 'human', 'profile_id': 'p'})
    parent = create_local_session(authority, viewer.actor, dict(request_id='start', source='gui',
                                                                 cwd=str(tmp_path), model='frozen', toolsets=[])).session_id
    seed_messages(db, parent, {'role': 'user', 'content': 'old question'})
    boundary, = seed_messages(db, parent, {'role': 'assistant', 'content': 'old call', 'tool_calls': [CALL]})
    seed_messages(db, parent, {'role': 'tool', 'content': 'old result', 'tool_call_id': 'read'},
                  {'role': 'assistant', 'content': 'old final'})

    async def rpc(method, **params):
        return await viewer.dispatch({'id': 1, 'method': method, 'params': params})

    async def submit(sid, text):
        result = await rpc('prompt.submit', session_id=sid, input_id=text, text=text)
        assert 'result' in result, result

    def contents(sid):
        return [row['content'] for row in conversation(db, sid)]

    try:
        assert 'result' in await rpc('session.resume', session_id=parent)
        await submit(parent, 'hold parent')
        await asyncio.wait_for(entered.wait(), 5)
        await submit(parent, 'queued parent')
        state = session_row(db, parent)
        assert state is not None
        params = dict(session_id=parent, operation='branch', request_id='branch-live',
                      expected_revision=state['runtime_revision'], expected_generation=state['runtime_generation'],
                      payload=({'through_message_id': boundary, 'snapshot': 'completed'} if snapshot == 'completed'
                               else {'snapshot': 'progress'}))
        original = await rpc('session.mutate', **params)
        assert 'result' in original, original
        receipt = original['result']
        child = receipt['branched_session_id']
        expected = ['old question', 'old call', 'old result']
        if snapshot == 'progress':
            expected += ['old final', 'hold parent', 'safe work', 'safe result',
                         'This branch omits unfinished output and pending tools. The source turn is separate; '
                         'some source actions may already have run.']
            assert receipt['snapshot_truncated'] is True
            assert transcript_rows(db, child)[-1]['display_kind'] == 'failed_turn'
        assert contents(child) == expected
        live_params = params | {'expected_revision': receipt['revision']}
        assert (await rpc('session.mutate', **(live_params | {'request_id': 'whole', 'payload': {}})))['error']['message'] == 'session_busy'
        unsafe = await rpc('session.mutate', **(live_params | {'request_id': 'unsafe', 'payload': {
            'through_message_id': interim_ids[0], 'snapshot': 'completed'}}))
        assert unsafe['error']['message'] == 'session_busy', unsafe
        stale = await rpc('session.mutate', **(live_params | {'request_id': 'stale',
                                'expected_generation': state['runtime_generation'] - 1}))
        assert stale['error']['message'] == 'stale_generation', stale
        foreign_id, = seed_messages(db, child, {'role': 'session_meta', 'content': 'child metadata'})
        foreign = await rpc('session.mutate', **(live_params | {'request_id': 'foreign', 'payload': {
            'through_message_id': foreign_id, 'snapshot': 'completed'}}))
        assert foreign['error']['message'] == 'invalid_params', foreign
        if snapshot == 'progress':
            # A rewritten active projection cannot use the pre-compaction row ordering as a replay fence.
            seed_messages(db, parent, {'role': 'user', 'content': 'Continuation summary', '_compressed_summary': True})
            compacted = await rpc('session.mutate', **(live_params | {'request_id': 'compacted'}))
            assert compacted['error']['message'] == 'session_busy', compacted
        assert 'result' in await rpc('session.resume', session_id=child)
        await submit(child, 'child question')
        await async_wait_until(lambda: 'reply to child question' in contents(child), timeout=5, what='child reply')
        assert executed == [(parent, 'hold parent'), (child, 'child question')]
        release.set()
        await async_wait_until(lambda: 'reply to queued parent' in contents(parent), timeout=5, what='parent drain')
        assert 'late result' in contents(parent)
        assert contents(child) == [*expected, 'child metadata', 'child question', 'reply to child question']
        assert (await rpc('session.mutate', **params))['result'] == receipt
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*(live.task for live in authority.sessions.values() if live.task)), 15)
        await viewer.close()
        store.close_all_db_handles()
