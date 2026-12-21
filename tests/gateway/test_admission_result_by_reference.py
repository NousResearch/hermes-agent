"""A settled turn's stored result keeps the turn's heavy output by reference to its transcript rows.

The agent flushes every message of a turn to ``messages`` before settlement, so storing its tool
output, reasoning blobs and inline images again in ``gateway.admission.result.v1.*`` doubled them:
a reporter's store held 391 MB of these rows (p90 388 KB, max 1.6 MB) beside 471 MB of transcript.
The row now keeps the reply, flags and accounting by value and the rest by row id; every reader
(exact retry, Responses chaining, receipts) still gets the same dict back.
"""
import json

import pytest

from gateway.session_api_turn import _settled_api_result
from gateway.session_bot import _admission_outcome
from gateway.session_results import _redacted, admission_result, finish_result, retain_result
from persistence.core.canonical import canonical_json as _json
from persistence.authority.runtime import Delete
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.state_growth import (
    MEDIA_ROOT, admin, new_store, create, append, prune, auto_prune, admit, claim, age, flush,
)

from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX
from session_rules.results import compact_result

TOOL_OUTPUT = 'line of tool output\n' * 20_000           # ~400 KB, the reporter's p90 row
REASONING = [{'type': 'thinking', 'thinking': 'step ' * 4_000, 'signature': 'sig' * 2_000},
             {'type': 'redacted_thinking', 'data': 'QUJD' * 10_000}]
REDACTED = 'QUJD' * 10_000                                # Bedrock's sidecar repeats the same base64
IMAGE = 'data:image/png;base64,' + 'iVBORw0KGgo' * 20_000
REPLY = 'the answer'
ROW_BOUND = 4_096                                         # bytes: a small row whatever the turn produced


def _flushed_turn(owner, sid, text='look at this'):
    """One turn as the agent hands it to settlement: its messages already flushed to ``messages``."""
    create(owner.persistence, sid, source='api_server')
    admit(owner.persistence, epoch=owner.epoch, principal_id='api', session_id=sid, request_id='r1',
                        payload={'text': text})
    row = claim(owner.persistence, epoch=owner.epoch, session_id=sid)
    messages = [
        {'role': 'user', 'content': text},
        {'role': 'assistant', 'content': 'checking', 'reasoning': 'why ' * 500,
         'reasoning_details': REASONING,
         'bedrock_content_blocks': [{'reasoningContent': {'redactedContentBase64': REDACTED}}],
         'tool_calls': [{'id': 'c1', 'type': 'function',
                         'function': {'name': 'terminal', 'arguments': json.dumps({'command': 'x' * 2_000})}}]},
        {'role': 'tool', 'tool_call_id': 'c1', 'tool_name': 'terminal', 'content': TOOL_OUTPUT},
        {'role': 'tool', 'tool_call_id': 'c2', 'tool_name': 'vision',
         'content': [{'type': 'text', 'text': 'screenshot'}, {'type': 'image_url', 'image_url': {'url': IMAGE}}]},
        {'role': 'assistant', 'content': REPLY},
    ]
    flush(owner.persistence, sid, messages)
    result = {'result': {'final_response': REPLY, 'messages': messages, 'completed': True,
                         'current_turn_user_idx': 0, 'input_tokens': 11, 'estimated_cost_usd': 0.25},
              'usage': {'input_tokens': 11, 'output_tokens': 7}}
    return row, result


def _stored_bytes(owner, admission_id):
    with raw_holder(owner.persistence)._read_ctx() as conn:
        return conn.execute('SELECT length(value) FROM state_meta WHERE key=?',
                            (RESULT_PREFIX + admission_id,)).fetchone()[0]


def _by_value(result, text='look at this'):
    """What main stored for the same turn: the compacted, redacted copy, by value."""
    return len(_json(_redacted(compact_result(result, user_message=text))))


def test_a_heavy_turn_stores_a_small_row_and_every_reader_gets_it_back(owner):
    row, result = _flushed_turn(owner, 'heavy')
    before = _by_value(result)
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    stored = _stored_bytes(owner, row['admission_id'])
    assert stored < ROW_BOUND, f'{stored} bytes stored for a turn main stored in {before}'
    assert before > 100 * stored

    saved = admission_result(owner.persistence, row['admission_id'])
    value = saved['result']
    # Exact retry and accounting: by value, never through the transcript.
    assert value['final_response'] == REPLY and saved['usage'] == {'input_tokens': 11, 'output_tokens': 7}
    assert value['estimated_cost_usd'] == 0.25 and value['completed'] is True
    assert finish_result(owner.persistence, epoch=owner.epoch, row=row, response='other', outcome='completed')[1] == REPLY
    assert _admission_outcome(owner, row['admission_id']) == ('settled', REPLY)
    # Responses chaining / receipts: the turn suffix comes back as its transcript rows hold it.
    assistant, tool, image, final = value['messages']
    assert tool['content'] == TOOL_OUTPUT and tool['tool_call_id'] == 'c1'
    assert assistant['reasoning_details'] == REASONING and assistant['reasoning'] == 'why ' * 500
    assert assistant['tool_calls'][0]['function']['arguments'] == json.dumps({'command': 'x' * 2_000})
    assert final['content'] == REPLY
    # Documented degradation: the live-only Bedrock sidecar (same bytes as reasoning_details) and an
    # inline image's data URL are stored as the transcript keeps them.
    assert 'bedrock_content_blocks' not in assistant
    assert IMAGE not in json.dumps(value) and '[screenshot]' in image['content']
    assert _settled_api_result(owner, row['admission_id']) == (value, saved['usage'])


def test_a_referenced_field_is_redacted_on_reload(owner, monkeypatch):
    """The stored copy is redacted at the storage boundary; a reloaded field gets the same pass."""
    row, result = _flushed_turn(owner, 'secret')
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    import agent.redact
    monkeypatch.setattr(agent.redact, 'redact_sensitive_text', lambda text, **_: text.replace('tool output', 'REDACTED'))
    tool = admission_result(owner.persistence, row['admission_id'])['result']['messages'][1]
    assert 'tool output' not in tool['content'] and 'REDACTED' in tool['content']


def test_retry_readers_preserve_stored_reply_after_redactor_changes(owner):
    from agent.redact import clear_vault_redaction_values, register_vault_redaction_value

    row, result = _flushed_turn(owner, 'redactor-change')
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    try:
        register_vault_redaction_value(REPLY)
        register_vault_redaction_value('tool output')
        saved = admission_result(owner.persistence, row['admission_id'])
        tool = saved['result']['messages'][1]['content']
        assert 'tool output' not in tool and '«redacted-vault-secret»' in tool
        terminal_reply = finish_result(owner.persistence, epoch=owner.epoch, row=row,
                                       response='ignored', outcome='completed')[1]
        assert saved['result']['final_response'] == terminal_reply == REPLY
        assert saved['result']['messages'][-1]['content'] == REPLY
    finally:
        clear_vault_redaction_values()


def test_unknown_resolution_stores_a_captured_turn_by_reference(owner):
    from persistence.authority.admissions import CapturedResult
    row, result = _flushed_turn(owner, 'unknown')
    owner.persistence.admissions.mark_unknown(epoch=owner.epoch, admission_id=row['admission_id'],
                                             generation=row['generation'])
    owner.persistence.admissions.resolve_unknown(
        epoch=owner.epoch, admission_id=row['admission_id'], generation=row['generation'],
        captured=CapturedResult(outcome='completed', result=_redacted(result)))
    assert _stored_bytes(owner, row['admission_id']) < ROW_BOUND
    saved = admission_result(owner.persistence, row['admission_id'])
    assert saved['result']['messages'][1]['content'] == TOOL_OUTPUT
    assert saved['result']['final_response'] == REPLY


@pytest.mark.parametrize('recover', [False, True])
def test_each_batch_member_replays_a_compact_result(owner, recover):
    from persistence.authority.admissions import CapturedResult

    store, epoch, sid = owner.persistence, owner.epoch, 'batch'
    create(store, sid, source='api_server')
    head, sibling = [admit(store, epoch=epoch, principal_id='api', session_id=sid, request_id=req,
                           payload={'text': req})[0]['admission_id'] for req in ('one', 'two')]
    row = claim(store, epoch=epoch, session_id=sid, head=head, batch=(sibling,))
    messages = [{'role': 'user', 'content': 'one'}, {'role': 'tool', 'tool_call_id': 'c', 'content': TOOL_OUTPUT},
                {'role': 'assistant', 'content': REPLY}]
    flush(store, sid, messages)
    result = {'result': {'messages': messages, 'current_turn_user_idx': 0, 'final_response': REPLY}}
    if recover:
        store.admissions.mark_unknown(epoch=epoch, admission_id=head, generation=row['generation'])
        store.admissions.resolve_unknown(epoch=epoch, admission_id=sibling, generation=row['generation'],
                                         captured=CapturedResult('completed', result))
    else:
        store.admissions.settle(epoch=epoch, admission_id=head, generation=row['generation'],
                                outcome='completed', result=result)
    for member in (head, sibling):
        assert _stored_bytes(owner, member) < ROW_BOUND
        saved = admission_result(store, member)['result']
        assert saved['messages'][0]['content'] == TOOL_OUTPUT
        assert saved['final_response'] == REPLY


def test_a_turn_that_was_never_flushed_is_stored_by_value(owner):
    """No transcript row names it (a mocked or refused turn): the row keeps everything, as before."""
    create(owner.persistence, 'loose', source='api_server')
    admit(owner.persistence, epoch=owner.epoch, principal_id='api', session_id='loose', request_id='r',
                        payload={'text': 'q'})
    row = claim(owner.persistence, epoch=owner.epoch, session_id='loose')
    result = {'result': {'final_response': REPLY, 'current_turn_user_idx': 0, 'messages': [
        {'role': 'user', 'content': 'q'}, {'role': 'tool', 'tool_call_id': 'c', 'content': 'out' * 100},
        {'role': 'assistant', 'content': REPLY}]}, 'usage': {}}
    expected = json.loads(_json(_redacted(compact_result(result, user_message='q'))))
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    assert admission_result(owner.persistence, row['admission_id']) == expected


@pytest.mark.parametrize('delete_row', [False, True], ids=['rewritten', 'missing'])
def test_a_reference_follows_out_of_band_transcript_changes(owner, delete_row):
    row, result = _flushed_turn(owner, 'changed')
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    tool_id = result['result']['messages'][2]['_row_id']
    def alter(conn):
        if delete_row:
            conn.execute('DELETE FROM messages WHERE id=?', (tool_id,))
        else:
            conn.execute('UPDATE messages SET content=? WHERE id=?', ('changed content', tool_id))
    raw_holder(owner.persistence)._execute_write(alter)
    saved = admission_result(owner.persistence, row['admission_id'])
    assert saved['result']['messages'][1]['content'] == (None if delete_row else 'changed content')
    assert saved['result']['final_response'] == REPLY
    assert saved['usage'] == {'input_tokens': 11, 'output_tokens': 7}


@pytest.mark.parametrize('delete_route', ['direct', 'runtime'])
def test_a_deleted_session_keeps_the_exact_retry_reply_without_its_transcript(owner, delete_route):
    row, result = _flushed_turn(owner, 'gone')
    retain_result(owner.persistence, epoch=owner.epoch, row=row, result=result)
    if delete_route == 'direct':
        owner.persistence.sessions.delete('gone', media_root=MEDIA_ROOT)
    else:
        current = owner.persistence.sessions.get('gone')
        owner.persistence.runtime.mutate(owner.epoch, principal_id='api', session_id='gone', request_id='delete',
                                         expected_revision=current.runtime_revision,
                                         expected_generation=current.runtime_generation,
                                         command=Delete(), media_root=MEDIA_ROOT, owner=None)
    assert owner.persistence.sessions.get('gone') is None
    retired = admission_result(owner.persistence, row['admission_id'])
    assert retired['result']['final_response'] == REPLY and retired['result']['messages'] == []
    assert retired['usage'] == {'input_tokens': 11, 'output_tokens': 7}
    assert TOOL_OUTPUT not in json.dumps(retired)


@pytest.mark.parametrize('stream', [False, True], ids=['json', 'sse'])
@pytest.mark.asyncio
async def test_previous_response_chain_replays_the_referenced_tool_suffix(api, owner, stream):
    """A chained Responses turn rebuilds its history from the prior turn's stored result: the tool
    call and its output arrive intact although the row holds them by reference."""
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    seen = []

    async def handle(event):
        from gateway.session_api_turn import api_execution
        from gateway.session_results import execution_result
        history = api_execution.get()['history']
        seen.append(history)
        sid = owner.sessions and next(iter(owner.sessions))
        turn = [{'role': 'user', 'content': event.text},
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"command":"ls"}'}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': TOOL_OUTPUT},
                {'role': 'assistant', 'content': 'a'}]
        from persistence_assembly import Persistence
        assert isinstance(owner.persistence, Persistence)
        flush(owner.persistence, sid, turn)
        execution_result.get()['result'] = {'final_response': 'a', 'messages': [*history, *turn],
                                            'current_turn_user_idx': len(history)}
        return 'a'
    api._api_key = 'test-key'
    owner.runner._handle_message = handle
    app = web.Application()
    app.router.add_post('/v1/responses', api._handle_responses)
    async with TestClient(TestServer(app)) as client:
        first = await client.post('/v1/responses', json={'input': 'first'}, headers={'Authorization': 'Bearer test-key'})
        rid = (await first.json())['id']
        second = await client.post('/v1/responses', json={
            'input': 'second', 'previous_response_id': rid, 'stream': stream}, headers={'Authorization': 'Bearer test-key'})
        assert second.status == 200, await second.text()
        await second.text()
    tool = next(m for m in seen[1] if m['role'] == 'tool')
    assert tool['content'] == TOOL_OUTPUT
    with raw_holder(owner.persistence)._read_ctx() as conn:
        sizes = [r[0] for r in conn.execute(
            "SELECT length(value) FROM state_meta WHERE key LIKE 'gateway.admission.result.v1.%'")]
    assert sizes and max(sizes) < ROW_BOUND, sizes
