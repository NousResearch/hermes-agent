"""The owner constructs the whole input. Only explicit confirmation may spend tokens."""
import asyncio
import json
from dataclasses import replace
from threading import Event, Lock
from types import MethodType, SimpleNamespace

import pytest

from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_session_mutation_model_busy import _owner

pytestmark = pytest.mark.asyncio
SECTIONS = dict(decisions=['Use SQLite'], completed=['Added index'], outstanding=['Benchmark'])


@pytest.fixture
def chat(tmp_path, monkeypatch):
    from agent import auxiliary_client as aux
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, None)
    sid = ref.session_id
    agent = SimpleNamespace(provider='custom', model='frozen', base_url='http://127.0.0.1:9/v1',
                            api_key='synthetic', session_id=sid)
    from gateway.slash_commands import GatewaySlashCommandsMixin
    runner = authority.runner
    route = authority.sessions[sid].route
    runner._agent_cache_lock = Lock()
    runner._agent_cache = {route: (agent, 'original')}
    runner._cached_agent_for = MethodType(GatewaySlashCommandsMixin._cached_agent_for, runner)
    runner._evict_cached_agent = runner._agent_cache.pop
    seed_messages(db, sid, {'role': 'user', 'content': 'Use SQLite'},
                  {'role': 'assistant', 'content': 'Added index. Benchmark next.', 'reasoning': 'private-thought'})
    calls = []

    def fake(client, kwargs, **options):
        calls.append(kwargs)
        answer = SimpleNamespace(content=json.dumps(SECTIONS), tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=answer, finish_reason='stop')])

    monkeypatch.setattr(aux, '_relay_sync_completion', fake)
    try:
        yield SimpleNamespace(db=db, ref=ref, owner=owner, authority=authority, sid=sid, calls=calls,
                              agent=agent, route=route, runner=runner)
    finally:
        store.close_all_db_handles()


async def invoke(chat, action='preview', connection=None, **params):
    client = connection or chat.owner
    pending = asyncio.get_running_loop().create_future()

    async def deliver(frame):
        pending.set_result(frame)

    client.transport = SimpleNamespace(write_async=deliver)
    reply = await client.dispatch({'id': 17, 'method': 'session.summary',
                                   'params': dict(session_id=chat.sid, action=action, **params)})
    if reply is None:
        reply = await asyncio.wait_for(pending, 30)
    return reply


async def test_confirmed_generation_only_and_no_mutation(chat):
    def snapshot():
        return (chat.db.messages.conversation_revision(chat.sid), chat.db.messages.read_conversation(chat.sid),
                chat.db.sessions.get(chat.sid), chat.db.bindings.receipt(chat.sid),
                chat.authority._pending_rows(chat.ref))

    before = snapshot()
    preview = (await invoke(chat))['result']
    assert preview['status'] == 'ready' and preview['message_count'] == 2
    assert preview['model'] == 'frozen' and preview['provider'] == 'custom'
    assert 'error' in await invoke(chat, 'generate')
    assert 'error' in await invoke(chat, input='client-supplied')
    assert not chat.calls
    result = (await invoke(chat, 'generate', coverage=preview['coverage']))['result']
    assert result['summary'] == SECTIONS and result['status'] == 'generated'
    assert snapshot() == before and not chat.owner.subscriptions
    request, = chat.calls
    assert not request.get('tools')
    sent = json.dumps(request['messages'])
    assert 'Use SQLite' in sent and 'Added index' in sent and 'private-thought' not in sent


@pytest.mark.parametrize('identity', [{'user_id': 'other'}, {'user_id': 'human', 'capabilities': ['session:read']},
                                      {'user_id': 'human', 'profile_id': 'foreign'}])
async def test_not_authorized(chat, identity):
    client = AuthorityConnection(chat.authority, object(), identity)
    reply = await invoke(chat, 'generate', connection=client, coverage='a' * 64)
    assert reply['error']['message'] in ('permission_denied', 'profile_mismatch')
    assert not chat.calls


async def test_no_partial_or_stale_input(chat):
    old = (await invoke(chat))['result']['coverage']
    seed_messages(chat.db, chat.sid, {'role': 'user', 'content': 'More'}, {'role': 'assistant', 'content': 'Done'})
    assert (await invoke(chat, 'generate', coverage=old))['result']['status'] == 'changed'
    assert (await invoke(chat))['result']['message_count'] == 4
    seed_messages(chat.db, chat.sid, {'role': 'user', 'content': 'x' * 50000}, {'role': 'assistant', 'content': 'ok'})
    assert (await invoke(chat))['result']['status'] == 'unsupported'
    assert not chat.calls


async def test_restricted_connector_even_on_excluded_row(chat):
    from agent.message_metadata import stamp_data_use
    row = {'role': 'tool', 'content': 'private', 'tool_call_id': 'lookup'}
    stamp_data_use(row, ['unsupported-requirement'])
    seed_messages(chat.db, chat.sid, row, {'role': 'assistant', 'content': 'answer'})
    assert (await invoke(chat))['result']['status'] == 'restricted'
    assert (await invoke(chat, 'generate', coverage='a' * 64))['result']['status'] == 'restricted'
    assert not chat.calls


async def test_provider_error_is_private(chat, monkeypatch, caplog):
    def fail(*args, **kwargs):
        raise ValueError('synthetic-private-sentinel')

    monkeypatch.setattr('agent.auxiliary_client._relay_sync_completion', fail)
    preview = (await invoke(chat))['result']
    reply = await invoke(chat, 'generate', coverage=preview['coverage'])
    assert reply['result']['status'] == 'failed'
    assert 'synthetic-private-sentinel' not in json.dumps(reply) + caplog.text


async def test_ambient_data_use_is_never_weakened(chat):
    from tools.connectors.data_use import bind_session_data_use
    preview = (await invoke(chat))['result']
    with bind_session_data_use({'restricted'}):
        result = await invoke(chat, 'generate', coverage=preview['coverage'])
    assert result['result']['status'] == 'restricted' and not chat.calls


async def test_tool_fields_never_leave_the_owner(chat):
    seed_messages(chat.db, chat.sid, {'role': 'user', 'content': 'Check it'},
                  {'role': 'assistant', 'content': '', 'tool_calls': [
                      {'id': 'lookup', 'type': 'function', 'function': {'name': 'read_file',
                                                                       'arguments': '"private-args"'}}]},
                  {'role': 'tool', 'tool_call_id': 'lookup', 'content': 'private-output'},
                  {'role': 'assistant', 'content': 'Checked'})
    preview = (await invoke(chat))['result']
    assert preview['message_count'] == 4
    assert (await invoke(chat, 'generate', coverage=preview['coverage']))['result']['status'] == 'generated'
    assert 'private-' not in json.dumps(chat.calls[0]['messages'])


@pytest.mark.parametrize('row', [dict(role='assistant', content='<think>secret</think>Visible'),
                                 dict(role='user', content='scaffold', display_kind='hidden'),
                                 dict(role='user', content='image', _compressed_summary=True)])
async def test_ambiguous_rows_are_not_silently_omitted(chat, row):
    seed_messages(chat.db, chat.sid, row, {'role': 'assistant', 'content': 'next'})
    assert (await invoke(chat))['result']['status'] == 'unsupported'
    assert not chat.calls


async def test_route_change_requires_new_confirmation(chat):
    preview = (await invoke(chat))['result']
    chat.agent.model = 'other'
    assert (await invoke(chat, 'generate', coverage=preview['coverage']))['result']['status'] == 'changed'
    chat.agent.session_id = 'different-session'
    assert (await invoke(chat))['result']['status'] == 'unsupported'
    assert not chat.calls


async def test_reject_truncated_model_output(chat, monkeypatch):
    def truncated(*args, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='length')])

    monkeypatch.setattr('agent.auxiliary_client._relay_sync_completion', truncated)
    preview = (await invoke(chat))['result']
    result = (await invoke(chat, 'generate', coverage=preview['coverage']))['result']
    assert result == {'session_id': chat.sid, 'status': 'failed'}


async def test_concurrent_append_discards_result(chat, monkeypatch):
    from agent import auxiliary_client as aux
    original = aux._relay_sync_completion

    def append(*args, **kwargs):
        seed_messages(chat.db, chat.sid, {'role': 'user', 'content': 'Correction'},
                      {'role': 'assistant', 'content': 'Noted'})
        return original(*args, **kwargs)

    monkeypatch.setattr(aux, '_relay_sync_completion', append)
    preview = (await invoke(chat))['result']
    reply = await invoke(chat, 'generate', coverage=preview['coverage'])
    assert reply['result'] == {'session_id': chat.sid, 'status': 'changed'}
    assert len(chat.calls) == 1


async def test_cold_session_not_restored_or_adopted(chat):
    chat.authority.sessions.pop(chat.sid)
    assert (await invoke(chat))['error']['message'] == 'not_found'
    assert chat.sid not in chat.authority.sessions and not chat.calls


@pytest.mark.parametrize('body', [
    'question\n\n--- Attached Context ---\n\n📄 private (content)\nSENTINEL',
    'question\r\n--- Context Warnings ---\r\n- @git:HEAD: SENTINEL',
    'see @file:"/SENTINEL"', '@image:/SENTINEL\ncaption', 'caption @folder:/SENTINEL',
    '@terminal:SENTINEL', '@url:https://SENTINEL', '@plugin-ref:SENTINEL', '@diff SENTINEL',
    '[IMPORTANT: The user has invoked the SENTINEL skill.]',
    'caption\nMEDIA:/SENTINEL.wav', 'caption\n\n[Image attached at: /SENTINEL]\n[screenshot]',
    '[Audio attached at: SENTINEL]', '[Video frames from SENTINEL]',
    '[The user attached an audio file at: SENTINEL]', '[The user sent a text document: SENTINEL]',
    '[Replying to: "SENTINEL"]\nquestion', '[Background process SENTINEL heartbeat #1 tick]',
])
async def test_no_expanded_or_attachment_material(chat, body, caplog):
    seed_messages(chat.db, chat.sid, {'role': 'user', 'content': body}, {'role': 'assistant', 'content': 'ok'})
    preview = await invoke(chat)
    generate = await invoke(chat, 'generate', coverage=preview['result'].get('coverage') or 'a' * 64)
    assert not chat.calls
    assert preview['result']['status'] == generate['result']['status'] == 'unsupported'
    assert 'SENTINEL' not in json.dumps([preview, generate]) + caplog.text


async def test_evicted_session_is_not_warmed(chat):
    preview = (await invoke(chat))['result']
    chat.runner._evict_cached_agent(chat.route)
    assert (await invoke(chat))['result']['status'] == 'unsupported'
    assert (await invoke(chat, 'generate', coverage=preview['coverage']))['result']['status'] == 'unsupported'
    assert not chat.calls and not chat.runner._agent_cache


@pytest.mark.parametrize('phase', ['queued', 'prepared', 'inflight'])
@pytest.mark.parametrize('change', ['replace', 'policy', 'connector'])
async def test_recheck_at_delivery_boundaries(chat, monkeypatch, phase, change):
    from agent import auxiliary_client as aux
    from agent.message_metadata import stamp_data_use
    from gateway.session_llm_oneshot import DeferredReply

    preview = (await invoke(chat))['result']
    paused, resume = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def pause():
        loop.call_soon_threadsafe(paused.set)
        assert resume.wait(15)

    if phase == 'queued':
        start = DeferredReply.start

        def enqueue(reply, *args, **kwargs):
            work = reply.work

            def queued_work():
                pause()
                return work()

            reply.work = queued_work
            return start(reply, *args, **kwargs)

        monkeypatch.setattr(DeferredReply, 'start', enqueue)
    else:
        name = '_plan_aux_call' if phase == 'prepared' else '_relay_sync_completion'
        original = getattr(aux, name)

        def intercept(*args, **kwargs):
            result = original(*args, **kwargs)
            pause()
            return result

        monkeypatch.setattr(aux, name, intercept)
    pending = asyncio.create_task(invoke(chat, 'generate', coverage=preview['coverage']))
    try:
        await asyncio.wait_for(paused.wait(), 20)
        if change == 'replace':
            with chat.runner._agent_cache_lock:
                chat.runner._evict_cached_agent(chat.route)
                # Identical runtime fields on a different resident must not rescue a queued request.
                chat.runner._agent_cache[chat.route] = (SimpleNamespace(**vars(chat.agent)), 'new')
        elif change == 'policy':
            source = chat.authority.sessions[chat.sid].source
            policies = chat.runner._adapter_for_source(source).policies
            policies[source.chat_id] = replace(policies[source.chat_id], model='other')
        else:
            tool = {'role': 'tool', 'content': 'SENTINEL', 'tool_call_id': 'lookup'}
            stamp_data_use(tool, ['restricted'])
            seed_messages(chat.db, chat.sid, tool, {'role': 'assistant', 'content': 'done'})
    finally:
        resume.set()
    result = (await pending)['result']
    assert len(chat.calls) == (1 if phase == 'inflight' else 0)
    assert result['status'] in ('changed', 'restricted', 'unsupported') and 'summary' not in result
