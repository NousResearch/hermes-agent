"""Desktop native compression keeps the local transcript and durable thread identity."""
import asyncio
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from agent.transports import codex_app_server_session as transport
from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class Client:
    def __init__(self):
        self.calls = []
        self.notes = []
        self.closed = False
        self.status = 'completed'
        self.resume_id = 'original-thread'
        self.resume_error = None
        self.usage = None
        self.stale_usage = None
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def initialize(self, **kwargs):
        self.closed = False
        return {}

    def request(self, method, params=None, timeout=None):
        self.calls.append((method, params))
        if method == 'thread/resume':
            if self.resume_error is not None:
                raise self.resume_error
            return {'thread': {'id': self.resume_id}}
        if method == 'thread/compact/start':
            self.started.set()
            assert self.release.wait(10)
            self.notes = [
                {'method': 'turn/started', 'params': {'threadId': 'original-thread', 'turn': {'id': 'compact'}}},
                {'method': 'item/completed', 'params': {'threadId': 'original-thread', 'turnId': 'compact',
                    'item': {'type': 'contextCompaction', 'id': 'compact-item'}}},
                {'method': 'turn/completed', 'params': {'threadId': 'original-thread',
                    'turn': {'id': 'compact', 'status': self.status, 'error': {'message': 'fixture failure'}}}},
            ]
            if self.usage is not None:
                self.notes.insert(1, {'method': 'thread/tokenUsage/updated', 'params': {
                    'threadId': 'original-thread', 'tokenUsage': {'last': self.usage}}})
            if self.stale_usage is not None:
                self.notes.insert(0, {'method': 'thread/tokenUsage/updated', 'params': {
                    'threadId': 'original-thread', 'tokenUsage': {'last': self.stale_usage}}})
        return {}

    def take_notification(self, timeout=0):
        return self.notes.pop(0) if self.notes else None

    def take_server_request(self, timeout=0):
        return None

    def is_alive(self):
        return True

    def stderr_tail(self, n=20):
        return []

    def close(self):
        self.closed = True


@pytest.fixture
def native(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    config = {'model': {'default': 'gpt-5.5', 'provider': 'openai-codex', 'api_mode': 'codex_app_server'},
              'agent': {'codex_turn_timeout': 3600}}
    (tmp_path / 'config.yaml').write_text(json.dumps(config))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a, **k: config)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    client = Client()
    monkeypatch.setattr(transport, 'CodexAppServerClient', lambda **kw: client)
    evictions = []
    resident = SimpleNamespace(_codex_session=None, _usage_anchor={'stale': True},
        _turn_base_usage_anchor={'stale': True}, context_compressor=SimpleNamespace(
            compression_count=0, last_prompt_tokens=1000, last_completion_tokens=10))
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
        _cached_agent_for=lambda route: resident,
        _evict_cached_agent=lambda route: evictions.append(route),
        _set_session_reasoning_override=lambda route, value: None,
        _resolve_session_agent_runtime=lambda **kw: ('gpt-5.5', {
            'api_mode': 'codex_app_server', 'provider': 'openai-codex'}))
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner',
        persistence=storage_handle(db.scope.profile_dir), epoch=db.runtime.begin_epoch(instance_id='owner'))
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='native', source='gui',
        cwd=str(tmp_path), model='gpt-5.5', toolsets=[]))
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'Keep this history'})
    seed_messages(db, ref.session_id, {'role': 'assistant', 'content': 'Preserved answer'})
    db.sessions.update_system_prompt(ref.session_id, 'Frozen system prompt')
    db.sessions.patch_model_config(ref.session_id, {'codex_thread_id': 'original-thread',
        '_usage_anchor': {'stale': True}})
    row = session_row(db, ref.session_id)
    params = dict(session_id=ref.session_id, request_id='compact', operation='compress', payload={},
        expected_revision=row['runtime_revision'], expected_generation=row['runtime_generation'])
    return SimpleNamespace(db=db, authority=authority, owner=owner, ref=ref, client=client,
        before=row, params=params, evictions=evictions, resident=resident)


async def mutate(n, **changes):
    return await n.owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {**n.params, **changes}})


@pytest.mark.asyncio
@pytest.mark.parametrize('hot', ['cold', 'unstarted', 'hot'])
async def test_native_compress_receipt_preserves_transcript_generation_and_agent(native, hot):
    n = native
    if hot != 'cold':
        n.resident._codex_session = transport.CodexAppServerSession(
            cwd=n.before['cwd'], resume_thread_id='original-thread', client_factory=lambda **kw: n.client)
    if hot == 'hot':
        n.resident._codex_session.ensure_started()
    before = transcript_rows(n.db, n.ref.session_id)
    generation = n.db.usage.prompt_cache_generation(n.ref.session_id)
    try:
        reply = await mutate(n)
        result = reply.get('result', {})
        assert result.get('native') is True and result.get('status') == 'completed', reply
        assert not n.authority.sessions[n.ref.session_id].compression_in_progress
        assert result['target_session_id'] == result['previous_target_session_id'] == n.ref.session_id
        assert await mutate(n) == reply, 'exact retry must replay the durable result'
        assert [method for method, _ in n.client.calls].count('thread/compact/start') == 1
        assert not any(method == 'thread/start' for method, _ in n.client.calls)
        after = session_row(n.db, n.ref.session_id)
        assert transcript_rows(n.db, n.ref.session_id) == before
        assert n.db.usage.prompt_cache_generation(n.ref.session_id) == generation
        assert after['runtime_generation'] == n.before['runtime_generation']
        assert after['system_prompt'] == n.before['system_prompt']
        assert n.db.sessions.get_model_config_value(n.ref.session_id, 'codex_thread_id') == 'original-thread'
        assert n.db.sessions.get_model_config_value(n.ref.session_id, '_usage_anchor') is None
        assert n.resident._usage_anchor is None
        assert n.evictions == []
        if hot != 'cold':
            assert n.resident._codex_session is not None and not n.client.closed
        else:
            resume = next(p for m, p in n.client.calls if m == 'thread/resume')
            assert resume['cwd'] == n.before['cwd'] and resume['model'] == 'gpt-5.5'
            assert 'developerInstructions' not in resume, 'resume must retain the original native prompt'
            assert n.client.closed
    finally:
        await n.owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('fresh_usage', [None, {'inputTokens': 200, 'outputTokens': 30, 'cachedInputTokens': 100}])
async def test_native_usage_replaces_the_old_anchor_without_billing_the_same_usage_again(native, fresh_usage):
    from agent.usage_anchor import anchored_context_tokens
    n = native
    n.client.stale_usage = {'inputTokens': 777777, 'outputTokens': 33}
    n.client.usage = fresh_usage
    try:
        reply = await mutate(n)
        assert reply.get('result', {}).get('native') is True, reply
        anchor = n.db.sessions.get_model_config_value(n.ref.session_id, '_usage_anchor')
        assert anchor == n.resident._usage_anchor == n.resident._turn_base_usage_anchor
        if fresh_usage is None:
            assert anchor is None
            assert n.resident.context_compressor.awaiting_real_usage_after_compression is True
        else:
            messages = [m.as_openai_message() for m in n.db.messages.read_conversation(n.ref.session_id)]
            assert anchored_context_tokens(messages, anchor) == 230
            assert n.resident.context_compressor.awaiting_real_usage_after_compression is False
        assert session_row(n.db, n.ref.session_id)['api_call_count'] == n.before['api_call_count']
    finally:
        await n.owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['failed', 'interrupted'])
async def test_only_confirmed_native_failure_can_be_retried_without_a_receipt(native, status):
    n = native
    n.client.status = status
    try:
        assert 'error' in await mutate(n)
        n.client.status = 'completed'
        reply = await mutate(n)
        if status == 'failed':
            assert reply.get('result', {}).get('native') is True, reply
            assert [m for m, _ in n.client.calls].count('thread/compact/start') == 2
        else:
            assert reply.get('error', {}).get('message') == 'unknown_execution', reply
            assert [m for m, _ in n.client.calls].count('thread/compact/start') == 1
    finally:
        await n.owner.close()


@pytest.mark.asyncio
async def test_native_preview_and_unsupported_options_are_read_only(native):
    n = native
    try:
        reply = await mutate(n, payload={'focus': '--preview'})
        assert reply.get('result', {}).get('status') == 'preview', reply
        assert reply['result']['native'] is True
        for payload in ({'partial': True}, {'focus': 'billing'}, {'focus': 'here 2 --preview'}):
            reply = await mutate(n, payload=payload)
            assert reply.get('error', {}).get('message') == 'unsupported_compress_options', reply
        assert n.client.calls == []
        assert session_row(n.db, n.ref.session_id) == n.before
        assert not n.db.state_meta.list_prefix('gateway.mutation.v1.')
    finally:
        await n.owner.close()


@pytest.mark.asyncio
async def test_cold_safe_session_never_borrows_the_owners_runtime_configuration(native, tmp_path):
    n = native
    ref = create_local_session(n.authority, n.owner.actor, dict(request_id='safe', source='gui',
        cwd=str(tmp_path), model='gpt-5.5', toolsets=[], safe_mode=True))
    n.db.sessions.patch_model_config(ref.session_id, {'codex_thread_id': 'original-thread'})
    row = session_row(n.db, ref.session_id)
    try:
        reply = await mutate(n, session_id=ref.session_id, expected_revision=row['runtime_revision'],
                             expected_generation=row['runtime_generation'])
        assert reply.get('error', {}).get('message') == 'runtime_coordination_required', reply
        assert 'isolated worker' in reply['error']['data']['detail']
        assert n.client.calls == []
    finally:
        await n.owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['missing', 'unbound-adapter', 'wrong-thread', 'resume-error', 'failed', 'interrupted'])
async def test_native_failure_never_starts_empty_thread_or_reports_success(native, failure):
    n = native
    setup_failure = {
        'missing': lambda: n.db.sessions.patch_model_config(n.ref.session_id, {'codex_thread_id': None}),
        'unbound-adapter': lambda: setattr(n.resident, '_codex_session', transport.CodexAppServerSession(
            cwd=n.before['cwd'], client_factory=lambda **kw: n.client)),
        'wrong-thread': lambda: setattr(n.client, 'resume_id', 'different-thread'),
        'resume-error': lambda: setattr(n.client, 'resume_error',
            transport.CodexAppServerError(-32603, 'private-provider-secret')),
        'failed': lambda: setattr(n.client, 'status', failure),
        'interrupted': lambda: setattr(n.client, 'status', failure),
    }
    setup_failure[failure]()
    before = transcript_rows(n.db, n.ref.session_id)
    try:
        reply = await mutate(n)
        assert 'error' in reply, reply
        assert not n.authority.sessions[n.ref.session_id].compression_in_progress
        if failure in {'wrong-thread', 'resume-error'}:
            assert reply['error']['message'] == 'runtime_coordination_required'
            assert reply['error']['data']['detail'] == (
                'Codex native compression failed while restoring or compacting the existing thread')
            assert 'private-provider-secret' not in json.dumps(reply)
            assert not any(method == 'thread/compact/start' for method, _ in n.client.calls)
            assert n.client.closed
        assert not any(method == 'thread/start' for method, _ in n.client.calls)
        assert transcript_rows(n.db, n.ref.session_id) == before
        assert not n.db.state_meta.list_prefix('gateway.mutation.v1.')
        assert session_row(n.db, n.ref.session_id)['runtime_generation'] == n.before['runtime_generation']
    finally:
        await n.owner.close()


@pytest.mark.asyncio
async def test_resume_refresh_keeps_blocked_native_compression_and_its_receipt(native, monkeypatch):
    from gateway import run, session_policy_refresh
    from gateway.session_policy import policy_for_source
    from persistence.workers.vocabulary import CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY
    n = native
    live = n.authority.sessions[n.ref.session_id]
    n.resident._codex_session = transport.CodexAppServerSession(
        cwd=n.before['cwd'], resume_thread_id='original-thread', client_factory=lambda **kw: n.client)
    n.resident._codex_session.ensure_started()
    config_path = Path(n.authority.profile_id) / 'config.yaml'
    config = json.loads(config_path.read_text())
    config['agent']['max_turns'] = 7
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a, **k: json.loads(config_path.read_text()))
    before_policy = policy_for_source(n.authority.runner, live.source)
    viewer = AuthorityConnection(n.authority, object(), {'user_id': 'human'})
    later = AuthorityConnection(n.authority, object(), {'user_id': 'human'})
    n.client.release.clear()
    task = asyncio.create_task(mutate(n))
    try:
        assert await asyncio.to_thread(n.client.started.wait, 10)
        assert live.compression_in_progress
        async with asyncio.timeout(10):
            resumed = await viewer.dispatch({'id': 2, 'method': 'session.resume', 'params': {
                'session_id': n.ref.session_id, 'omit_messages': True}})
        assert 'result' in resumed, resumed
        assert not task.done()
        assert policy_for_source(n.authority.runner, live.source) == before_policy
        assert session_row(n.db, n.ref.session_id)['runtime_generation'] == n.before['runtime_generation']
        assert n.evictions == [] and not n.client.closed
        n.client.release.set()
        reply = await asyncio.wait_for(task, 10)
        assert reply.get('result', {}).get('native') is True, reply
        assert not live.compression_in_progress
        assert await mutate(n) == reply
        assert n.db.sessions.get_model_config_value(n.ref.session_id, CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY) is None
        assert n.evictions == []

        publish = session_policy_refresh._publish

        async def publish_with_locks(*args, **kwargs):
            assert live.claim_gate.locked() and live.mutation_lock.locked()
            await publish(*args, **kwargs)
            assert live.claim_gate.locked() and live.mutation_lock.locked()

        monkeypatch.setattr(session_policy_refresh, '_publish', publish_with_locks)
        async with asyncio.timeout(10):
            refreshed = await later.dispatch({'id': 3, 'method': 'session.resume', 'params': {
                'session_id': n.ref.session_id, 'omit_messages': True}})
        assert 'result' in refreshed, refreshed
        assert policy_for_source(n.authority.runner, live.source).max_turns == 7
        assert session_row(n.db, n.ref.session_id)['runtime_generation'] == n.before['runtime_generation'] + 1
        assert n.evictions == [live.route]
        assert await mutate(n) == reply, 'policy refresh must retain the compression receipt'
    finally:
        n.client.release.set()
        await asyncio.gather(task, return_exceptions=True)
        await viewer.close()
        await later.close()
        await n.owner.close()


@pytest.mark.asyncio
async def test_disconnected_caller_keeps_claim_until_native_completion_and_receipt(native):
    from gateway.session_mutations import mutate_session
    n = native
    n.client.release.clear()
    task = asyncio.create_task(mutate_session(n.authority, n.owner.actor, n.ref, n.params))
    try:
        assert await asyncio.to_thread(n.client.started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        live = n.authority.sessions[n.ref.session_id]
        assert live.claim_gate.locked()
        assert live.compression_in_progress
        assert not n.client.closed
        n.client.release.set()
        # Acquiring the gate waits for the tracked owner task's receipt/publication.
        async with asyncio.timeout(10):
            async with live.claim_gate:
                assert not live.compression_in_progress
        reply = await mutate(n)
        assert reply.get('result', {}).get('native') is True, reply
        assert [m for m, _ in n.client.calls].count('thread/compact/start') == 1
    finally:
        n.client.release.set()
        await n.owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('hot', ['cold', 'unstarted'])
async def test_stop_before_native_adapter_registration_cancels_claim_and_allows_retry(native, monkeypatch, hot):
    from contextlib import contextmanager
    from agent import runtime_scope
    from persistence.workers.vocabulary import CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY
    n = native
    live = n.authority.sessions[n.ref.session_id]
    if hot == 'unstarted':
        n.resident._codex_session = transport.CodexAppServerSession(
            cwd=n.before['cwd'], resume_thread_id='original-thread', client_factory=lambda **kw: n.client)
    entered, release = threading.Event(), threading.Event()
    bind_profile_scope = runtime_scope.bind_profile_scope

    @contextmanager
    def blocked_profile_scope(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        with bind_profile_scope(*args, **kwargs) as scope:
            yield scope

    monkeypatch.setattr(runtime_scope, 'bind_profile_scope', blocked_profile_scope)
    before = transcript_rows(n.db, n.ref.session_id)
    task = asyncio.create_task(mutate(n))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        assert live.compression_in_progress and live.native_compression is None
        reply = await n.owner.dispatch({'id': 2, 'method': 'session.interrupt', 'params': {
            'session_id': n.ref.session_id, 'execution_generation': n.before['runtime_generation']}})
        assert 'result' in reply, reply
        assert live.claim_gate.locked() and not task.done()
        release.set()
        reply = await asyncio.wait_for(task, 10)
        assert reply.get('error', {}).get('message') == 'runtime_coordination_required', reply
        assert n.client.calls == []
        assert not n.client.started.is_set()
        assert not n.db.state_meta.list_prefix('gateway.mutation.v1.')
        assert not n.db.runtime.has_mutation_receipt(n.owner.actor.subject, n.ref.session_id, n.params['request_id'])
        assert transcript_rows(n.db, n.ref.session_id) == before
        assert session_row(n.db, n.ref.session_id) == n.before
        assert n.db.sessions.get_model_config_value(n.ref.session_id, CODEX_COMPACTION_PENDING_MODEL_CONFIG_KEY) is None
        assert not live.claim_gate.locked() and not live.compression_in_progress
        assert live.native_compression is None and not live.compression_interrupt_requested

        reply = await mutate(n)
        assert reply.get('result', {}).get('status') == 'completed', reply
        assert [m for m, _ in n.client.calls].count('thread/compact/start') == 1
        assert not any(m == 'thread/start' for m, _ in n.client.calls)
        assert transcript_rows(n.db, n.ref.session_id) == before
        assert not live.compression_interrupt_requested
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await n.owner.close()


@pytest.mark.asyncio
async def test_stop_interrupts_native_compression_without_releasing_the_running_thread(native):
    n = native
    n.client.release.clear()
    task = asyncio.create_task(mutate(n))
    try:
        assert await asyncio.to_thread(n.client.started.wait, 10)
        reply = await n.owner.dispatch({'id': 2, 'method': 'session.interrupt', 'params': {
            'session_id': n.ref.session_id, 'execution_generation': n.before['runtime_generation']}})
        assert 'result' in reply, reply
        assert n.authority.sessions[n.ref.session_id].claim_gate.locked()
        assert not n.client.closed
        n.client.release.set()
        reply = await asyncio.wait_for(task, 10)
        assert 'error' in reply, reply
        assert not n.authority.sessions[n.ref.session_id].compression_in_progress
        assert n.client.closed
        assert not n.db.state_meta.list_prefix('gateway.mutation.v1.')
    finally:
        n.client.release.set()
        await n.owner.close()
