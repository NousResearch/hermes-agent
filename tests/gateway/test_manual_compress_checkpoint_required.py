"""``compression.checkpoint_required`` on the canonical manual ``/compress`` path.

The gate is about lossy rewrites: a summary that would replace history needs the session's memory
provider to take its durable pre-compress checkpoint first (or refuse fail-closed). It must not
disable ``/compress`` for sessions whose provider does implement checkpoint API v2, and a
read-only ``--preview`` (which commits nothing) is never blocked. A cold session has no resident
agent to own the provider, so the preparation path builds a throwaway provider fork and releases
it after the checkpoint.
"""
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_seed import seed_messages
from tests.fixtures.storage_read import session_row
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class _CheckpointManager:
    """MemoryManager stand-in exposing the v2 checkpoint API contract."""

    def __init__(self, *, capable=True, failure=None):
        self.capable = capable
        self.failure = failure
        self.calls = []

    def supports_pre_compress_checkpoint(self, api_version):
        return self.capable

    def on_pre_compress(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.failure is not None:
            raise self.failure
        return 'CHECKPOINT_INSIGHT'


class _ColdFork:
    """Throwaway provider agent handed back by ``_cold_checkpoint_agent`` in tests."""

    def __init__(self, manager):
        self._memory_manager = manager
        self.released = False

    def release_clients(self):
        self.released = True


def _setup(tmp_path, monkeypatch, *, checkpoint_required=True, resident=None, runtime=None):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from agent.context_compressor import ContextCompressor

    monkeypatch.setattr(
        run, '_load_gateway_config',
        lambda *_a, **_k: {'compression': {'checkpoint_required': checkpoint_required}})
    monkeypatch.setattr(ContextCompressor, '__init__', lambda self, *a, **k: None)

    summarized = []

    def compress(self, messages, **kw):
        summarized.append(kw.get('memory_context'))
        return [{'role': 'user', 'content': 'summary', '_compressed_summary': True}]

    monkeypatch.setattr(ContextCompressor, 'compress', compress)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    runner = SimpleNamespace(
        session_store=store, _session_db=db, adapters={}, _draining=False,
        _evict_cached_agent=lambda route: None,
        _cached_agent_for=lambda route: resident,
        _resolve_session_agent_runtime=lambda **k: ('frozen', runtime or {}),
    )
    authority = SessionAuthority(
        runner, profile_id=str(tmp_path), instance_id='owner',
        persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(
        request_id='checkpoint', source='tui', cwd=str(tmp_path), model='frozen', toolsets=[]))
    for i in range(4):
        seed_messages(db, ref.session_id, {'role': 'user', 'content': f'question {i}'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': f'answer {i}'})
    return owner, db, ref, summarized


async def _dispatch(owner, db, ref, payload, request_id='compress'):
    before = session_row(db, ref.session_id)
    reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': request_id,
        'expected_revision': before['runtime_revision'],
        'expected_generation': before['runtime_generation'],
        'operation': 'compress', 'payload': payload}})
    return before, reply


@pytest.mark.asyncio
async def test_preview_is_never_blocked_by_checkpoint_required(tmp_path, monkeypatch):
    """``--preview`` commits nothing, so the checkpoint gate (and a cold provider fork) must not run."""
    from gateway import session_mutation_compress as smc

    built = []
    monkeypatch.setattr(smc, '_cold_checkpoint_agent', lambda *a, **k: built.append(a))
    owner, db, ref, summarized = _setup(tmp_path, monkeypatch, resident=None)
    try:
        before, reply = await _dispatch(owner, db, ref, {'preview': True}, request_id='preview')
        assert reply.get('result', {}).get('status') == 'preview', reply
        assert summarized == [] and built == []
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) == (
            before['runtime_revision'], before['runtime_generation'])
        assert not db.state_meta.list_prefix('gateway.mutation.v1.')
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_capable_resident_provider_takes_the_required_checkpoint_and_commits(tmp_path, monkeypatch):
    """A provider implementing checkpoint API v2 satisfies the gate; manual /compress proceeds."""
    manager = _CheckpointManager()
    resident = SimpleNamespace(_memory_manager=manager)
    owner, db, ref, summarized = _setup(tmp_path, monkeypatch, resident=resident)
    try:
        before, reply = await _dispatch(owner, db, ref, {})
        assert 'error' not in reply, reply
        assert summarized == ['CHECKPOINT_INSIGHT']
        assert manager.calls and manager.calls[0][1]['require_checkpoint'] is True
        assert manager.calls[0][1]['checkpoint_api_version'] == 2
        assert len(manager.calls[0][0]) == 8, 'checkpoint receives the direct head being compressed'
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) != (
            before['runtime_revision'], before['runtime_generation'])
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_incapable_provider_refuses_fail_closed_before_summarizing(tmp_path, monkeypatch):
    """No v2 capability: the old fail-closed refusal stands, with the reason in ``detail``."""
    manager = _CheckpointManager(capable=False)
    owner, db, ref, summarized = _setup(
        tmp_path, monkeypatch, resident=SimpleNamespace(_memory_manager=manager))
    try:
        before, reply = await _dispatch(owner, db, ref, {})
        assert reply['error']['message'] == 'compression_checkpoint_required', reply
        assert 'does not implement checkpoint API v2' in reply['error']['data']['detail']
        assert summarized == [], 'an uncheckpointed summary must never run'
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) == (
            before['runtime_revision'], before['runtime_generation'])
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_cold_session_builds_and_releases_a_provider_fork_for_the_checkpoint(tmp_path, monkeypatch):
    """No resident agent (gateway restart / eviction): the fork carries the provider for this
    session, its checkpoint satisfies the gate, and it is released afterwards."""
    from gateway import session_mutation_compress as smc

    manager = _CheckpointManager()
    fork = _ColdFork(manager)
    calls = []

    def build(policy, model, runtime, target, live, store):
        calls.append({'model': model, 'target': target, 'route': live.route, 'store': store})
        return fork

    monkeypatch.setattr(smc, '_cold_checkpoint_agent', build)
    owner, db, ref, summarized = _setup(tmp_path, monkeypatch, resident=None)
    try:
        _, reply = await _dispatch(owner, db, ref, {})
        assert 'error' not in reply, reply
        assert len(calls) == 1 and calls[0]['model'] == 'frozen' and calls[0]['target'] == ref.session_id
        assert summarized == ['CHECKPOINT_INSIGHT']
        assert manager.calls and manager.calls[0][1]['require_checkpoint'] is True
        assert fork.released is True, 'the throwaway provider fork must not leak after the checkpoint'
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_cold_session_checkpoint_failure_refuses_and_releases_the_fork(tmp_path, monkeypatch):
    from gateway import session_mutation_compress as smc

    manager = _CheckpointManager(failure=RuntimeError('durable store unreachable'))
    fork = _ColdFork(manager)
    monkeypatch.setattr(smc, '_cold_checkpoint_agent', lambda *a, **k: fork)
    owner, db, ref, summarized = _setup(tmp_path, monkeypatch, resident=None)
    try:
        before, reply = await _dispatch(owner, db, ref, {})
        assert reply['error']['message'] == 'compression_checkpoint_required', reply
        assert 'checkpoint API v2 failed' in reply['error']['data']['detail']
        assert summarized == []
        assert fork.released is True
        after = session_row(db, ref.session_id)
        assert (after['runtime_revision'], after['runtime_generation']) == (
            before['runtime_revision'], before['runtime_generation'])
    finally:
        await owner.close()


def test_cold_checkpoint_fork_initializes_the_memory_provider_for_this_session(monkeypatch):
    """The fork loads the memory provider (skip_memory=False), scoped to the session it checkpoints
    for — not a bare LLM-only agent, and not a subagent context."""
    import sys
    from gateway import session_mutation_compress as smc

    captured = {}
    fake_agent = SimpleNamespace()

    def fake_aiagent(**kwargs):
        captured.update(kwargs)
        return fake_agent

    monkeypatch.setitem(sys.modules, 'run_agent', SimpleNamespace(AIAgent=fake_aiagent))
    from gateway.config import Platform

    source = SimpleNamespace(platform=Platform.LOCAL, user_id='u1', chat_id='chat-1',
                             thread_id=None, user_name=None, user_id_alt=None, chat_name=None, chat_type=None)
    live = SimpleNamespace(source=source, route='agent:main:local:chat-1')
    store = object()
    policy = SimpleNamespace(ignore_rules=False)
    agent = smc._cold_checkpoint_agent(policy, 'frozen', {'api_key': 'k'}, 'session-1', live, store)
    assert agent is fake_agent
    assert captured['model'] == 'frozen' and captured['api_key'] == 'k'
    assert captured['skip_memory'] is False and captured['enabled_toolsets'] == ['memory']
    assert captured['session_id'] == 'session-1' and captured['persistence'] is store
    assert captured['platform'] == 'cli' and captured['gateway_session_key'] == 'agent:main:local:chat-1'
    assert captured['user_id'] == 'u1' and captured['chat_id'] == 'chat-1'
    assert captured['quiet_mode'] is True and captured['max_iterations'] == 4

    smc._cold_checkpoint_agent(SimpleNamespace(ignore_rules=True), 'frozen', {}, 'session-2', live, store)
    assert captured['skip_memory'] is True, 'a bypass session runs without external memory, so its fork does too'
