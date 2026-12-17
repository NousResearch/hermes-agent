"""Session-scoped compression threshold policy edits."""
import json
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_holder import raw_holder


BEFORE = (
    'model: {default: m1, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
    'compression: {threshold: 0.45}\n'
    'platform_toolsets: {cli: [terminal]}\n'
)


def _runner(store):
    runner = SimpleNamespace(
        session_store=store,
        _session_db=None,  # 由 initialize 后的权威层提供；旧 SessionDB 已随 v0.23.3 弃用
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: None,
        _evict_cached_agent=lambda route: None,
        _set_session_reasoning_override=lambda route, value: None,
        _resolve_session_agent_runtime=lambda **kwargs: ('m1', {}),
        _handle_message=None,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return runner


def test_policy_threshold_is_a_strict_optional_tier():
    from gateway.session_policy import session_compression_threshold

    policy = SimpleNamespace(config=lambda *args, **kwargs: {'compression': {'session_threshold_tokens': 262_144}})
    assert session_compression_threshold(policy) == 262_144
    assert session_compression_threshold(SimpleNamespace(config=lambda *args, **kwargs: {})) is None
    assert session_compression_threshold(
        SimpleNamespace(config=lambda *args, **kwargs: {'compression': {'session_threshold_tokens': True}})
    ) is None


def test_worker_construct_carries_the_session_threshold():
    from gateway.session_worker_construct import construct_kwargs

    inputs = {
        'fallback_model': None,
        'ephemeral_system_prompt': None,
        'prefill_messages': None,
        'session_compression_threshold_tokens': 524_288,
    }
    frame = {'policy': {'request_json': json.dumps({'construct_v1': inputs})}}
    assert construct_kwargs(frame)['session_compression_threshold_tokens'] == 524_288

    legacy = {key: value for key, value in inputs.items() if key != 'session_compression_threshold_tokens'}
    legacy_frame = {'policy': {'request_json': json.dumps({'construct_v1': legacy})}}
    assert construct_kwargs(legacy_frame)['session_compression_threshold_tokens'] is None


def test_breakdown_policy_falls_back_to_the_persisted_receipt(monkeypatch):
    from gateway.session_tui_reads import breakdown_policy

    from persistence.core.errors import AuthorityRefusal

    frozen = SimpleNamespace(config_json='{}')
    monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda *args: (_ for _ in ()).throw(
        AuthorityRefusal('storage_unavailable')
    ))
    receipt = SimpleNamespace(policy={'config_json': '{}'})
    bindings = SimpleNamespace(receipt=lambda sid: receipt)
    monkeypatch.setattr('gateway.session_tui_reads.authority_persistence',
                        lambda authority: SimpleNamespace(bindings=bindings))
    monkeypatch.setattr('gateway.session_policy.restore_policy', lambda raw: frozen)

    assert breakdown_policy(SimpleNamespace(runner=object(), db=object()), SimpleNamespace(source=object()), 'sid') is frozen


def test_committed_threshold_updates_cached_agent_without_evicting(monkeypatch):
    from gateway.session_mutations import _project_committed

    compressor = SimpleNamespace(applied=[])
    compressor.set_session_compression_threshold = compressor.applied.append
    agent = SimpleNamespace(context_compressor=compressor)
    evicted = []
    runner = SimpleNamespace(
        _resident_agent_for=lambda route: agent,
        _evict_cached_agent=lambda route: evicted.append(route),
    )
    source = SimpleNamespace(chat_id='chat')
    live = SimpleNamespace(route='route', source=source)
    authority = SimpleNamespace(
        runner=runner,
        sessions={'sid': live},
        _schedule=lambda ref: None,
    )
    ref = SimpleNamespace(session_id='sid')
    monkeypatch.setattr('gateway.session_local.publish_local_policy', lambda *args, **kwargs: None)
    monkeypatch.setattr('gateway.session_local.local_session_info', lambda *args, **kwargs: {})
    live.event_stream = SimpleNamespace(publish=lambda *args, **kwargs: None)
    monkeypatch.setattr('gateway.session_policy.session_compression_threshold', lambda policy: 262_144)
    monkeypatch.setattr('gateway.session_policy.policy_for_source', lambda *args: object())

    _project_committed(authority, ref, 'compression_threshold', {'compression_threshold_tokens': 262_144})

    assert compressor.applied == [262_144]
    assert evicted == []


async def _call(connection, method, **params):
    reply = await connection.dispatch({'id': 1, 'method': method, 'params': params})
    assert 'result' in reply, reply
    return reply['result']


def _policy(authority, session_id):
    from gateway.session_policy import policy_for_source
    return policy_for_source(authority.runner, authority.sessions[session_id].source)


@pytest.mark.parametrize('tokens', [None, True, False, '262144', 0, 256_000, 262_143, 524_287, 524_289])
def test_compression_threshold_validation_accepts_only_the_two_tiers(tokens):
    from persistence.authority.runtime import parse_mutation
    from persistence.core.errors import AuthorityRefusal

    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        parse_mutation('compression_threshold', {'tokens': tokens})

    parse_mutation('compression_threshold', {'tokens': 262_144})
    parse_mutation('compression_threshold', {'tokens': 524_288})


@pytest.mark.asyncio
async def test_compression_threshold_is_persisted_per_session_and_survives_owner_restart(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(BEFORE)
    monkeypatch.setattr(run, '_hermes_home', home)
    store = SessionStore(home / 'sessions', GatewayConfig())
    first = await initialize_session_authority(_runner(store), profile_id=str(home), instance_id='first')
    owner = AuthorityConnection(first, object(), {'user_id': 'human'})
    try:
        session_a = (await _call(owner, 'session.create', request_id='a', source='cli', cwd=str(tmp_path)))['session_id']
        session_b = (await _call(owner, 'session.create', request_id='b', source='cli', cwd=str(tmp_path)))['session_id']
        snap = first.persistence.sessions.get(session_a)
        raw_holder(first.persistence)._execute_write(lambda conn: conn.execute(
            "INSERT INTO session_admissions(admission_id,request_id,principal_id,target_session_id,lineage_json,"
            "payload_json,payload_digest,intent,status,owner_epoch,generation) "
            "VALUES('busy-a','busy-r','p',?,'[]','{}','d','queue','started',1,1)",
            (session_a,),
        ))
        refused = await owner.dispatch({'id': 'busy-tier', 'method': 'session.mutate', 'params': dict(
            session_id=session_a, request_id='busy-tier', operation='compression_threshold',
            payload={'tokens': 262_144}, expected_revision=snap.runtime_revision,
            expected_generation=snap.runtime_generation)})
        assert refused['error']['message'] == 'session_busy'
        raw_holder(first.persistence)._execute_write(lambda conn: conn.execute(
            "DELETE FROM session_admissions WHERE admission_id='busy-a'"))
        result = await _call(
            owner,
            'session.mutate',
            session_id=session_a,
            request_id='tier-a',
            operation='compression_threshold',
            payload={'tokens': 524_288},
            expected_revision=snap.runtime_revision,
            expected_generation=snap.runtime_generation,
        )
        assert result['compression_threshold_tokens'] == 524_288
        assert json.loads(_policy(first, session_a).config_json)['compression']['session_threshold_tokens'] == 524_288
        assert 'session_threshold_tokens' not in json.loads(_policy(first, session_b).config_json)['compression']
        breakdown = await _call(owner, 'session.context_breakdown', session_id=session_a)
        assert breakdown['compression_threshold_tokens'] == 524_288
        assert breakdown['effective_compression_threshold_tokens'] is None
        untouched = await _call(owner, 'session.context_breakdown', session_id=session_b)
        assert untouched['compression_threshold_tokens'] is None
        before_noop = first.persistence.sessions.get(session_a).runtime_generation
        noop = await _call(
            owner,
            'session.mutate',
            session_id=session_a,
            request_id='tier-a-noop',
            operation='compression_threshold',
            payload={'tokens': 524_288},
            expected_revision=first.persistence.sessions.get(session_a).runtime_revision,
            expected_generation=before_noop,
        )
        assert noop['status'] == 'noop'
        assert first.persistence.sessions.get(session_a).runtime_generation == before_noop
    finally:
        await owner.close()

    restarted = await initialize_session_authority(_runner(store), profile_id=str(home), instance_id='second')
    viewer = AuthorityConnection(restarted, object(), {'user_id': 'human'})
    try:
        await _call(viewer, 'session.resume', session_id=session_a)
        await _call(viewer, 'session.resume', session_id=session_b)
        assert json.loads(_policy(restarted, session_a).config_json)['compression']['session_threshold_tokens'] == 524_288
        assert 'session_threshold_tokens' not in json.loads(_policy(restarted, session_b).config_json)['compression']
    finally:
        await viewer.close()
        store.close_all_db_handles()