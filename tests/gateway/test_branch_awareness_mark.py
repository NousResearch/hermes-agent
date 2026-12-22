"""The canonical ``session.mutate`` branch of a chat that holds watched mail keeps the awareness mark on
the branch's own row (a managed worker reads only its own session), after the copy publishes its
``_fork_after_row_id``; a ``reset`` of that chat starts unmarked, and a branch of a plain chat stays so."""
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.asyncio
async def test_mutation_branch_keeps_the_awareness_mark_and_reset_does_not(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    authority._schedule = lambda ref: None
    owner = SessionActor('uid:1000', 'default', frozenset({'session:create', 'session:read', 'session:submit',
                                                        'session:control'}), 'native')
    persistence = authority.persistence
    try:
        children = {}
        for name, marked in (('mail', True), ('plain', False)):
            ref = create_local_session(authority, owner, {'request_id': name, 'source': 'gui', 'cwd': str(tmp_path),
                                                          'model': 'fixture', 'toolsets': []})
            seed_messages(persistence, ref.session_id, {'role': 'assistant', 'content': f'{name} alert'})
            if marked:
                persistence.sessions.patch_model_config_at_tip(ref.session_id, {'awareness_data': True})
            row = session_row(persistence, ref.session_id)
            branched = await mutate_session(authority, owner, ref, dict(
                session_id=ref.session_id, request_id=f'{name}-branch', expected_revision=row['runtime_revision'],
                expected_generation=row['runtime_generation'], operation='branch', payload={}))
            children[f'{name}-branch'] = (branched['branched_session_id'], marked)
            row = session_row(persistence, ref.session_id)
            reset = await mutate_session(authority, owner, ref, dict(
                session_id=ref.session_id, request_id=f'{name}-reset', expected_revision=row['runtime_revision'],
                expected_generation=row['runtime_generation'], operation='reset', payload={}))
            children[f'{name}-reset'] = (reset['target_session_id'], False)
        for label, (sid, marked) in children.items():
            config = dict(persistence.sessions.get(sid).model_config or {})
            assert bool(config.get('awareness_data')) is marked, (label, config)
            if label.endswith('-branch'):
                assert config.get('_branched_from') and '_fork_after_row_id' in config, (label, config)
    finally:
        store.close_all_db_handles()
