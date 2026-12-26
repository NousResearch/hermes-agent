"""A canonical conversation owns its children across parent-agent cache rebuilds."""
import weakref
from types import SimpleNamespace

import pytest

from gateway.session_ancillary import _owner_objects
from agent.subagents import registry


class Agent:
    pass


def test_roster_and_controls_keep_children_after_parent_rebuild(monkeypatch):
    old_parent, replacement = Agent(), Agent()
    old_parent.session_id = replacement.session_id = 'same-conversation'
    live = SimpleNamespace()
    child = Agent()
    child._delegate_parent_ref = weakref.ref(old_parent)
    other = Agent()
    other._delegate_parent_ref = weakref.ref(old_parent)
    records = {
        'owned': {'subagent_id': 'owned', 'agent': child, 'owner_live_session': live},
        'foreign': {'subagent_id': 'foreign', 'agent': other, 'owner_live_session': SimpleNamespace()},
        'unstamped': {'subagent_id': 'unstamped', 'agent': other},
    }
    monkeypatch.setattr(registry, '_active_subagents', records)
    from gateway import session_managed_worker
    monkeypatch.setattr(session_managed_worker, 'managed_policy', lambda authority, ref: None)
    authority = SimpleNamespace(sessions={'logical': live}, agent=lambda ref: replacement)
    ref = SimpleNamespace(session_id='logical')
    agent, visible = _owner_objects(authority, ref)
    assert agent is replacement
    assert [r['subagent_id'] for r in visible] == ['owned']
    authority.agent = lambda ref: None
    assert [r['subagent_id'] for r in _owner_objects(authority, ref)[1]] == ['owned']
    # Reusing the same durable ID with another LiveSession must not transfer access.
    authority.sessions['logical'] = SimpleNamespace()
    assert _owner_objects(authority, ref)[1] == []


def test_child_registration_inherits_the_canonical_owner(monkeypatch):
    from agent.subagents import child_run
    parent, child = Agent(), Agent()
    live = SimpleNamespace()
    # The child captured the token before its parent turn restored its callbacks.
    child._canonical_session_owner = live
    parent._canonical_session_owner = None
    parent.session_id = 'same-conversation'
    child._subagent_id = 'child-fixture'
    saved = []
    monkeypatch.setattr(child_run, '_register_subagent', saved.append)
    child_run._register_child(child, parent, 'fixture', owner_session_id=None,
                              owner_transport=None, owner_session_record=None)
    assert saved[0]['owner_live_session'] is live
    # The steer-authority dict keeps its own meaning: the canonical token never replaces it.
    assert saved[0]['owner_session_record'] is None
    assert child._canonical_session_owner is live


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['session.mutate', 'compression_exhausted'])
async def test_local_reset_keeps_the_live_session_but_not_its_old_children(tmp_path, monkeypatch, path):
    from agent.subagents import child_run
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_automation import reset_and_rehome_messages
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_mutations import mutate_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    monkeypatch.setattr(registry, '_active_subagents', {})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fixture')
    runner.session_authority = authority
    authority._schedule = lambda ref: None
    owner = SessionActor('uid:1000', 'default', frozenset({'session:create', 'session:read', 'session:submit',
                                                           'session:control'}), 'native')
    ref = create_local_session(authority, owner, {'request_id': 'r', 'source': 'gui', 'cwd': str(tmp_path),
                                                  'model': 'fixture', 'toolsets': []})
    live = authority.sessions[ref.session_id]
    parent, child = Agent(), Agent()
    parent.session_id = ref.session_id
    child._subagent_id, child._canonical_session_owner = 'before-reset', live
    child_run._register_child(child, parent, 'fixture', owner_session_id=None,
                              owner_transport=None, owner_session_record=None)
    assert [r['subagent_id'] for r in _owner_objects(authority, ref)[1]] == ['before-reset']

    if path == 'session.mutate':
        row = store.persistence.sessions.get(ref.session_id)
        await mutate_session(authority, owner, ref, dict(
            session_id=ref.session_id, request_id='reset', expected_revision=row.runtime_revision,
            expected_generation=row.runtime_generation, operation='reset', payload={}))
    else:
        await reset_and_rehome_messages(runner, live.route, ref.session_id)

    assert authority.sessions[ref.session_id] is live
    assert _owner_objects(authority, ref)[1] == []
    # A worker the still-running child spawns later must not rejoin the fresh conversation.
    assert child._canonical_session_owner is None
    store.close_all_db_handles()
