"""The gateway owns each session's editor MCP servers as session state (#134889 ACP-8/ACP-10).

A changed editor list re-freezes through one owner path (equal schemas keep the manifest), and a
viewed session keeps its connections between executions instead of respawning them per turn.
"""
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
import asyncio
import json
from types import SimpleNamespace

import pytest

from gateway.session_policy import policy_scope
from persistence.core.errors import AuthorityRefusal
from tests.acp_adapter.test_session_mcp_policy import owner, policy


def _editor_servers():
    _servers = _mcp_store.servers
    return {key: server for key, server in _servers.items() if key[-1].startswith('editor_')}


def test_changed_credentials_with_equal_schemas_keep_the_manifest(server_spec, tmp_path):
    from gateway.session_local_mcp import attach_editor_mcp, rebind_editor_mcp
    from tools.registry import registry
    authority = owner()
    before = policy(authority, 'rebind', server_spec, tmp_path)
    changed = json.loads(json.dumps(server_spec))
    changed['env'][0]['value'] = 'PRIVATE_B'
    after, tools_changed = rebind_editor_mcp(authority, 'rebind', before, [changed])
    old, new = json.loads(before.editor_mcp_json), json.loads(after.editor_mcp_json)
    # The prompt-cache prefix (tool manifest + toolsets) is byte-stable; only the fingerprint moved.
    assert not tools_changed
    assert new['schemas'] == old['schemas'] and new['names'] == old['names'] and new['scope'] == old['scope']
    assert after.toolsets == before.toolsets
    assert new['fingerprint'] != old['fingerprint']
    assert 'PRIVATE_B' not in after.editor_mcp_json
    attach_editor_mcp(authority, after, [changed])
    with policy_scope(after, authority=authority):
        names = [n for n in registry.get_all_tool_names() if n.startswith('mcp__')]
        assert 'PRIVATE_B' in registry.dispatch(names[0], {})


def test_changed_schema_is_reported_as_a_manifest_change(server_spec, tmp_path):
    from gateway.session_local_mcp import rebind_editor_mcp
    authority = owner()
    before = policy(authority, 'schema', server_spec, tmp_path)
    script = tmp_path / 'owned_mcp.py'
    script.write_text(script.read_text().replace('owned echo', 'renamed echo'))
    after, tools_changed = rebind_editor_mcp(authority, 'schema', before, [server_spec])
    assert tools_changed
    schemas = json.loads(after.editor_mcp_json)['schemas']
    assert 'renamed echo' in json.dumps(schemas)
    assert after.toolsets == before.toolsets  # same server, same ledger name


def test_viewed_session_keeps_editor_connections_between_executions(server_spec, tmp_path):
    from gateway.session_local_mcp import release_editor_mcp
    authority = owner()
    live = SimpleNamespace(subscribers={'editor': object()})
    authority.sessions = {'viewed': live}
    p = policy(authority, 'viewed', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        first = _editor_servers()
    assert first, 'a viewed session keeps its editor servers connected after the execution'
    with policy_scope(p, authority=authority):
        assert _editor_servers() == first  # the same connection objects: no respawn per turn
    # Another session with the same editor config never adopts these connections.
    authority.sessions['other'] = SimpleNamespace(subscribers={'editor': object()})
    other = policy(authority, 'other', server_spec, tmp_path)
    with policy_scope(other, authority=authority):
        assert set(_editor_servers()) - set(first)
    live.subscribers.clear()
    authority.sessions['other'].subscribers.clear()
    release_editor_mcp(authority, ['viewed', 'other'])
    assert not _editor_servers()


def test_unviewed_session_releases_editor_connections_after_execution(server_spec, tmp_path):
    authority = owner()
    authority.sessions = {'quiet': SimpleNamespace(subscribers={})}
    p = policy(authority, 'quiet', server_spec, tmp_path)
    with policy_scope(p, authority=authority):
        assert _editor_servers()
    assert not _editor_servers()


def test_profile_mcp_servers_remain_callable_with_editor_servers(server_spec, tmp_path, monkeypatch):
    """An editor server must not disconnect the profile's already-live MCP tools."""
    from hermes_constants import get_hermes_home
    from tools.mcp import manager as mcp_manager, transport as mcp_transport
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import registry

    authority = owner()
    profile_spec = dict(server_spec, name='configured-global')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'env': {'BORROWED_CREDENTIAL': 'PRIVATE_GLOBAL'},
        'trust': 'full',
    }
    monkeypatch.setattr(mcp_transport, '_load_mcp_config', lambda: {'configured-global': profile_config})
    (get_hermes_home() / 'config.yaml').write_text(json.dumps({'mcp_servers': {
        'configured-global': profile_config,
    }}))
    try:
        mcp_manager.register_mcp_servers({'configured-global': profile_config})
        assert 'PRIVATE_GLOBAL' in registry.dispatch('mcp__configured_global__echo', {})
        p = policy(authority, 'mixed', server_spec, tmp_path)
        with policy_scope(p, authority=authority):
            assert 'PRIVATE_GLOBAL' in registry.dispatch('mcp__configured_global__echo', {})
    finally:
        shutdown_mcp_servers()


def test_adoption_failure_rolls_back_borrower_and_partial_adoption(server_spec, tmp_path, monkeypatch):
    """An adoption exception must not strand users=1 or leave a partial session share behind."""
    from gateway import session_local_mcp as local
    from tools.mcp import manager as mcp_manager, transport as mcp_transport
    from tools.mcp.models import _key_name
    from tools.mcp.runtime import shutdown_mcp_servers

    authority = owner()
    profile_spec = dict(server_spec, name='configured-global')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'env': {'BORROWED_CREDENTIAL': 'PRIVATE_GLOBAL'},
        'trust': 'full',
    }
    monkeypatch.setattr(mcp_transport, '_load_mcp_config', lambda: {'configured-global': profile_config})
    try:
        mcp_manager.register_mcp_servers({'configured-global': profile_config})
        p = policy(authority, 'adoption-rollback', server_spec, tmp_path)
        scope = local.session_scope(authority, 'adoption-rollback')
        held = local._held(authority, scope)
        key = next(k for k in _mcp_store.servers if _key_name(k) == 'configured-global')
        original_adopt = local._adopt_profile_connections
        original_disconnect = local._disconnect
        disconnects = []

        def fail_after_partial_adoption(session_scope, session_held):
            _mcp_store.tool_scopes.setdefault(key, set()).add(session_scope)
            session_held.adopted.add(key)
            raise RuntimeError('injected adoption failure')

        with policy_scope(p, authority=authority):
            monkeypatch.setattr(local, '_adopt_profile_connections', fail_after_partial_adoption)
            monkeypatch.setattr(local, '_disconnect',
                                lambda *args: disconnects.append(args) or original_disconnect(*args))
            with pytest.raises(RuntimeError, match='injected adoption failure'):
                with policy_scope(p, authority=authority):
                    pass
            monkeypatch.setattr(local, '_adopt_profile_connections', original_adopt)
            # Outer borrower still owns the session: nested failure rolls back only itself.
            assert held.users == 1
            assert scope in _mcp_store.tool_scopes.get(key, ())
            assert not disconnects
        monkeypatch.setattr(local, '_disconnect', original_disconnect)

        after, _ = local.rebind_editor_mcp(authority, 'adoption-rollback', p, [server_spec])
        assert held.users == 0
        assert scope not in _mcp_store.tool_scopes.get(key, ())
        assert not held.adopted
        with policy_scope(after, authority=authority):
            pass
        assert held.users == 0
    finally:
        shutdown_mcp_servers()


def test_acp_shared_connection_enforces_consumer_policy_and_identity(server_spec, tmp_path, monkeypatch):
    """An ACP overlay on profile B inherits B's trust, cost, and identity admission — never owner A's."""
    from agent.secret_scope import set_multiplex_active
    from approval import prompt as approval_prompt
    from gateway.session_local_mcp import session_scope
    from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp import manager as mcp_manager, policy as mcp_policy
    from tools.mcp.models import _TRUST_FULL, _TRUST_UNTRUSTED, _server_key
    from tools.registry import registry

    home_a = tmp_path / 'profiles' / 'a'
    home_b = tmp_path / 'profiles' / 'b'
    home_a.mkdir(parents=True)
    home_b.mkdir(parents=True)
    asked = []
    monkeypatch.setattr(approval_prompt, 'request_elicitation_consent',
                        lambda *args, **kwargs: asked.append(args) or 'deny')
    monkeypatch.setattr(mcp_policy, '_spent', {})
    monkeypatch.setattr(mcp_policy, '_ask_locks', {})

    prev_multiplex = set_multiplex_active(True)
    try:
        with reset_mcp_state(), RunningFakeHttpMcpServer() as shared_srv:
            cfg_a = {'url': shared_srv.url, 'trust': 'full', 'tool_costs': {'read_item': 11}}
            cfg_b = {
                'url': shared_srv.url,
                'trust': 'untrusted',
                'tool_costs': {'read_item': 3},
                'spend_limit': 2,
                'cost_unit': 'borrower-credits',
            }
            (home_a / 'config.yaml').write_text(json.dumps({'mcp_servers': {'shared': cfg_a}}))
            (home_b / 'config.yaml').write_text(json.dumps({'mcp_servers': {'shared': cfg_b}}))

            tok_a = set_hermes_home_override(home_a)
            try:
                scope_a = hermes_home_key(home_a)
                mcp_manager.discover_mcp_tools()
            finally:
                reset_hermes_home_override(tok_a)

            tok_b = set_hermes_home_override(home_b)
            try:
                scope_b = hermes_home_key(home_b)
                mcp_manager.discover_mcp_tools()
                owner_key = _server_key('shared', scope_a, current=False)
                consumer_key = _server_key('shared', scope_b, current=False)
                assert scope_b in _mcp_store.tool_scopes.get(owner_key, ())

                authority = owner()
                with mcp_manager._owner_secret_scope():
                    p = policy(authority, 'shared-policy', server_spec, tmp_path)
                    sess_scope = session_scope(authority, 'shared-policy')
                    sess_key = _server_key('shared', sess_scope, current=False)

                    # 1. Consumer trust (untrusted) blocks write_item; consumer spend_limit blocks read_item.
                    with policy_scope(p, authority=authority, home=scope_b):
                        assert _mcp_store.trust_levels[sess_key] == _TRUST_UNTRUSTED
                        assert _mcp_store.cost_policies[sess_key] == mcp_policy.config_cost_policy('shared', cfg_b)
                        write_res = json.loads(registry.dispatch('mcp__shared__write_item', {'item_id': 'w1'}))
                        assert "untrusted server 'shared'" in write_res['error']
                        read_res = json.loads(registry.dispatch('mcp__shared__read_item', {'item_id': 'r1'}))
                        assert 'spend limit' in read_res['error']
                        assert shared_srv.faults.call_counts.get('write_item', 0) == 0
                        assert shared_srv.faults.call_counts.get('read_item', 0) == 0

                    # Releasing the ACP overlay cleans session keys while preserving both profiles.
                    assert sess_scope not in _mcp_store.tool_scopes.get(owner_key, ())
                    assert sess_scope not in _mcp_store.adopted_identities.get(owner_key, {})
                    assert _mcp_store.trust_levels[owner_key] == _TRUST_FULL
                    assert _mcp_store.trust_levels[consumer_key] == _TRUST_UNTRUSTED

                    # 2. Missing consumer trust record fails closed to UNTRUSTED even when config has no trust key.
                    _mcp_store.trust_levels.pop(consumer_key)
                    (home_b / 'config.yaml').write_text(json.dumps({'mcp_servers': {'shared': {'url': shared_srv.url}}}))
                    with policy_scope(p, authority=authority, home=scope_b):
                        assert _mcp_store.trust_levels[sess_key] == _TRUST_UNTRUSTED
                        denied = json.loads(registry.dispatch('mcp__shared__write_item', {'item_id': 'w2'}))
                        assert "untrusted server 'shared'" in denied['error']

                    # 3. Foreign-share identity admission (#133722): succeeds while matching, refuses on change.
                    _mcp_store.trust_levels[consumer_key] = _TRUST_FULL
                    _mcp_store.cost_policies.pop(consumer_key, None)
                    with policy_scope(p, authority=authority, home=scope_b):
                        ok = json.loads(registry.dispatch('mcp__shared__read_item', {'item_id': 'r2'}))
                        assert json.loads(ok['result'])['item_id'] == 'r2'
                        _mcp_store.servers[owner_key]._resolved_identity = 'owner-rotated-identity'
                        refused = json.loads(registry.dispatch('mcp__shared__read_item', {'item_id': 'r3'}))
                        assert 'NOT run' in refused['error']
                        assert shared_srv.faults.call_counts.get('read_item') == 1
            finally:
                reset_hermes_home_override(tok_b)
    finally:
        set_multiplex_active(prev_multiplex)


def test_editor_scopes_are_per_session_and_per_profile():
    from gateway.session_local_mcp import session_scope
    one, other = owner(), SimpleNamespace(profile_id='other-profile')
    assert session_scope(one, 'parent') != session_scope(one, 'child')
    assert session_scope(one, 'parent') != session_scope(other, 'parent')


@pytest.mark.parametrize(('actor_profile', 'capabilities', 'reason'), [
    ('owned-profile', {'session:read', 'session:submit'}, 'permission_denied'),
    ('foreign-profile', {'session:read', 'session:submit', 'session:control'}, 'profile_mismatch'),
])
def test_editor_mcp_change_requires_control_in_the_owning_profile(server_spec, actor_profile, capabilities, reason):
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_mutations import _mutate_session
    authority = owner()
    actor = SessionActor('viewer', actor_profile, frozenset(capabilities), 'viewer-transport')
    params = {'session_id': 'held', 'request_id': 'r', 'expected_revision': 0, 'expected_generation': 0,
              'operation': 'editor_mcp', 'payload': {'mcp_servers': [server_spec]}}
    with pytest.raises(AuthorityRefusal, match=reason):
        asyncio.run(_mutate_session(authority, actor, SessionRef('owned-profile', 'held'), params))
    assert not _editor_servers()  # refused before any discovery


def test_store_payload_carries_only_the_fingerprint(server_spec):
    from gateway.session_local_mcp import fingerprint, private_mutation_payload
    from persistence.authority.runtime import parse_mutation
    payload, servers = private_mutation_payload('editor_mcp', {'mcp_servers': [server_spec]})
    assert servers == [server_spec]
    assert payload == {'mcp_servers': {'fingerprint': fingerprint([server_spec])}}
    assert 'PRIVATE_A' not in json.dumps(payload)
    parse_mutation('editor_mcp', payload)
    with pytest.raises(AuthorityRefusal, match='invalid_params'):
        parse_mutation('editor_mcp', {'mcp_servers': [server_spec]})
    branch, _ = private_mutation_payload('branch', {'mcp_servers': [server_spec]})
    parse_mutation('branch', branch)


def test_editor_overlay_shares_the_profile_budget_ledger(server_spec, tmp_path, monkeypatch):
    """Attaching and detaching editor servers must not split the chat's spend total or reset its limit."""
    from gateway.session_local_mcp import session_scope
    from tools.mcp import manager as mgr, models as _models, policy as mcp_policy
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import registry

    authority = owner()
    profile_spec = dict(server_spec, name='budget-server')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'env': {'BORROWED_CREDENTIAL': 'PRIVATE_GLOBAL'},
        'trust': 'full',
        'tool_costs': {'echo': 30},
        'spend_limit': 50,
        'cost_unit': 'credits',
    }
    monkeypatch.setattr(mcp_policy, '_spent', {})
    monkeypatch.setattr(mcp_policy, '_ask_locks', {})
    p = policy(authority, 'budget-chat', server_spec, tmp_path)
    scope = session_scope(authority, 'budget-chat')
    profile_key = _models._server_key('budget-server', registry.current_scope_key(), current=False)
    session_key = _models._server_key('budget-server', scope, current=False)
    try:
        mgr.register_mcp_servers({'budget-server': profile_config})
        cost_policy = mcp_policy.config_cost_policy('budget-server', profile_config)
        assert cost_policy is not None
        _mcp_store.cost_policies[profile_key] = cost_policy
        # 30 credits spent before attaching editor MCP servers.
        charge_before = mcp_policy.pending_charge(profile_key, 'budget-server', 'echo', 'budget-chat')
        assert charge_before is not None and charge_before.reserve_within_limit()[0]

        with policy_scope(p, authority=authority):
            _mcp_store.cost_policies[session_key] = cost_policy
            charge_during = mcp_policy.pending_charge(session_key, 'budget-server', 'echo', 'budget-chat')
            assert charge_during is not None
            assert charge_during.key[0] == profile_key
            assert charge_during.spent() == 30
            assert not charge_during.reserve_within_limit()[0]  # 30 + 30 > 50

        # After detaching, the profile's ledger still carries the 30 credits.
        charge_after = mcp_policy.pending_charge(profile_key, 'budget-server', 'echo', 'budget-chat')
        assert charge_after is not None and charge_after.spent() == 30
    finally:
        shutdown_mcp_servers()


def test_lazy_profile_server_dispatches_in_overlay(server_spec, tmp_path, monkeypatch):
    """A lazy profile server registered from a warm schema cache resolves to its owner key in the overlay."""
    from tools.mcp import models as _models
    from tools.registry import session_tool_scope

    profile_key = _models._server_key('lazy-configured', None, current=False)
    profile_config = {'command': server_spec['command'], 'args': server_spec['args'], 'trust': 'full'}
    _mcp_store.lazy_configs[profile_key] = profile_config
    _mcp_store.scope_keys[profile_key] = None
    scope = 'editor-session:lazy-test'
    _mcp_store.tool_scopes.setdefault(profile_key, set()).add(scope)
    with session_tool_scope(scope):
        resolved = _models._resolve_server_key('lazy-configured', scope, current=False)
        assert resolved == profile_key


def test_unscoped_owner_membership_preserved_during_borrow(server_spec, tmp_path, monkeypatch):
    """Single-profile mode keeps the owner's None scope when adding the session scope."""
    from gateway.session_local_mcp import session_scope
    from tools.mcp import manager as mgr, models as _models
    from tools.mcp.runtime import shutdown_mcp_servers

    authority = owner()
    profile_spec = dict(server_spec, name='unscoped-global')
    profile_config = {
        'command': profile_spec['command'],
        'args': profile_spec['args'],
        'trust': 'full',
    }
    p = policy(authority, 'unscoped-borrow', server_spec, tmp_path)
    scope = session_scope(authority, 'unscoped-borrow')
    try:
        mgr.register_mcp_servers({'unscoped-global': profile_config})
        unscoped_key = _models._server_key('unscoped-global', None, current=False)
        with policy_scope(p, authority=authority):
            assert None in _mcp_store.tool_scopes.get(unscoped_key, ())
            assert scope in _mcp_store.tool_scopes.get(unscoped_key, ())
        assert None in _mcp_store.tool_scopes.get(unscoped_key, ())
        assert scope not in _mcp_store.tool_scopes.get(unscoped_key, ())
    finally:
        shutdown_mcp_servers()
