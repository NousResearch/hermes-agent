"""Shipped Hermes-Relay wire frames carry ``reasoning_effort`` and ``fast`` on ``session.create`` (#176137)."""
import json

import pytest
from persistence_assembly import close_stores_under

from tests.gateway.test_session_client_env import _home, _owner


@pytest.mark.asyncio
async def test_session_create_accepts_shipped_relay_frame_and_applies_overrides(tmp_path, monkeypatch):
    from gateway.session_policy import build_policy, restore_policy
    from hermes_constants import parse_reasoning_effort
    from persistence.core.errors import AuthorityRefusal

    home = _home(tmp_path)
    monkeypatch.chdir(tmp_path)
    owner, connection = await _owner(home, monkeypatch)
    try:
        # Exact frame shape sent by Codename-11/hermes-relay GatewayChatClient.kt (#176137).
        created = await connection.dispatch({'id': 'relay-full', 'method': 'session.create', 'params': {
            'request_id': 'relay-full',
            'cols': 80,
            'source': 'webui',
            'title': 'probe',
            'profile': 'default',
            'reasoning_effort': 'medium',
            'fast': False,
        }})
        assert 'result' in created, created
        session_id = created['result']['session_id']
        policy = restore_policy(owner.persistence.bindings.receipt(session_id).policy)
        assert (policy.source, policy.platform) == ('gui', 'desktop')
        assert policy.reasoning_config == parse_reasoning_effort('medium')
        assert policy.config()['agent']['service_tier'] == 'normal'
        assert json.loads(policy.request_json)['service_tier'] == 'normal'
        assert json.loads(policy.request_json)['reasoning'] == 'medium'

        # Idempotent retry of an untitled Relay frame succeeds; changing fast or reasoning_effort conflicts.
        untitled = await connection.dispatch({'id': 'relay-untitled', 'method': 'session.create', 'params': {
            'request_id': 'relay-untitled',
            'cols': 80,
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': 'medium',
            'fast': False,
        }})
        assert 'result' in untitled, untitled
        untitled_sid = untitled['result']['session_id']

        replayed = await connection.dispatch({'id': 'relay-replay', 'method': 'session.create', 'params': {
            'request_id': 'relay-untitled',
            'cols': 80,
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': 'medium',
            'fast': False,
        }})
        assert replayed['result']['session_id'] == untitled_sid

        conflicted = await connection.dispatch({'id': 'relay-conflict', 'method': 'session.create', 'params': {
            'request_id': 'relay-untitled',
            'cols': 80,
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': 'medium',
            'fast': True,
        }})
        assert conflicted['error']['data']['reason'] == 'invalid_params', conflicted

        effort_conflicted = await connection.dispatch({'id': 'relay-effort-conflict', 'method': 'session.create', 'params': {
            'request_id': 'relay-untitled',
            'cols': 80,
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': 'high',
            'fast': False,
        }})
        assert effort_conflicted['error']['data']['reason'] == 'invalid_params', effort_conflicted

        # Explicit null optional fields behave as omitted (profile defaults inherit).
        nulls_created = await connection.dispatch({'id': 'relay-nulls', 'method': 'session.create', 'params': {
            'request_id': 'relay-nulls',
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': None,
            'fast': None,
        }})
        assert 'result' in nulls_created, nulls_created
        nulls_policy = restore_policy(owner.persistence.bindings.receipt(nulls_created['result']['session_id']).policy)
        assert 'service_tier' not in json.loads(nulls_policy.request_json)
        assert 'reasoning' not in json.loads(nulls_policy.request_json)

        # Fast-enabled variant + canonical precedence over legacy aliases.
        fast_created = await connection.dispatch({'id': 'relay-fast', 'method': 'session.create', 'params': {
            'request_id': 'relay-fast',
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning_effort': 'low',
            'fast': True,
        }})
        assert 'result' in fast_created, fast_created
        fast_policy = restore_policy(owner.persistence.bindings.receipt(fast_created['result']['session_id']).policy)
        assert fast_policy.reasoning_config == parse_reasoning_effort('low')
        assert fast_policy.config()['agent']['service_tier'] == 'priority'

        canonical_wins = await connection.dispatch({'id': 'canonical-wins', 'method': 'session.create', 'params': {
            'request_id': 'canonical-wins',
            'source': 'webui',
            'cwd': str(home),
            'toolsets': [],
            'reasoning': 'high',
            'reasoning_effort': 'low',
            'service_tier': 'normal',
            'fast': True,
        }})
        assert 'result' in canonical_wins, canonical_wins
        canon_policy = restore_policy(
            owner.persistence.bindings.receipt(canonical_wins['result']['session_id']).policy
        )
        assert canon_policy.reasoning_config == parse_reasoning_effort('high')
        assert canon_policy.config()['agent']['service_tier'] == 'normal'

        # Unparseable bool fails at the wire contract gate (fields: ['fast']); non-bool coerced strings and bad
        # reasoning strings fail at policy normalization with their field and detail.
        bad_fast_wire = await connection.dispatch({'id': 'bad-fast-wire', 'method': 'session.create', 'params': {
            'source': 'webui', 'cwd': str(home), 'toolsets': [], 'fast': 'maybe',
        }})
        assert bad_fast_wire['error']['data'] == {'reason': 'invalid_params', 'fields': ['fast']}, bad_fast_wire

        bad_fast = await connection.dispatch({'id': 'bad-fast', 'method': 'session.create', 'params': {
            'source': 'webui', 'cwd': str(home), 'toolsets': [], 'fast': 'yes',
        }})
        assert bad_fast['error']['data']['reason'] == 'invalid_params', bad_fast
        assert bad_fast['error']['data']['field'] == 'fast', bad_fast
        assert bad_fast['error']['data']['detail'] == 'must be a boolean', bad_fast

        bad_effort = await connection.dispatch({'id': 'bad-effort', 'method': 'session.create', 'params': {
            'source': 'webui', 'cwd': str(home), 'toolsets': [], 'reasoning_effort': 'not_a_level',
        }})
        assert bad_effort['error']['data']['reason'] == 'invalid_params', bad_effort
        assert bad_effort['error']['data']['field'] == 'reasoning_effort', bad_effort
        assert bad_effort['error']['data']['detail'], bad_effort

        with pytest.raises(AuthorityRefusal) as direct_bad_fast:
            build_policy({'cwd': str(home), 'fast': 'yes'}, {})
        assert (direct_bad_fast.value.reason, direct_bad_fast.value.field) == ('invalid_params', 'fast')
    finally:
        await connection.close()
        close_stores_under(owner.persistence.scope.profile_dir)
