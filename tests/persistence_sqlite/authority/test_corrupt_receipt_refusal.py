"""Corrupt receipts and routing rows are refused as ``storage_unavailable``, not leaked as a JSON decode error."""

import pytest

from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from persistence.sqlite.authority import _binding_api, _mutation
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.local import API_BINDING_PREFIX, POLICY_PREFIX
from persistence.sqlite.conversation._store.sessions import create_session

CORRUPT = ["{bad", "[]", "null"]


def _set_meta(holder, key, value):
    holder._execute_write(lambda conn: conn.execute(
        'INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
        (key, value)))


def _branch(holder, epoch):
    return _mutation.mutate_runtime_session(
        holder, epoch=epoch, principal_id='human', session_id='sess-1', request_id='branch-1',
        expected_revision=0, expected_generation=0, operation='branch', payload={})


@pytest.mark.parametrize('value', CORRUPT)
def test_branch_refuses_a_corrupt_local_policy_receipt(store, value):
    holder = store.holder()
    create_session(holder, 'sess-1', 'test')
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    with pytest.raises(AuthorityRefusal, match='runtime_coordination_required'):
        _branch(holder, epoch)
    _set_meta(holder, POLICY_PREFIX + 'sess-1', value)

    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        _branch(holder, epoch)


@pytest.mark.parametrize('value', CORRUPT)
def test_api_binding_refuses_a_corrupt_binding_receipt(store, value):
    holder = store.holder()
    _set_meta(holder, API_BINDING_PREFIX + 'api-1', value)

    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        _binding_api.api_binding_receipt(holder, 'api-1')
    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        store.bindings.api_binding(SessionId('api-1'))


@pytest.mark.parametrize('value', [*CORRUPT, '{}'])
def test_bind_api_refuses_a_corrupt_routing_entry(store, value):
    from gateway.config import Platform
    from gateway.session import SessionEntry, SessionSource
    from gateway.session_lifecycle import _now

    holder = store.holder()
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    route, now = 'agent:main:api_server:dm:api-1', _now()
    holder._execute_write(lambda conn: conn.execute(
        "INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) VALUES('',?,?,0)", (route, value)))
    source = SessionSource(platform=Platform.API_SERVER, chat_id='api-1', user_id='api', chat_type='dm')
    entry = SessionEntry(route, 'api-1', now, now, origin=source, platform=Platform.API_SERVER).to_dict()

    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        _binding_api.bind_api(
            holder, epoch=epoch, session_id='api-1', route=route, storage_source='api_server', title=None,
            declared_key=None, caller_key=None, source=source.to_dict(), entry=entry,
            receipt={'profile_id': 'default', 'session_id': 'api-1', 'route': route, 'entry': entry},
            now=now.timestamp())


@pytest.mark.parametrize('value', CORRUPT)
def test_bind_api_refuses_a_corrupt_stored_binding(store, value):
    holder = store.holder()
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    _set_meta(holder, API_BINDING_PREFIX + 'api-1', value)

    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        _binding_api.bind_api(
            holder, epoch=epoch, session_id='api-1', route='r', storage_source='api_server', title=None,
            declared_key=None, caller_key=None, source={'user_id': 'api'}, entry={}, receipt={}, now=0.0)
