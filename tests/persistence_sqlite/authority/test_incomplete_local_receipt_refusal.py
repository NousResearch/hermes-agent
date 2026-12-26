"""A local policy receipt that decodes to an object but lacks the identity fields lineage validation reads is
refused as ``storage_unavailable``, not leaked as a ``KeyError``."""

import pytest

from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.authority import _mutation
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage
from persistence.sqlite.conversation._store.sessions import create_session

INCOMPLETE = ['{}', '{"policy": {}}', '{"session_id": "sess-1"}']


def _set_receipt(holder, value):
    holder._execute_write(lambda conn: conn.execute(
        'INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
        (POLICY_PREFIX + 'sess-1', value)))


def _mutate(holder, epoch, operation):
    return _mutation.mutate_runtime_session(
        holder, epoch=epoch, principal_id='human', session_id='sess-1', request_id=operation + '-1',
        expected_revision=0, expected_generation=0, operation=operation, payload={})


@pytest.mark.parametrize('operation', ['branch', 'reset', 'delete'])
@pytest.mark.parametrize('value', INCOMPLETE)
def test_mutation_refuses_an_incomplete_local_policy_receipt(store, value, operation):
    holder = store.holder()
    create_session(holder, 'sess-1', 'test')
    epoch = begin_runtime_epoch(holder, instance_id='boot')
    _set_receipt(holder, value)

    with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        _mutate(holder, epoch, operation)


@pytest.mark.parametrize('receipt', [
    {},
    {'policy': {}},
    {'session_id': 'sess-1', 'legacy_session_id': 'sess-1'},
    {'session_id': local_session_id('default', 'human', 'r'), 'profile_id': 'default', 'principal_id': 'human',
     'request_id': 'r', 'entry': 'not-an-object'},
    {'session_id': local_session_id('default', 'human', 'r'), 'profile_id': 'default', 'principal_id': 'human',
     'request_id': 'r', 'entry': {'session_id': 'x'}, 'lineage': [['x']]},
    [],
    None,
])
def test_validate_local_lineage_refuses_a_receipt_missing_a_field_it_reads(store, receipt):
    holder = store.holder()

    with holder._read_ctx() as conn, pytest.raises(AuthorityRefusal, match='storage_unavailable'):
        validate_local_lineage(conn, receipt)
