"""A client whose prompt.submit reply was lost finds its admission by the submission id it sent, without resubmitting."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_canonical_wire_contract import owner as _wire_owner
from tests.fixtures.storage_holder import raw_holder


@pytest.fixture
def owner(tmp_path):
    yield from _wire_owner.__wrapped__(tmp_path)


@pytest.mark.asyncio
async def test_submission_receipt_survives_settlement_and_new_authority_epoch(owner, tmp_path):
    connection, db = owner
    authority = connection.authority
    row, _ = db.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                 session_id='s', request_id='lost-reply', payload={'text': 'once'})
    db.admissions.cancel(epoch=authority.epoch, admission_id=row.admission_id)
    await connection.close()
    db.close()
    db = open_persistence(profile_scope(home=tmp_path))
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned', instance_id='replacement',
                                 epoch=db.runtime.begin_epoch(instance_id='replacement'), persistence=db)
    authority.sessions['s'] = LiveSession(None, 'route')  # no event replay survives
    fresh = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        before = raw_holder(db)._conn.total_changes
        reply = await fresh.dispatch({'id': 1, 'method': 'prompt.receipt', 'params': {
            'session_id': 's', 'submission_id': 'lost-reply', 'include_result': True}})
        assert reply.get('result', {}).get('admission_id') == row.admission_id, reply
        assert reply['result']['status'] == 'terminal'
        assert reply['result']['outcome'] == 'cancelled'
        assert raw_holder(db)._conn.total_changes == before

        seed_session(db, 'sibling', 'test')
        authority.sessions['sibling'] = LiveSession(None, 'other')
        for actor, session, reason in (
            (fresh.actor, 'sibling', 'not_found'),
            (replace(fresh.actor, subject='foreign'), 's', 'not_found'),
            (replace(fresh.actor, profile_id='foreign'), 's', 'profile_mismatch'),
        ):
            fresh.actor = actor
            refused = await fresh.dispatch({'id': 2, 'method': 'prompt.receipt', 'params': {
                'session_id': session, 'submission_id': 'lost-reply'}})
            assert refused['error']['data']['reason'] == reason, refused
    finally:
        await fresh.close()
        db.close()


@pytest.mark.asyncio
async def test_receipt_requires_exactly_one_nonempty_selector(owner):
    connection, _ = owner
    try:
        for selectors in ({}, {'admission_id': 'a', 'submission_id': 's'},
                          {'submission_id': ''}, {'admission_id': ''}, {'submission_id': 3}):
            reply = await connection.dispatch({'id': 1, 'method': 'prompt.receipt',
                                                'params': {'session_id': 's', **selectors}})
            assert reply['error']['data']['reason'] == 'invalid_params', reply
    finally:
        await connection.close()
